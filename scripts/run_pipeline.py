"""End-to-end CLI runner for Phases 1-3 (Signal Processing, EDA, Hybrid ML & Ablation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from exoplanet_hunter.data.bls import run_bls
from exoplanet_hunter.data.detrending import detrend_lightcurve, window_sensitivity_analysis
from exoplanet_hunter.data.ingestion import generate_synthetic_lightcurve
from exoplanet_hunter.features.eda import analyze_noise_and_stationarity, audit_data_leakage
from exoplanet_hunter.models.ablation import generate_benchmark_dataset, run_ablation_study
from exoplanet_hunter.models.cnn import TransitCNN
from exoplanet_hunter.models.ensemble import HybridExoplanetEnsemble
from exoplanet_hunter.models.explainability import compute_gradcam_1d, compute_shap_explanations
from exoplanet_hunter.models.gbm import TransitXGBoost


def main() -> None:
    print("=== Phase 1: Detrending Sensitivity & BLS Signal Detection ===")
    lc = generate_synthetic_lightcurve(
        period=3.5, t0=1.0, duration=0.14, depth=0.012, baseline_days=24.0, noise_std=0.0008, stellar_trend_amp=0.02
    )
    t, raw_f = np.asarray(lc.time.value), np.asarray(lc.flux.value)
    sens = window_sensitivity_analysis(t, raw_f, period=3.5, t0=1.0, expected_duration_days=0.14, true_depth=0.012)
    print(sens[["multiplier", "window_days", "depth_retention", "oot_rms", "snr"]].to_string(index=False))

    det = detrend_lightcurve(t, raw_f, method="savgol", window_length=41)
    bls = run_bls(t, det.detrended_flux)
    print(f"\nBLS Best Period: {bls.best_period:.5f} d | Depth: {bls.best_depth:.5f} | SNR: {bls.snr:.2f} | SDE: {bls.sde:.2f}")

    print("\n=== Phase 2: Stationarity & Variance Decomposition ===")
    in_mask = np.abs(((t - bls.best_t0 + 0.5 * bls.best_period) % bls.best_period) - 0.5 * bls.best_period) <= 0.5 * bls.best_duration
    eda = analyze_noise_and_stationarity(t, det.detrended_flux, in_transit_mask=in_mask)
    print(f"ADF stat={eda.adf_stat:.3f}, p={eda.adf_pvalue:.4e}, stationary={eda.is_stationary}, red_noise_ratio={eda.red_noise_ratio:.3f}")

    print("\n=== Phase 3: Hybrid Ensemble, SHAP, Grad-CAM & Ablation ===")
    ds = generate_benchmark_dataset(n_samples=60, seed=42)
    audit = audit_data_leakage(ds.X_phys_detrended, ds.labels)
    print(f"Leakage risk detected in production features: {audit.leakage_risk_detected}")

    ens = HybridExoplanetEnsemble(
        cnn=TransitCNN(epochs=8, random_state=42),
        xgb=TransitXGBoost(random_state=42),
    )
    ens.fit(
        ds.X_phase_detrended[:40], ds.X_phys_detrended.iloc[:40], ds.labels[:40],
        ds.X_phase_detrended[40:], ds.X_phys_detrended.iloc[40:], ds.labels[40:],
    )
    print(f"Optimized Ensemble Weights -> CNN: {ens.cnn_weight:.2f}, XGBoost: {ens.xgb_weight:.2f}")

    shap_res = compute_shap_explanations(ens.xgb, ds.X_phys_detrended.iloc[40:])
    print("\nTop Global SHAP Features:")
    print(shap_res.global_importance.head(6).to_string(index=False))

    cam = compute_gradcam_1d(ens.cnn, ds.X_phase_detrended[40])
    print(f"\n1D Grad-CAM Saliency shape={cam.shape}, max={cam.max():.3f}, mean={cam.mean():.3f}")

    print("\n=== Controlled Ablation Study ===")
    ablation_df = run_ablation_study(dataset=ds, cnn_epochs=8, random_state=42)
    print(ablation_df.to_string(index=False))


if __name__ == "__main__":
    main()
