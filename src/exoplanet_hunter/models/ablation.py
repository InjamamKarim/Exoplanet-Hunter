"""Controlled Ablation Study isolating detrending, phase-folding, and physics features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from exoplanet_hunter.data.bls import compute_transit_snr
from exoplanet_hunter.data.detrending import detrend_lightcurve
from exoplanet_hunter.data.ingestion import generate_synthetic_lightcurve
from exoplanet_hunter.features.physics import (
    PHYSICS_FEATURE_NAMES,
    extract_physics_features,
    phase_fold_lightcurve,
)
from exoplanet_hunter.models.cnn import TransitCNN
from exoplanet_hunter.models.ensemble import HybridExoplanetEnsemble
from exoplanet_hunter.models.gbm import TransitXGBoost


@dataclass
class BenchmarkDataset:
    """Precomputed raw, detrended, phase-folded, and physics representations."""

    labels: np.ndarray
    X_phase_detrended: np.ndarray
    X_phase_raw: np.ndarray
    X_phys_detrended: pd.DataFrame
    X_phys_raw: pd.DataFrame
    X_global_stats: pd.DataFrame


def generate_benchmark_dataset(
    n_samples: int = 80,
    phase_bins: int = 2048,
    seed: int = 42,
) -> BenchmarkDataset:
    """Generate a physically realistic dataset of planets vs. astrophysical false positives."""
    rng = np.random.default_rng(seed)
    labels = []
    phase_det_list = []
    phase_raw_list = []
    phys_det_rows = []
    phys_raw_rows = []
    global_stat_rows = []

    for i in range(n_samples):
        is_planet = i % 2 == 0
        period = float(rng.uniform(2.0, 6.0))
        t0 = float(rng.uniform(0.3, 1.5))
        duration = float(rng.uniform(0.10, 0.18))
        depth = float(rng.uniform(0.008, 0.020))
        trend_amp = float(rng.uniform(0.015, 0.035))

        if is_planet:
            # U-shaped planetary transit, consistent odd/even, no secondary eclipse
            lc = generate_synthetic_lightcurve(
                period=period,
                t0=t0,
                duration=duration,
                depth=depth,
                baseline_days=24.0,
                cadence_minutes=30.0,
                ingress_fraction=float(rng.uniform(0.08, 0.16)),
                noise_std=0.0012,
                stellar_trend_amp=trend_amp,
                stellar_trend_period=float(rng.uniform(4.5, 9.0)),
                secondary_eclipse_depth=0.0,
                odd_even_diff=0.0,
                seed=seed + i,
            )
        else:
            # Eclipsing binary / grazing FP: odd/even asymmetry, secondary eclipse, V-shape
            is_eb = rng.random() > 0.25
            lc = generate_synthetic_lightcurve(
                period=period,
                t0=t0,
                duration=duration,
                depth=depth if is_eb else 0.001,
                baseline_days=24.0,
                cadence_minutes=30.0,
                ingress_fraction=float(rng.uniform(0.36, 0.48)) if is_eb else 0.2,
                noise_std=0.0015,
                red_noise_amp=0.002 if not is_eb else 0.0,
                stellar_trend_amp=trend_amp,
                stellar_trend_period=float(rng.uniform(4.5, 9.0)),
                secondary_eclipse_depth=depth * float(rng.uniform(0.3, 0.7)) if is_eb else 0.0,
                odd_even_diff=depth * float(rng.uniform(0.4, 0.8)) if is_eb else 0.0,
                seed=seed + i,
            )

        t = np.asarray(lc.time.value, dtype=float)
        raw_f = np.asarray(lc.flux.value, dtype=float)
        det = detrend_lightcurve(t, raw_f, method="savgol", window_length=41, polyorder=2)
        det_f = det.detrended_flux

        pf_det = phase_fold_lightcurve(t, det_f, period, t0, n_bins=phase_bins)
        pf_raw = phase_fold_lightcurve(t, raw_f, period, t0, n_bins=phase_bins)

        phys_det = extract_physics_features(t, det_f, period, t0, duration)
        phys_raw = extract_physics_features(t, raw_f, period, t0, duration)

        # Generic un-folded global statistics for phase-fold ablation
        global_stat_rows.append(
            {
                "mean": float(np.mean(det_f)),
                "std": float(np.std(det_f)),
                "min": float(np.min(det_f)),
                "max": float(np.max(det_f)),
                "iqr": float(np.percentile(det_f, 75) - np.percentile(det_f, 25)),
                "ptp": float(np.ptp(det_f)),
            }
        )

        labels.append(1 if is_planet else 0)
        phase_det_list.append(pf_det.binned_flux)
        phase_raw_list.append(pf_raw.binned_flux)
        phys_det_rows.append(phys_det)
        phys_raw_rows.append(phys_raw)

    return BenchmarkDataset(
        labels=np.asarray(labels, dtype=int),
        X_phase_detrended=np.vstack(phase_det_list),
        X_phase_raw=np.vstack(phase_raw_list),
        X_phys_detrended=pd.DataFrame(phys_det_rows)[list(PHYSICS_FEATURE_NAMES)],
        X_phys_raw=pd.DataFrame(phys_raw_rows)[list(PHYSICS_FEATURE_NAMES)],
        X_global_stats=pd.DataFrame(global_stat_rows),
    )


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    """Compute ROC-AUC, PR-AUC, and F1."""
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    pr = float(average_precision_score(y_true, y_prob))
    f1 = float(f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0))
    return auc, pr, f1


def run_ablation_study(
    dataset: BenchmarkDataset | None = None,
    cnn_epochs: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run controlled ablations quantifying detrending, phase-folding, and physics features."""
    ds = dataset or generate_benchmark_dataset(n_samples=64, seed=random_state)
    idx = np.arange(len(ds.labels))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.3, stratify=ds.labels, random_state=random_state
    )
    idx_tr, idx_val = train_test_split(
        idx_train, test_size=0.25, stratify=ds.labels[idx_train], random_state=random_state
    )

    y_tr, y_val, y_te = ds.labels[idx_tr], ds.labels[idx_val], ds.labels[idx_test]

    # 1. Full Hybrid Pipeline
    full_ens = HybridExoplanetEnsemble(
        cnn=TransitCNN(input_length=ds.X_phase_detrended.shape[1], epochs=cnn_epochs, random_state=random_state),
        xgb=TransitXGBoost(random_state=random_state),
    )
    full_ens.fit(
        ds.X_phase_detrended[idx_tr],
        ds.X_phys_detrended.iloc[idx_tr],
        y_tr,
        ds.X_phase_detrended[idx_val],
        ds.X_phys_detrended.iloc[idx_val],
        y_val,
    )
    full_auc, full_pr, full_f1 = _eval_metrics(
        y_te, full_ens.predict_proba(ds.X_phase_detrended[idx_test], ds.X_phys_detrended.iloc[idx_test])
    )

    # 2. Ablate Detrending (raw un-detrended flux)
    raw_ens = HybridExoplanetEnsemble(
        cnn=TransitCNN(input_length=ds.X_phase_raw.shape[1], epochs=cnn_epochs, random_state=random_state),
        xgb=TransitXGBoost(random_state=random_state),
    )
    raw_ens.fit(
        ds.X_phase_raw[idx_tr],
        ds.X_phys_raw.iloc[idx_tr],
        y_tr,
        ds.X_phase_raw[idx_val],
        ds.X_phys_raw.iloc[idx_val],
        y_val,
    )
    raw_auc, raw_pr, raw_f1 = _eval_metrics(
        y_te, raw_ens.predict_proba(ds.X_phase_raw[idx_test], ds.X_phys_raw.iloc[idx_test])
    )

    # 3. Ablate Phase-Fold (generic un-folded summary stats only)
    stats_xgb = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric="logloss", random_state=random_state
    )
    stats_xgb.fit(ds.X_global_stats.iloc[idx_train], ds.labels[idx_train])
    stats_prob = stats_xgb.predict_proba(ds.X_global_stats.iloc[idx_test])[:, 1]
    stats_auc, stats_pr, stats_f1 = _eval_metrics(y_te, stats_prob)

    # 4. Ablate Physics (remove odd/even EB & morphology slope features)
    no_phys_cols = [
        c
        for c in ds.X_phys_detrended.columns
        if c
        not in (
            "odd_even_depth_diff",
            "odd_even_sigma",
            "secondary_eclipse_depth",
            "ingress_slope",
            "shape_u_vs_v",
        )
    ]
    nophys_xgb = TransitXGBoost(random_state=random_state)
    nophys_xgb.fit(ds.X_phys_detrended[no_phys_cols].iloc[idx_train], y_tr if False else ds.labels[idx_train])
    nophys_prob = nophys_xgb.predict_proba(ds.X_phys_detrended[no_phys_cols].iloc[idx_test])
    nophys_auc, nophys_pr, nophys_f1 = _eval_metrics(y_te, nophys_prob)

    df = pd.DataFrame(
        [
            {"variant": "Full Hybrid Pipeline", "roc_auc": full_auc, "pr_auc": full_pr, "f1": full_f1},
            {"variant": "Ablate Detrending (Raw Flux)", "roc_auc": raw_auc, "pr_auc": raw_pr, "f1": raw_f1},
            {"variant": "Ablate Phase-Fold (Global Stats)", "roc_auc": stats_auc, "pr_auc": stats_pr, "f1": stats_f1},
            {"variant": "Ablate Physics (No Odd/Even & Slope)", "roc_auc": nophys_auc, "pr_auc": nophys_pr, "f1": nophys_f1},
        ]
    )
    df["delta_auc_vs_full"] = df["roc_auc"] - full_auc
    return df
