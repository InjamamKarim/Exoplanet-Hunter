"""Phase 3 & 4 unit tests: Hybrid Ensemble, SHAP, 1D Grad-CAM, Ablation, and Dash app."""

import numpy as np

from exoplanet_hunter.models.ablation import generate_benchmark_dataset, run_ablation_study
from exoplanet_hunter.models.cnn import TransitCNN
from exoplanet_hunter.models.ensemble import HybridExoplanetEnsemble
from exoplanet_hunter.models.explainability import (
    compute_gradcam_1d,
    compute_shap_explanations,
)
from exoplanet_hunter.models.gbm import TransitXGBoost
from exoplanet_hunter.viz.dashboard import build_dash_app


def test_hybrid_ensemble_shap_and_gradcam():
    """Train hybrid ensemble on small benchmark and verify SHAP + 1D Grad-CAM outputs."""
    ds = generate_benchmark_dataset(n_samples=24, phase_bins=2048, seed=42)
    ens = HybridExoplanetEnsemble(
        cnn=TransitCNN(input_length=2048, epochs=2, batch_size=8, random_state=42),
        xgb=TransitXGBoost(n_estimators=30, random_state=42),
    )
    ens.fit(
        ds.X_phase_detrended[:16],
        ds.X_phys_detrended.iloc[:16],
        ds.labels[:16],
        ds.X_phase_detrended[16:],
        ds.X_phys_detrended.iloc[16:],
        ds.labels[16:],
    )

    probs = ens.predict_proba(ds.X_phase_detrended[16:], ds.X_phys_detrended.iloc[16:])
    assert probs.shape == (8,)
    assert np.all((probs > 0.0) & (probs < 1.0))

    shap_res = compute_shap_explanations(ens.xgb, ds.X_phys_detrended.iloc[16:])
    assert shap_res.shap_values.shape == (8, ds.X_phys_detrended.shape[1])
    assert len(shap_res.global_importance) == ds.X_phys_detrended.shape[1]

    cam = compute_gradcam_1d(ens.cnn, ds.X_phase_detrended[0])
    assert cam.shape == (2048,)
    assert np.all(np.isfinite(cam))
    assert np.min(cam) >= 0.0 and np.max(cam) <= 1.0 + 1e-6


def test_ablation_study_runs():
    """Verify controlled ablation study returns all 4 variants with valid metrics."""
    ds = generate_benchmark_dataset(n_samples=28, phase_bins=2048, seed=11)
    df = run_ablation_study(dataset=ds, cnn_epochs=2, random_state=11)
    assert len(df) == 4
    assert set(["variant", "roc_auc", "pr_auc", "f1", "delta_auc_vs_full"]).issubset(df.columns)


def test_dash_app_initializes():
    """Verify Plotly Dash application builds without error."""
    app = build_dash_app()
    assert app is not None
    assert app.layout is not None
