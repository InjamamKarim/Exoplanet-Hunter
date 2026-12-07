"""Phase 2 unit tests: physics features, stationarity/noise EDA, and leakage audit."""

import numpy as np
import pandas as pd

from exoplanet_hunter.data.ingestion import generate_synthetic_lightcurve
from exoplanet_hunter.features.eda import (
    analyze_noise_and_stationarity,
    audit_data_leakage,
)
from exoplanet_hunter.features.physics import (
    extract_physics_features,
    phase_fold_lightcurve,
)


def test_physics_features_planet_vs_eb(synthetic_noisefree_transit, synthetic_eb_lightcurve):
    """Verify odd/even depth difference and secondary eclipse separate planets from EBs."""
    lc_p, p_p = synthetic_noisefree_transit
    lc_eb, p_eb = synthetic_eb_lightcurve

    f_planet = extract_physics_features(
        lc_p.time.value, lc_p.flux.value, p_p["period"], p_p["t0"], p_p["duration"]
    )
    f_eb = extract_physics_features(
        lc_eb.time.value, lc_eb.flux.value, p_eb["period"], p_eb["t0"], p_eb["duration"]
    )

    assert f_planet["odd_even_depth_diff"] < 1e-4
    assert f_eb["odd_even_depth_diff"] > 0.005
    assert f_eb["secondary_eclipse_depth"] > 0.003
    assert f_planet["secondary_eclipse_depth"] < 1e-4
    assert f_planet["transit_depth"] > 0.01


def test_phase_fold_2048_bins(synthetic_trending_transit):
    """Verify phase-folding produces a clean 2048-point array."""
    lc, params = synthetic_trending_transit
    pf = phase_fold_lightcurve(
        lc.time.value, lc.flux.value, params["period"], params["t0"], n_bins=2048
    )
    assert len(pf.phase_grid) == 2048
    assert len(pf.binned_flux) == 2048
    assert np.all(np.isfinite(pf.binned_flux))


def test_adf_stationarity_and_noise_decomposition():
    """Verify white noise is stationary with red_noise_ratio ~ 1, while red noise is > 1.2."""
    rng = np.random.default_rng(123)
    t = np.linspace(0, 30, 1200)
    white = 1.0 + rng.normal(0, 0.001, size=len(t))
    rep_white = analyze_noise_and_stationarity(t, white)
    assert rep_white.is_stationary is True
    assert 0.6 < rep_white.red_noise_ratio < 1.5

    lc_red = generate_synthetic_lightcurve(
        depth=0.0, noise_std=0.0005, red_noise_amp=0.005, baseline_days=30.0, seed=123
    )
    rep_red = analyze_noise_and_stationarity(lc_red.time.value, lc_red.flux.value)
    assert rep_red.red_noise_ratio > 1.5


def test_leakage_audit_detects_baseline():
    """Verify leakage auditor flags observation baseline correlated with target label."""
    rng = np.random.default_rng(42)
    n = 40
    labels = np.array([1] * 20 + [0] * 20)
    df = pd.DataFrame(
        {
            "transit_depth": rng.normal(0.01, 0.002, size=n),
            "baseline_days": np.where(labels == 1, 90.0, 27.0) + rng.normal(0, 1.0, size=n),
            "cadence_count": np.where(labels == 1, 4000, 1200),
        }
    )
    audit = audit_data_leakage(df, labels)
    assert audit.leakage_risk_detected is True
    assert "baseline_days" in audit.flagged_leakage_features
    assert "cadence_count" in audit.flagged_leakage_features
