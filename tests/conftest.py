"""Pytest fixtures with mocked lightkurve objects and synthetic transits."""

import lightkurve as lk
import numpy as np
import pytest

from exoplanet_hunter.data.ingestion import generate_synthetic_lightcurve


@pytest.fixture
def synthetic_noisefree_transit() -> tuple[lk.LightCurve, dict]:
    """Noise-free synthetic LightCurve with known injected transit parameters."""
    params = {"period": 3.25, "t0": 0.9, "duration": 0.12, "depth": 0.012}
    lc = generate_synthetic_lightcurve(
        period=params["period"],
        t0=params["t0"],
        duration=params["duration"],
        depth=params["depth"],
        baseline_days=26.0,
        cadence_minutes=15.0,
        ingress_fraction=0.01,  # Sharp box-like for exact BLS depth recovery
        noise_std=0.0,
        stellar_trend_amp=0.0,
        seed=42,
    )
    return lc, params


@pytest.fixture
def synthetic_trending_transit() -> tuple[lk.LightCurve, dict]:
    """Synthetic LightCurve with stellar rotation trend + white noise."""
    params = {"period": 3.5, "t0": 1.0, "duration": 0.14, "depth": 0.015}
    lc = generate_synthetic_lightcurve(
        period=params["period"],
        t0=params["t0"],
        duration=params["duration"],
        depth=params["depth"],
        baseline_days=24.0,
        cadence_minutes=30.0,
        ingress_fraction=0.12,
        noise_std=0.0008,
        stellar_trend_amp=0.025,
        stellar_trend_period=6.0,
        seed=7,
    )
    return lc, params


@pytest.fixture
def synthetic_eb_lightcurve() -> tuple[lk.LightCurve, dict]:
    """Synthetic Eclipsing Binary LightCurve with odd/even asymmetry & secondary eclipse."""
    params = {"period": 2.8, "t0": 0.8, "duration": 0.16, "depth": 0.015}
    lc = generate_synthetic_lightcurve(
        period=params["period"],
        t0=params["t0"],
        duration=params["duration"],
        depth=params["depth"],
        baseline_days=24.0,
        cadence_minutes=30.0,
        ingress_fraction=0.45,
        noise_std=0.0005,
        secondary_eclipse_depth=0.008,
        odd_even_diff=0.010,
        seed=99,
    )
    return lc, params
