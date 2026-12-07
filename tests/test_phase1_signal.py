"""Phase 1 unit tests: ingestion, detrending sensitivity, BLS recovery, and edge cases."""

import lightkurve as lk
import numpy as np
import pytest

from exoplanet_hunter.config import BLSConfig
from exoplanet_hunter.data.bls import run_bls
from exoplanet_hunter.data.detrending import detrend_lightcurve, window_sensitivity_analysis
from exoplanet_hunter.data.ingestion import download_lightcurve


def test_bls_noisefree_recovery(synthetic_noisefree_transit):
    """Assert BLS recovers injected period within 1e-3 days and depth within 1%."""
    lc, params = synthetic_noisefree_transit
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)

    cfg = BLSConfig(
        min_period=1.0,
        max_period=10.0,
        n_periods=2500,
        durations=(0.08, 0.10, 0.12, 0.14, 0.16),
    )
    res = run_bls(t, f, config=cfg)

    assert abs(res.best_period - params["period"]) < 1e-3
    rel_depth_err = abs(res.best_depth - params["depth"]) / params["depth"]
    assert rel_depth_err < 0.01
    assert res.sde > 5.0


def test_bls_noisy_transit_snr(synthetic_trending_transit):
    """Assert detrended noisy transit yields high hypothesis-testing SNR."""
    lc, params = synthetic_trending_transit
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    det = detrend_lightcurve(t, f, method="savgol", window_length=41)
    res = run_bls(t, det.detrended_flux, config=BLSConfig(min_period=1.0, max_period=10.0))
    assert abs(res.best_period - params["period"]) < 1e-2
    assert res.snr > 10.0


def test_bls_nan_raises():
    """Assert BLS raises ValueError when flux contains NaNs and nan_policy='raise'."""
    t = np.linspace(0, 10, 200)
    f = np.ones_like(t)
    f[50] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        run_bls(t, f, config=BLSConfig(nan_policy="raise"))


def test_bls_nan_interpolates():
    """Assert BLS handles NaNs cleanly when nan_policy='interpolate'."""
    t = np.linspace(0, 10, 200)
    f = np.ones_like(t)
    f[50] = np.nan

    res = run_bls(t, f, config=BLSConfig(nan_policy="interpolate"))
    assert res.max_power == 0.0
    assert res.snr == 0.0


def test_bls_flat_line_zero_variance():
    """Assert flat-line light curve returns zero power and zero SNR without division by zero."""
    t = np.linspace(0, 15, 500)
    f = np.ones_like(t)

    res = run_bls(t, f)
    assert res.max_power == 0.0
    assert np.all(res.power == 0.0)
    assert res.snr == 0.0
    assert res.best_depth == 0.0


@pytest.mark.parametrize("method", ["savgol", "biweight", "cosine"])
def test_detrending_reduces_stellar_trend(synthetic_trending_transit, method):
    """Verify Savitzky-Golay and Wotan detrending remove low-frequency variability."""
    lc, _ = synthetic_trending_transit
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)

    res = detrend_lightcurve(t, f, method=method, window_length=41, wotan_window_days=0.6)
    assert np.std(res.detrended_flux) < np.std(f)
    assert np.all(np.isfinite(res.detrended_flux))


def test_window_sensitivity_analysis(synthetic_trending_transit):
    """Verify short detrending windows absorb more transit depth than ~3x duration."""
    lc, params = synthetic_trending_transit
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)

    df = window_sensitivity_analysis(
        t,
        f,
        period=params["period"],
        t0=params["t0"],
        expected_duration_days=params["duration"],
        true_depth=params["depth"],
        window_multipliers=(0.5, 3.0, 10.0),
    )
    assert len(df) == 3
    ret_short = float(df.loc[df["multiplier"] == 0.5, "depth_retention"].iloc[0])
    ret_3x = float(df.loc[df["multiplier"] == 3.0, "depth_retention"].iloc[0])
    assert ret_3x > ret_short


def test_mocked_mast_download(monkeypatch, synthetic_noisefree_transit):
    """Test download_lightcurve offline using a mocked lightkurve search result."""
    lc, _ = synthetic_noisefree_transit
    recorded_columns = []

    class _FakeProduct:
        def download(self, flux_column="pdcsap_flux"):
            recorded_columns.append(flux_column)
            return lc

    monkeypatch.setattr(lk, "search_lightcurve", lambda *args, **kwargs: [_FakeProduct()])

    out_pdc = download_lightcurve("KIC 11446443", mission="Kepler", flux_type="pdcsap")
    out_sap = download_lightcurve("KIC 11446443", mission="Kepler", flux_type="sap")
    assert recorded_columns == ["pdcsap_flux", "sap_flux"]
    assert len(out_pdc) == len(lc)
    assert len(out_sap) == len(lc)
