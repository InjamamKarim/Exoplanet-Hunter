"""Data ingestion via MAST/lightkurve and physically motivated synthetic generator."""

from __future__ import annotations

from typing import Literal, Optional

import lightkurve as lk
import numpy as np


def download_lightcurve(
    target: str,
    mission: str = "Kepler",
    flux_type: Literal["pdcsap", "sap"] = "pdcsap",
    quarter: Optional[int] = None,
    sector: Optional[int] = None,
) -> lk.LightCurve:
    """Download a Kepler or TESS light curve from MAST using lightkurve.

    Parameters
    ----------
    target : str
        Target identifier (e.g., "KIC 11446443", "Kepler-10", "TIC 261136679").
    mission : str
        Mission name ("Kepler", "K2", or "TESS").
    flux_type : {"pdcsap", "sap"}
        Photometry product to select:
        - "pdcsap": Pre-Search Data Conditioned SAP flux (cotrending basis vectors
          applied to remove common-mode instrumental systematics).
        - "sap": Simple Aperture Photometry (raw aperture flux, preserves long-term
          stellar variability and systematics).
    quarter : int, optional
        Kepler quarter to download.
    sector : int, optional
        TESS sector to download.

    Returns
    -------
    lightkurve.LightCurve
        Normalized light curve with NaNs removed.
    """
    flux_column = "pdcsap_flux" if flux_type.lower() == "pdcsap" else "sap_flux"
    search_kwargs: dict = {"mission": mission}
    if quarter is not None:
        search_kwargs["quarter"] = quarter
    if sector is not None:
        search_kwargs["sector"] = sector

    search_result = lk.search_lightcurve(target, **search_kwargs)
    if len(search_result) == 0:
        raise ValueError(f"No light curves found for target={target!r} ({mission}).")

    lc = search_result[0].download(flux_column=flux_column)
    return lc.remove_nans().normalize()


def _trapezoid_transit_signal(
    time: np.ndarray,
    period: float,
    t0: float,
    duration: float,
    depth: float,
    ingress_fraction: float = 0.15,
) -> np.ndarray:
    """Compute a physically realistic trapezoidal transit flux profile.

    Models flat-bottomed (U-shaped, low impact parameter) vs. V-shaped (high
    impact parameter / grazing) transits via ``ingress_fraction`` in (0, 0.5].
    """
    ingress_fraction = float(np.clip(ingress_fraction, 1e-4, 0.5))
    phase = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    abs_phase = np.abs(phase)

    half_dur = 0.5 * duration
    tau = ingress_fraction * duration
    half_flat = max(0.0, half_dur - tau)

    drop = np.zeros_like(time, dtype=float)
    in_flat = abs_phase <= half_flat
    drop[in_flat] = depth

    in_slope = (abs_phase > half_flat) & (abs_phase < half_dur)
    if tau > 0:
        drop[in_slope] = depth * (half_dur - abs_phase[in_slope]) / tau

    return 1.0 - drop


def generate_synthetic_lightcurve(
    period: float = 3.5,
    t0: float = 1.0,
    duration: float = 0.12,
    depth: float = 0.01,
    baseline_days: float = 30.0,
    cadence_minutes: float = 30.0,
    ingress_fraction: float = 0.15,
    noise_std: float = 0.0,
    red_noise_amp: float = 0.0,
    stellar_trend_amp: float = 0.0,
    stellar_trend_period: float = 6.5,
    secondary_eclipse_depth: float = 0.0,
    odd_even_diff: float = 0.0,
    seed: Optional[int] = 42,
) -> lk.LightCurve:
    """Generate a synthetic lightkurve.LightCurve with known transit physics.

    Supports noise-free transits (for exact BLS unit tests), stellar rotation
    trends (for detrending sensitivity analysis), red correlated noise, and
    eclipsing-binary false positives (via ``odd_even_diff`` or
    ``secondary_eclipse_depth``).
    """
    rng = np.random.default_rng(seed)
    cadence_days = cadence_minutes / (24.0 * 60.0)
    n_points = max(50, int(round(baseline_days / cadence_days)))
    time = np.linspace(0.0, baseline_days, n_points, endpoint=False)

    # Primary transit
    if odd_even_diff > 0.0:
        # Alternate odd/even transit depths to simulate eclipsing binary
        epoch_idx = np.round((time - t0) / period).astype(int)
        depth_even = max(0.0, depth - 0.5 * odd_even_diff)
        depth_odd = depth + 0.5 * odd_even_diff
        flux_even = _trapezoid_transit_signal(
            time, period, t0, duration, depth_even, ingress_fraction
        )
        flux_odd = _trapezoid_transit_signal(
            time, period, t0, duration, depth_odd, ingress_fraction
        )
        flux = np.where(epoch_idx % 2 == 0, flux_even, flux_odd)
    else:
        flux = _trapezoid_transit_signal(
            time, period, t0, duration, depth, ingress_fraction
        )

    # Optional secondary eclipse at phase 0.5 (eclipsing binary)
    if secondary_eclipse_depth > 0.0:
        sec_flux = _trapezoid_transit_signal(
            time, period, t0 + 0.5 * period, duration, secondary_eclipse_depth, ingress_fraction
        )
        flux = flux * sec_flux

    # Low-frequency stellar rotation / instrumental trend
    if stellar_trend_amp > 0.0:
        trend = 1.0 + stellar_trend_amp * (
            np.sin(2.0 * np.pi * time / stellar_trend_period)
            + 0.4 * np.cos(2.0 * np.pi * time / (1.7 * stellar_trend_period))
        )
        flux = flux * trend

    # Correlated (red) noise via AR(1) process
    if red_noise_amp > 0.0:
        ar = np.zeros(n_points)
        eps = rng.normal(0.0, red_noise_amp * np.sqrt(1.0 - 0.92**2), size=n_points)
        for i in range(1, n_points):
            ar[i] = 0.92 * ar[i - 1] + eps[i]
        flux = flux + ar

    # White photon noise
    if noise_std > 0.0:
        flux = flux + rng.normal(0.0, noise_std, size=n_points)

    flux_err = np.full(n_points, max(noise_std, 1e-5), dtype=float)
    return lk.LightCurve(time=time, flux=flux, flux_err=flux_err)
