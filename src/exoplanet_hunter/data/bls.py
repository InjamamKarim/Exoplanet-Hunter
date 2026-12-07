"""Box Least Squares (BLS) signal detection and statistical SNR hypothesis testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from astropy.timeseries import BoxLeastSquares

from exoplanet_hunter.config import BLSConfig


@dataclass
class BLSResult:
    """Container for Box Least Squares periodogram and best-fit transit parameters."""

    periods: np.ndarray
    power: np.ndarray
    best_period: float
    best_t0: float
    best_duration: float
    best_depth: float
    max_power: float
    snr: float
    sde: float
    n_in_transit: int
    oot_std: float


def compute_transit_snr(flux: np.ndarray, in_transit_mask: np.ndarray) -> float:
    """Compute matched-filter Signal-to-Noise Ratio:

        SNR = (delta / sigma_out_of_transit) * sqrt(N_in_transit)

    Returns 0.0 safely when out-of-transit variance is zero or masks are empty.
    """
    f = np.asarray(flux, dtype=float)
    mask = np.asarray(in_transit_mask, dtype=bool)
    n_in = int(np.sum(mask))
    n_out = int(np.sum(~mask))
    if n_in == 0 or n_out < 2:
        return 0.0

    oot_flux = f[~mask]
    in_flux = f[mask]
    oot_std = float(np.std(oot_flux))
    if oot_std <= 1e-15 or not np.isfinite(oot_std):
        return 0.0

    delta = float(np.mean(oot_flux) - np.mean(in_flux))
    return float((delta / oot_std) * np.sqrt(n_in))


def _handle_nans(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: Optional[np.ndarray],
    nan_policy: str,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Validate or interpolate NaN values in time/flux arrays."""
    has_nan = bool(np.isnan(time).any() or np.isnan(flux).any())
    if flux_err is not None:
        has_nan = has_nan or bool(np.isnan(flux_err).any())

    if not has_nan:
        return time, flux, flux_err

    if nan_policy == "raise":
        raise ValueError("Light curve contains NaN values (nan_policy='raise').")

    if nan_policy == "interpolate":
        valid_time = np.isfinite(time)
        t_clean = time[valid_time]
        f_raw = flux[valid_time]
        valid_flux = np.isfinite(f_raw)
        if np.sum(valid_flux) < 3:
            raise ValueError("Insufficient finite flux points for interpolation.")
        f_interp = np.interp(t_clean, t_clean[valid_flux], f_raw[valid_flux])
        err_interp = None
        if flux_err is not None:
            e_raw = flux_err[valid_time]
            valid_err = np.isfinite(e_raw)
            if np.sum(valid_err) >= 1:
                err_interp = np.interp(t_clean, t_clean[valid_err], e_raw[valid_err])
            else:
                err_interp = np.full_like(f_interp, 1e-4)
        return t_clean, f_interp, err_interp

    raise ValueError(f"Unknown nan_policy: {nan_policy!r}. Expected 'raise' or 'interpolate'.")


def run_bls(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: Optional[np.ndarray] = None,
    config: Optional[BLSConfig] = None,
) -> BLSResult:
    """Run Box Least Squares transit search with edge-case protection and SNR test.

    Handles:
    - NaNs via ``config.nan_policy`` ("raise" or "interpolate").
    - Flat-line / zero-variance light curves: returns zero power and SNR=0.0
      without division-by-zero errors.
    - Two-stage period grid (coarse search + fine local refinement around peak)
      for sub-milliday period precision.
    """
    cfg = config or BLSConfig()
    t = np.asarray(time, dtype=float)
    f = np.asarray(flux, dtype=float)
    err = np.asarray(flux_err, dtype=float) if flux_err is not None else None

    t, f, err = _handle_nans(t, f, err, cfg.nan_policy)

    baseline = float(np.max(t) - np.min(t)) if len(t) > 1 else 1.0
    max_p = min(cfg.max_period, max(cfg.min_period + 0.1, 0.9 * baseline))
    periods = np.linspace(cfg.min_period, max_p, cfg.n_periods)

    # Flat-line / zero-variance guard
    if len(f) < 5 or float(np.std(f)) < 1e-12:
        return BLSResult(
            periods=periods,
            power=np.zeros_like(periods),
            best_period=float(periods[0]),
            best_t0=float(t[0]) if len(t) > 0 else 0.0,
            best_duration=float(cfg.durations[0]),
            best_depth=0.0,
            max_power=0.0,
            snr=0.0,
            sde=0.0,
            n_in_transit=0,
            oot_std=0.0,
        )

    # Filter durations strictly smaller than minimum period
    valid_durations = np.array([d for d in cfg.durations if d < 0.8 * cfg.min_period])
    if len(valid_durations) == 0:
        valid_durations = np.array([0.2 * cfg.min_period])

    bls = BoxLeastSquares(t, f, dy=err)
    res = bls.power(periods, valid_durations)

    power = np.nan_to_num(np.asarray(res.power, dtype=float), nan=0.0)
    best_idx = int(np.argmax(power))
    coarse_period = float(res.period[best_idx])

    # Local fine refinement around coarse peak for sub-milliday accuracy
    span = max(0.05, 2.0 * (periods[1] - periods[0])) if len(periods) > 1 else 0.05
    fine_min = max(cfg.min_period, coarse_period - span)
    fine_max = min(max_p, coarse_period + span)
    fine_periods = np.linspace(fine_min, fine_max, 500)
    fine_res = bls.power(fine_periods, valid_durations)
    fine_power = np.nan_to_num(np.asarray(fine_res.power, dtype=float), nan=0.0)
    fine_idx = int(np.argmax(fine_power))

    best_period = float(fine_res.period[fine_idx])
    best_t0 = float(fine_res.transit_time[fine_idx])
    best_duration = float(fine_res.duration[fine_idx])
    best_depth = float(fine_res.depth[fine_idx])
    max_power = float(fine_power[fine_idx])

    # Compute in-transit mask for hypothesis-testing SNR
    phase = ((t - best_t0 + 0.5 * best_period) % best_period) - 0.5 * best_period
    in_transit = np.abs(phase) <= 0.5 * best_duration
    n_in = int(np.sum(in_transit))
    oot_std = float(np.std(f[~in_transit])) if np.sum(~in_transit) > 1 else 0.0
    snr = compute_transit_snr(f, in_transit)

    # Signal Detection Efficiency (SDE)
    p_std = float(np.std(power))
    sde = float((max_power - float(np.mean(power))) / p_std) if p_std > 1e-12 else 0.0

    return BLSResult(
        periods=periods,
        power=power,
        best_period=best_period,
        best_t0=best_t0,
        best_duration=best_duration,
        best_depth=best_depth,
        max_power=max_power,
        snr=snr,
        sde=sde,
        n_in_transit=n_in,
        oot_std=oot_std,
    )
