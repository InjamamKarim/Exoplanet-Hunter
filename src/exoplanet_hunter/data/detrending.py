"""Detrending via Savitzky-Golay (lightkurve) and Wotan, plus window sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional

import lightkurve as lk
import numpy as np
import pandas as pd
from wotan import flatten as wotan_flatten

from exoplanet_hunter.data.bls import compute_transit_snr


@dataclass
class DetrendResult:
    """Output of light curve detrending."""

    time: np.ndarray
    detrended_flux: np.ndarray
    trend: np.ndarray
    method: str
    window_param: float


def _ensure_odd_window(window_length: int, n_points: int, polyorder: int) -> int:
    """Clamp and enforce an odd Savitzky-Golay window length > polyorder."""
    max_odd = n_points if n_points % 2 == 1 else n_points - 1
    w = min(int(window_length), max_odd)
    if w % 2 == 0:
        w -= 1
    min_odd = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3
    return max(w, min_odd)


def detrend_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: Optional[np.ndarray] = None,
    method: Literal["savgol", "biweight", "cosine"] = "savgol",
    window_length: int = 101,
    polyorder: int = 2,
    wotan_window_days: float = 0.5,
) -> DetrendResult:
    """Remove low-frequency stellar variability while preserving transit signals.

    Parameters
    ----------
    time : np.ndarray
        Time array in days.
    flux : np.ndarray
        Raw (or normalized) flux array.
    flux_err : np.ndarray, optional
        Flux uncertainties.
    method : {"savgol", "biweight", "cosine"}
        - "savgol": Savitzky-Golay filter via ``lightkurve.LightCurve.flatten``.
        - "biweight": Tukey's biweight via ``wotan.flatten``.
        - "cosine": Robust cosine filter via ``wotan.flatten``.
    window_length : int
        Odd cadence window length for Savitzky-Golay.
    polyorder : int
        Polynomial order for Savitzky-Golay.
    wotan_window_days : float
        Window length in days for Wotan methods.
    """
    time_arr = np.asarray(time, dtype=float)
    flux_arr = np.asarray(flux, dtype=float)

    if method == "savgol":
        w = _ensure_odd_window(window_length, len(flux_arr), polyorder)
        lc = lk.LightCurve(time=time_arr, flux=flux_arr, flux_err=flux_err)
        flat_lc, trend_lc = lc.flatten(
            window_length=w, polyorder=polyorder, return_trend=True
        )
        return DetrendResult(
            time=time_arr,
            detrended_flux=np.asarray(flat_lc.flux.value, dtype=float),
            trend=np.asarray(trend_lc.flux.value, dtype=float),
            method="savgol",
            window_param=float(w),
        )

    if method in ("biweight", "cosine"):
        flat_flux, trend_flux = wotan_flatten(
            time_arr,
            flux_arr,
            window_length=float(wotan_window_days),
            method=method,
            return_trend=True,
        )
        # Replace any edge NaNs from wotan with 1.0 / median trend
        med = float(np.nanmedian(flux_arr))
        trend_clean = np.where(np.isfinite(trend_flux), trend_flux, med)
        flat_clean = np.where(np.isfinite(flat_flux), flat_flux, flux_arr / trend_clean)
        return DetrendResult(
            time=time_arr,
            detrended_flux=np.asarray(flat_clean, dtype=float),
            trend=np.asarray(trend_clean, dtype=float),
            method=method,
            window_param=float(wotan_window_days),
        )

    raise ValueError(f"Unsupported detrending method: {method!r}")


def window_sensitivity_analysis(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    expected_duration_days: float,
    true_depth: Optional[float] = None,
    window_multipliers: Iterable[float] = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0),
    method: Literal["savgol", "biweight", "cosine"] = "savgol",
    polyorder: int = 2,
) -> pd.DataFrame:
    """Quantify transit distortion vs. correlated noise across detrending window lengths.

    Sweeps ``window_length = multiplier * expected_duration_days`` (where ~3x is
    the physical sweet spot). Returns a DataFrame with ``multiplier``,
    ``window_days``, ``window_cadences``, ``recovered_depth``, ``depth_retention``,
    ``oot_rms``, and ``snr``.
    """
    time_arr = np.asarray(time, dtype=float)
    flux_arr = np.asarray(flux, dtype=float)
    cadence_days = float(np.median(np.diff(np.sort(time_arr))))

    phase = ((time_arr - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) <= 0.5 * expected_duration_days

    rows = []
    for mult in window_multipliers:
        win_days = float(mult) * float(expected_duration_days)
        win_cadences = max(5, int(round(win_days / cadence_days)))
        if win_cadences % 2 == 0:
            win_cadences += 1

        res = detrend_lightcurve(
            time_arr,
            flux_arr,
            method=method,
            window_length=win_cadences,
            polyorder=polyorder,
            wotan_window_days=win_days,
        )
        f = res.detrended_flux
        oot = f[~in_transit]
        it = f[in_transit]

        oot_med = float(np.median(oot)) if len(oot) > 0 else 1.0
        it_med = float(np.median(it)) if len(it) > 0 else oot_med
        recovered_depth = max(0.0, oot_med - it_med)
        oot_rms = float(np.std(oot)) if len(oot) > 1 else 0.0
        snr = compute_transit_snr(f, in_transit)
        retention = (
            recovered_depth / true_depth
            if (true_depth is not None and true_depth > 0)
            else np.nan
        )

        rows.append(
            {
                "multiplier": float(mult),
                "window_days": win_days,
                "window_cadences": int(win_cadences),
                "recovered_depth": recovered_depth,
                "depth_retention": retention,
                "oot_rms": oot_rms,
                "snr": snr,
            }
        )

    return pd.DataFrame(rows)
