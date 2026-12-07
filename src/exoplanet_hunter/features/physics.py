"""Physics-informed feature engineering and phase-folding for transit morphology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from exoplanet_hunter.data.bls import BLSResult, compute_transit_snr

PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    "transit_depth",
    "rp_rstar_ratio",
    "duration_t14",
    "duration_phase_ratio",
    "ingress_slope",
    "shape_u_vs_v",
    "odd_even_depth_diff",
    "odd_even_sigma",
    "secondary_eclipse_depth",
    "snr",
    "sde",
    "oot_rms",
)


@dataclass
class PhaseFoldResult:
    """Phase-folded light curve on both raw and uniformly binned grids."""

    phase_grid: np.ndarray
    binned_flux: np.ndarray
    raw_phase: np.ndarray
    raw_flux: np.ndarray


def phase_fold_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    n_bins: int = 2048,
) -> PhaseFoldResult:
    """Fold light curve on (period, t0) onto phase [-0.5, 0.5) and bin to n_bins."""
    t = np.asarray(time, dtype=float)
    f = np.asarray(flux, dtype=float)
    if period <= 0:
        raise ValueError("Period must be strictly positive.")

    raw_phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
    order = np.argsort(raw_phase)
    sorted_phase = raw_phase[order]
    sorted_flux = f[order]

    edges = np.linspace(-0.5, 0.5, n_bins + 1)
    phase_grid = 0.5 * (edges[:-1] + edges[1:])
    bin_idx = np.clip(np.digitize(sorted_phase, edges) - 1, 0, n_bins - 1)

    binned = np.full(n_bins, np.nan, dtype=float)
    for b in range(n_bins):
        mask = bin_idx == b
        if np.any(mask):
            binned[b] = float(np.median(sorted_flux[mask]))

    # Interpolate any empty phase bins so the 1D-CNN receives a clean 2048-vector
    finite = np.isfinite(binned)
    if np.any(finite):
        if not np.all(finite):
            binned = np.interp(phase_grid, phase_grid[finite], binned[finite])
    else:
        binned = np.ones(n_bins, dtype=float)

    return PhaseFoldResult(
        phase_grid=phase_grid,
        binned_flux=binned,
        raw_phase=sorted_phase,
        raw_flux=sorted_flux,
    )


def _compute_ingress_slope_and_shape(
    phase_days: np.ndarray,
    flux: np.ndarray,
    duration: float,
    oot_level: float,
    depth: float,
) -> tuple[float, float]:
    """Estimate ingress/egress slope (flux/day) and U-vs-V shape index."""
    half_dur = 0.5 * duration
    if half_dur <= 0 or depth <= 1e-12:
        return 0.0, 0.0

    # Ingress/egress wings: [0.25*half_dur, 1.0*half_dur]
    abs_p = np.abs(phase_days)
    wing_mask = (abs_p >= 0.25 * half_dur) & (abs_p <= half_dur)
    core_mask = abs_p <= 0.25 * half_dur

    if np.sum(wing_mask) >= 2:
        # Linear regression of (oot_level - flux) vs |phase|
        x = abs_p[wing_mask]
        y = oot_level - flux[wing_mask]
        x_centered = x - np.mean(x)
        denom = float(np.sum(x_centered**2))
        slope = float(-np.sum(x_centered * (y - np.mean(y))) / denom) if denom > 1e-15 else 0.0
        ingress_slope = max(0.0, slope)
    else:
        ingress_slope = 0.0

    # U-shape vs V-shape: ratio of wing drop to core drop (U-shape -> closer to 1.0)
    if np.sum(core_mask) >= 1 and np.sum(wing_mask) >= 1:
        core_drop = oot_level - float(np.median(flux[core_mask]))
        wing_drop = oot_level - float(np.median(flux[wing_mask]))
        shape_u_vs_v = float(np.clip(wing_drop / max(core_drop, 1e-9), 0.0, 1.5))
    else:
        shape_u_vs_v = 0.0

    return ingress_slope, shape_u_vs_v


def extract_physics_features(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration: float,
    bls_result: Optional[BLSResult] = None,
    include_leakage_metadata: bool = False,
) -> dict[str, float]:
    """Extract physics-informed transit features for ML and interpretability.

    Features encode transit geometry (depth, T14, ingress slope, U-vs-V shape)
    and astrophysical false-positive diagnostics (odd/even depth difference,
    secondary eclipse depth).
    """
    t = np.asarray(time, dtype=float)
    f = np.asarray(flux, dtype=float)

    phase_days = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase_days) <= 0.5 * duration
    oot_mask = ~in_transit

    oot_flux = f[oot_mask] if np.any(oot_mask) else f
    in_flux = f[in_transit] if np.any(in_transit) else f
    oot_level = float(np.median(oot_flux))
    oot_rms = float(np.std(oot_flux)) if len(oot_flux) > 1 else 0.0

    depth = max(0.0, oot_level - float(np.median(in_flux)))
    rp_rstar = float(np.sqrt(depth))

    ingress_slope, shape_u_vs_v = _compute_ingress_slope_and_shape(
        phase_days, f, duration, oot_level, depth
    )

    # Odd vs. Even transit depth test (eclipsing binary diagnostic)
    epoch_idx = np.round((t - t0) / period).astype(int)
    even_mask = in_transit & (epoch_idx % 2 == 0)
    odd_mask = in_transit & (epoch_idx % 2 != 0)

    if np.any(even_mask) and np.any(odd_mask):
        depth_even = max(0.0, oot_level - float(np.mean(f[even_mask])))
        depth_odd = max(0.0, oot_level - float(np.mean(f[odd_mask])))
        odd_even_diff = float(abs(depth_odd - depth_even))
        se = oot_rms * float(np.sqrt(1.0 / np.sum(even_mask) + 1.0 / np.sum(odd_mask)))
        odd_even_sigma = float(odd_even_diff / se) if se > 1e-12 else 0.0
    else:
        odd_even_diff = 0.0
        odd_even_sigma = 0.0

    # Secondary eclipse check near phase +/- 0.5
    sec_phase_days = ((t - (t0 + 0.5 * period) + 0.5 * period) % period) - 0.5 * period
    sec_mask = np.abs(sec_phase_days) <= 0.5 * duration
    if np.any(sec_mask):
        secondary_depth = max(0.0, oot_level - float(np.median(f[sec_mask])))
    else:
        secondary_depth = 0.0

    snr = bls_result.snr if bls_result is not None else compute_transit_snr(f, in_transit)
    sde = bls_result.sde if bls_result is not None else 0.0

    features: dict[str, float] = {
        "transit_depth": float(depth),
        "rp_rstar_ratio": rp_rstar,
        "duration_t14": float(duration),
        "duration_phase_ratio": float(duration / period) if period > 0 else 0.0,
        "ingress_slope": float(ingress_slope),
        "shape_u_vs_v": float(shape_u_vs_v),
        "odd_even_depth_diff": odd_even_diff,
        "odd_even_sigma": odd_even_sigma,
        "secondary_eclipse_depth": float(secondary_depth),
        "snr": float(snr),
        "sde": float(sde),
        "oot_rms": oot_rms,
    }

    if include_leakage_metadata:
        features["baseline_days"] = float(np.max(t) - np.min(t)) if len(t) > 1 else 0.0
        features["cadence_count"] = float(len(t))

    return features
