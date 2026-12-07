"""Phase 1: Data acquisition, detrending, and BLS signal detection."""

from exoplanet_hunter.data.bls import BLSResult, compute_transit_snr, run_bls
from exoplanet_hunter.data.detrending import (
    DetrendResult,
    detrend_lightcurve,
    window_sensitivity_analysis,
)
from exoplanet_hunter.data.ingestion import (
    download_lightcurve,
    generate_synthetic_lightcurve,
)

__all__ = [
    "BLSResult",
    "DetrendResult",
    "compute_transit_snr",
    "detrend_lightcurve",
    "download_lightcurve",
    "generate_synthetic_lightcurve",
    "run_bls",
    "window_sensitivity_analysis",
]
