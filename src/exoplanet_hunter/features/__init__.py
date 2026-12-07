"""Phase 2: Physics-informed feature engineering and statistical EDA."""

from exoplanet_hunter.features.eda import (
    LeakageAuditResult,
    NoiseStationarityReport,
    analyze_noise_and_stationarity,
    audit_data_leakage,
)
from exoplanet_hunter.features.physics import (
    PHYSICS_FEATURE_NAMES,
    PhaseFoldResult,
    extract_physics_features,
    phase_fold_lightcurve,
)

__all__ = [
    "LeakageAuditResult",
    "NoiseStationarityReport",
    "PHYSICS_FEATURE_NAMES",
    "PhaseFoldResult",
    "analyze_noise_and_stationarity",
    "audit_data_leakage",
    "extract_physics_features",
    "phase_fold_lightcurve",
]
