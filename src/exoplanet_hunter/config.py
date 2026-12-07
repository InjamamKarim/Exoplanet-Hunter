"""Centralized configuration dataclasses for Exoplanet-Hunter."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DetrendConfig:
    """Configuration for light curve detrending."""

    method: str = "savgol"  # "savgol", "biweight", "cosine"
    window_length: int = 101  # Must be odd for Savitzky-Golay
    polyorder: int = 2
    wotan_window_days: float = 0.5


@dataclass(frozen=True)
class BLSConfig:
    """Configuration for Box Least Squares transit search."""

    min_period: float = 0.5
    max_period: float = 20.0
    n_periods: int = 2000
    durations: tuple[float, ...] = (0.04, 0.08, 0.12, 0.16, 0.22)
    nan_policy: str = "raise"  # "raise" or "interpolate"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the Hybrid 1D-CNN + XGBoost ensemble."""

    phase_bins: int = 2048
    cnn_epochs: int = 15
    cnn_batch_size: int = 16
    random_state: int = 42
