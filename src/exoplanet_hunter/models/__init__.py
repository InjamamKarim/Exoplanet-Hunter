"""Phase 3: Hybrid 1D-CNN + XGBoost modeling, SHAP/Grad-CAM explainability, and ablation."""

from exoplanet_hunter.models.ablation import generate_benchmark_dataset, run_ablation_study
from exoplanet_hunter.models.cnn import TransitCNN, build_1d_cnn
from exoplanet_hunter.models.ensemble import HybridExoplanetEnsemble
from exoplanet_hunter.models.explainability import (
    ShapExplanationResult,
    compute_gradcam_1d,
    compute_shap_explanations,
)
from exoplanet_hunter.models.gbm import TransitXGBoost

__all__ = [
    "HybridExoplanetEnsemble",
    "ShapExplanationResult",
    "TransitCNN",
    "TransitXGBoost",
    "build_1d_cnn",
    "compute_gradcam_1d",
    "compute_shap_explanations",
    "generate_benchmark_dataset",
    "run_ablation_study",
]
