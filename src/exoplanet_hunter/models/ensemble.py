"""Hybrid Ensemble combining 1D-CNN morphology and XGBoost physics features."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from exoplanet_hunter.models.cnn import TransitCNN
from exoplanet_hunter.models.gbm import TransitXGBoost


class HybridExoplanetEnsemble:
    """Validation-weighted ensemble of TransitCNN and TransitXGBoost."""

    def __init__(
        self,
        cnn: Optional[TransitCNN] = None,
        xgb: Optional[TransitXGBoost] = None,
        cnn_weight: float = 0.5,
    ) -> None:
        self.cnn = cnn or TransitCNN()
        self.xgb = xgb or TransitXGBoost()
        self.cnn_weight = float(cnn_weight)
        self.xgb_weight = 1.0 - self.cnn_weight

    def optimize_weights(
        self,
        X_phase_val: np.ndarray,
        X_phys_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> float:
        """Grid-search ensemble weight on validation set to maximize AUC / minimize log-loss."""
        p_cnn = self.cnn.predict_proba(X_phase_val)
        p_xgb = self.xgb.predict_proba(X_phys_val)
        y_arr = np.asarray(y_val, dtype=int)

        best_w = 0.5
        best_score = (-np.inf, -np.inf)  # (roc_auc, -log_loss)
        for w in np.linspace(0.0, 1.0, 21):
            p_blend = w * p_cnn + (1.0 - w) * p_xgb
            auc = roc_auc_score(y_arr, p_blend) if len(np.unique(y_arr)) > 1 else 0.5
            ll = log_loss(y_arr, p_blend, labels=[0, 1])
            score = (round(float(auc), 6), -float(ll))
            if score > best_score:
                best_score = score
                best_w = float(w)

        self.cnn_weight = best_w
        self.xgb_weight = 1.0 - best_w
        return self.cnn_weight

    def fit(
        self,
        X_phase_train: np.ndarray,
        X_phys_train: pd.DataFrame,
        y_train: np.ndarray,
        X_phase_val: Optional[np.ndarray] = None,
        X_phys_val: Optional[pd.DataFrame] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "HybridExoplanetEnsemble":
        """Train both base learners and optionally optimize ensemble weights on validation."""
        val_cnn = (
            (X_phase_val, y_val)
            if (X_phase_val is not None and y_val is not None)
            else None
        )
        self.cnn.fit(X_phase_train, y_train, validation_data=val_cnn)
        self.xgb.fit(X_phys_train, y_train)

        if X_phase_val is not None and X_phys_val is not None and y_val is not None:
            self.optimize_weights(X_phase_val, X_phys_val, y_val)
        return self

    def predict_proba(self, X_phase: np.ndarray, X_phys: pd.DataFrame) -> np.ndarray:
        """Return blended positive-class probabilities."""
        p_cnn = self.cnn.predict_proba(X_phase)
        p_xgb = self.xgb.predict_proba(X_phys)
        return np.clip(self.cnn_weight * p_cnn + self.xgb_weight * p_xgb, 1e-6, 1.0 - 1e-6)
