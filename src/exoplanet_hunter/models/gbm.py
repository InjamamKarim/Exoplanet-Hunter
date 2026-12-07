"""XGBoost classifier on physics-informed transit features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


class TransitXGBoost:
    """Gradient boosted trees trained on physics-informed transit features."""

    def __init__(
        self,
        n_estimators: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ) -> None:
        self.feature_names: list[str] = []
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
        )

    def fit(self, X_phys: pd.DataFrame, y: np.ndarray) -> "TransitXGBoost":
        """Fit XGBoost on physics-informed tabular features."""
        self.feature_names = list(X_phys.columns)
        self.model.fit(X_phys[self.feature_names], np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X_phys: pd.DataFrame) -> np.ndarray:
        """Return positive-class probabilities of shape ``(N,)``."""
        probs = self.model.predict_proba(X_phys[self.feature_names])[:, 1]
        return np.clip(probs, 1e-6, 1.0 - 1e-6)
