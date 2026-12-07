"""Dual Explainability Framework: SHAP (XGBoost) and 1D-adapted Grad-CAM (CNN)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from exoplanet_hunter.models.cnn import TransitCNN, preprocess_phase_curves
from exoplanet_hunter.models.gbm import TransitXGBoost


@dataclass
class ShapExplanationResult:
    """Global and local SHAP attributions for the XGBoost physics model."""

    shap_values: np.ndarray
    base_value: float
    feature_names: list[str]
    global_importance: pd.DataFrame


def compute_shap_explanations(
    xgb_model: TransitXGBoost,
    X_phys: pd.DataFrame,
) -> ShapExplanationResult:
    """Compute global and per-candidate SHAP values using TreeExplainer (with safe fallback)."""
    X_ordered = X_phys[xgb_model.feature_names]
    try:
        explainer = shap.TreeExplainer(xgb_model.model)
        sv = explainer.shap_values(X_ordered)
        if isinstance(sv, list):
            sv = sv[1]
        sv_arr = np.asarray(sv, dtype=float)
        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            base_val = float(np.asarray(ev).reshape(-1)[-1])
        else:
            base_val = float(ev)
    except ValueError:
        # XGBoost 3.2+ serializes base_score as '[5E-1]', which shap 0.49 TreeExplainer
        # fails to parse; fall back to shap.Explainer (Permutation/Exact) on predict_proba.
        def _pred_fn(data: np.ndarray) -> np.ndarray:
            df_in = pd.DataFrame(data, columns=xgb_model.feature_names)
            return xgb_model.model.predict_proba(df_in)[:, 1]

        bg = X_ordered.to_numpy(dtype=float)
        explainer = shap.Explainer(_pred_fn, bg)
        exp = explainer(bg)
        sv_arr = np.asarray(exp.values, dtype=float)
        base_val = float(np.mean(exp.base_values))

    mean_abs = np.mean(np.abs(sv_arr), axis=0)
    importance_df = (
        pd.DataFrame(
            {
                "feature": xgb_model.feature_names,
                "mean_abs_shap": mean_abs,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return ShapExplanationResult(
        shap_values=sv_arr,
        base_value=base_val,
        feature_names=list(xgb_model.feature_names),
        global_importance=importance_df,
    )


def compute_gradcam_1d(
    cnn_model: TransitCNN,
    phase_curve: np.ndarray,
    layer_name: str = "last_conv1d",
) -> np.ndarray:
    """Compute 1D-adapted Grad-CAM saliency map over a phase-folded light curve.

    Returns a normalized saliency array in [0, 1] with the same length as
    ``phase_curve`` (e.g. 2048), highlighting ingress/egress and transit bottom.
    """
    raw = np.asarray(phase_curve, dtype=np.float32).reshape(-1)
    target_len = len(raw)
    x_in = preprocess_phase_curves(raw)

    grad_model = tf.keras.Model(
        inputs=cnn_model.model.inputs,
        outputs=[cnn_model.model.get_layer(layer_name).output, cnn_model.model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(tf.convert_to_tensor(x_in))
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return np.zeros(target_len, dtype=float)

    # Global-average-pool gradients over temporal axis -> channel weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_map = conv_outputs[0]  # (T_conv, C)
    cam = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    cam = tf.nn.relu(cam).numpy()

    # Upsample CAM back to original phase-folded length (e.g. 2048)
    x_old = np.linspace(0.0, 1.0, len(cam))
    x_new = np.linspace(0.0, 1.0, target_len)
    cam_upsampled = np.interp(x_new, x_old, cam)

    max_val = float(np.max(cam_upsampled))
    if max_val > 1e-12:
        cam_upsampled = cam_upsampled / max_val
    else:
        cam_upsampled = np.zeros(target_len, dtype=float)

    return cam_upsampled.astype(float)
