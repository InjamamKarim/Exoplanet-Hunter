"""1D-CNN for phase-folded transit morphology classification (U-shape vs. V-shape)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import tensorflow as tf


def preprocess_phase_curves(X_phase: np.ndarray) -> np.ndarray:
    """Center and standardize each phase-folded light curve for 1D-CNN input.

    Converts flux into standardized transit-dip signal ``(median - flux) / scale``
    with shape ``(N, phase_bins, 1)``.
    """
    arr = np.asarray(X_phase, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    med = np.median(arr, axis=1, keepdims=True)
    dip = med - arr
    scale = np.std(dip, axis=1, keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    normed = dip / scale
    return normed[..., np.newaxis]


def build_1d_cnn(input_length: int = 2048) -> tf.keras.Model:
    """Build a 1D Convolutional Neural Network with a named final conv layer for Grad-CAM."""
    inputs = tf.keras.Input(shape=(input_length, 1), name="phase_flux")
    x = tf.keras.layers.Conv1D(16, kernel_size=7, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=4)(x)
    x = tf.keras.layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=4)(x)
    x = tf.keras.layers.Conv1D(
        64, kernel_size=5, padding="same", activation="relu", name="last_conv1d"
    )(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="planet_prob")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Transit1DCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


class TransitCNN:
    """Scikit-learn-style wrapper around the 1D-CNN for phase-folded light curves."""

    def __init__(
        self,
        input_length: int = 2048,
        epochs: int = 12,
        batch_size: int = 16,
        random_state: int = 42,
    ) -> None:
        self.input_length = input_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        tf.keras.utils.set_random_seed(random_state)
        self.model = build_1d_cnn(input_length=input_length)

    def fit(
        self,
        X_phase: np.ndarray,
        y: np.ndarray,
        validation_data: Optional[tuple[np.ndarray, np.ndarray]] = None,
        verbose: int = 0,
    ) -> "TransitCNN":
        """Train the 1D-CNN on phase-folded light curves."""
        X_in = preprocess_phase_curves(X_phase)
        y_in = np.asarray(y, dtype=np.float32)

        val_arg = None
        if validation_data is not None:
            val_arg = (
                preprocess_phase_curves(validation_data[0]),
                np.asarray(validation_data[1], dtype=np.float32),
            )

        self.model.fit(
            X_in,
            y_in,
            validation_data=val_arg,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=verbose,
        )
        return self

    def predict_proba(self, X_phase: np.ndarray) -> np.ndarray:
        """Return positive-class probabilities of shape ``(N,)``."""
        X_in = preprocess_phase_curves(X_phase)
        preds = self.model.predict(X_in, verbose=0).reshape(-1)
        return np.clip(preds, 1e-6, 1.0 - 1e-6)
