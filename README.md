# Exoplanet-Hunter

Physics-informed exoplanet transit detection, statistical leakage auditing, hybrid 1D-CNN + XGBoost modeling, dual explainability (SHAP + 1D Grad-CAM), controlled ablation studies, and an interactive Plotly Dash verification dashboard.

## Architecture

- **Phase 1 — Data Acquisition & Signal Processing** (`src/exoplanet_hunter/data/`):
  - `ingestion.py`: MAST downloads via `lightkurve` (supporting `PDCSAP` vs. `SAP` flux) and a physically motivated synthetic light-curve generator (trapezoidal U/V transits, stellar rotation trends, AR(1) red noise, and eclipsing binary odd/even asymmetry + secondary eclipses).
  - `detrending.py`: Savitzky-Golay (`lightkurve.LightCurve.flatten`) and Wotan (`biweight`, `cosine`) detrending, plus `window_sensitivity_analysis` sweeping window multipliers around ~3x transit duration.
  - `bls.py`: `astropy.timeseries.BoxLeastSquares` with two-stage period refinement, matched-filter SNR hypothesis testing, and explicit edge-case handling (NaN policy `raise`/`interpolate`, flat-line zero-variance guard).

- **Phase 2 — Physical & Statistical EDA** (`src/exoplanet_hunter/features/`):
  - `physics.py`: Transit depth $\delta \approx (R_p/R_*)^2$, $T_{14}$ duration, ingress/egress slope, U-vs-V shape index, odd/even depth difference & significance, secondary eclipse depth, and 2048-bin phase-folding.
  - `eda.py`: Augmented Dickey-Fuller (`adfuller`) stationarity test, Levene heteroscedasticity check, white vs. red noise binned RMS decomposition, and `audit_data_leakage` (detecting spurious correlation with observation baseline/cadence count).

- **Phase 3 — Hybrid Modeling, Explainability & Ablation** (`src/exoplanet_hunter/models/`):
  - `cnn.py` + `gbm.py` + `ensemble.py`: Validation-weighted Hybrid Ensemble combining a 1D-CNN on 2048-bin phase-folded curves with XGBoost on physics-informed features.
  - `explainability.py`: Global & local SHAP (`TreeExplainer`) + 1D-adapted Grad-CAM on the final `Conv1D` layer.
  - `ablation.py`: Controlled ablation comparing Full Hybrid Pipeline vs. Ablate Detrending vs. Ablate Phase-Fold vs. Ablate Physics.

- **Phase 4 — Interactive Dash App & Testing** (`src/exoplanet_hunter/viz/`, `tests/`, `Dockerfile`):
  - `app.py`: Plotly Dash app with an interactive period slider for dynamic phase-folding, 1D-CNN Grad-CAM saliency overlay, SHAP force breakdown, BLS periodogram, and detrending sensitivity / noise diagnostics.

## Quickstart

```bash
# Install editable package
pip install -e .

# Run full offline pytest suite
pytest

# Run end-to-end pipeline & ablation report
python scripts/run_pipeline.py

# Launch interactive Dash dashboard at http://localhost:8050
python app.py
```

## Docker

```bash
docker build -t exoplanet-hunter .
docker run -p 8050:8050 exoplanet-hunter
```
