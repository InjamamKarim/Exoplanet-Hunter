"""Interactive Plotly Dash application with dynamic phase-folding, Grad-CAM, and SHAP."""

from __future__ import annotations

import dash
from dash import Input, Output, dcc, html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from exoplanet_hunter.data.bls import run_bls
from exoplanet_hunter.data.detrending import detrend_lightcurve, window_sensitivity_analysis
from exoplanet_hunter.data.ingestion import generate_synthetic_lightcurve
from exoplanet_hunter.features.eda import analyze_noise_and_stationarity
from exoplanet_hunter.features.physics import (
    PHYSICS_FEATURE_NAMES,
    extract_physics_features,
    phase_fold_lightcurve,
)
from exoplanet_hunter.models.ablation import generate_benchmark_dataset
from exoplanet_hunter.models.cnn import TransitCNN
from exoplanet_hunter.models.ensemble import HybridExoplanetEnsemble
from exoplanet_hunter.models.explainability import (
    compute_gradcam_1d,
    compute_shap_explanations,
)
from exoplanet_hunter.models.gbm import TransitXGBoost


def _prepare_demo_state() -> dict:
    """Train a lightweight hybrid ensemble and prepare three representative candidates."""
    ds = generate_benchmark_dataset(n_samples=36, phase_bins=2048, seed=42)
    ensemble = HybridExoplanetEnsemble(
        cnn=TransitCNN(input_length=2048, epochs=6, batch_size=8, random_state=42),
        xgb=TransitXGBoost(n_estimators=80, random_state=42),
    )
    ensemble.fit(
        ds.X_phase_detrended,
        ds.X_phys_detrended,
        ds.labels,
    )

    candidates = {
        "planet_u": {
            "label": "Confirmed Planet (U-Shape, P=3.50 d)",
            "lc": generate_synthetic_lightcurve(
                period=3.50,
                t0=1.0,
                duration=0.14,
                depth=0.012,
                baseline_days=24.0,
                ingress_fraction=0.10,
                noise_std=0.001,
                stellar_trend_amp=0.02,
                seed=101,
            ),
            "true_duration": 0.14,
            "true_depth": 0.012,
        },
        "eb_fp": {
            "label": "Eclipsing Binary FP (Odd/Even + V-Shape, P=2.80 d)",
            "lc": generate_synthetic_lightcurve(
                period=2.80,
                t0=0.8,
                duration=0.16,
                depth=0.015,
                baseline_days=24.0,
                ingress_fraction=0.45,
                noise_std=0.0012,
                stellar_trend_amp=0.02,
                secondary_eclipse_depth=0.007,
                odd_even_diff=0.009,
                seed=202,
            ),
            "true_duration": 0.16,
            "true_depth": 0.015,
        },
        "red_noise_fp": {
            "label": "Correlated Red-Noise FP (No Planet)",
            "lc": generate_synthetic_lightcurve(
                period=4.10,
                t0=1.2,
                duration=0.12,
                depth=0.0005,
                baseline_days=24.0,
                noise_std=0.0015,
                red_noise_amp=0.003,
                stellar_trend_amp=0.025,
                seed=303,
            ),
            "true_duration": 0.12,
            "true_depth": 0.0005,
        },
    }
    return {"ensemble": ensemble, "candidates": candidates}


def build_dash_app() -> dash.Dash:
    """Create and configure the Exoplanet-Hunter Plotly Dash application."""
    state = _prepare_demo_state()
    app = dash.Dash(__name__, title="Exoplanet-Hunter | Physics & Explainable ML")

    candidate_options = [
        {"label": v["label"], "value": k} for k, v in state["candidates"].items()
    ]

    app.layout = html.Div(
        style={"fontFamily": "Inter, system-ui, sans-serif", "padding": "20px", "backgroundColor": "#0f172a", "color": "#e2e8f0"},
        children=[
            html.H1("Exoplanet-Hunter: Physics-Informed Transit & Explainability Lab", style={"marginBottom": "4px"}),
            html.P(
                "Interactive BLS period verification, Savitzky-Golay/Wotan detrending sensitivity, 1D-CNN Grad-CAM, and XGBoost SHAP attribution.",
                style={"color": "#94a3b8", "marginTop": "0px"},
            ),
            html.Div(
                style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginBottom": "16px", "backgroundColor": "#1e293b", "padding": "14px", "borderRadius": "8px"},
                children=[
                    html.Div(
                        style={"flex": "1 1 280px"},
                        children=[
                            html.Label("Select Candidate Light Curve", style={"fontWeight": "600"}),
                            dcc.Dropdown(
                                id="candidate-select",
                                options=candidate_options,
                                value="planet_u",
                                clearable=False,
                                style={"color": "#0f172a", "marginTop": "6px"},
                            ),
                        ],
                    ),
                    html.Div(
                        style={"flex": "1 1 200px"},
                        children=[
                            html.Label("Detrending Method", style={"fontWeight": "600"}),
                            dcc.Dropdown(
                                id="detrend-method",
                                options=[
                                    {"label": "Savitzky-Golay (lightkurve)", "value": "savgol"},
                                    {"label": "Tukey Biweight (wotan)", "value": "biweight"},
                                    {"label": "Cosine (wotan)", "value": "cosine"},
                                ],
                                value="savgol",
                                clearable=False,
                                style={"color": "#0f172a", "marginTop": "6px"},
                            ),
                        ],
                    ),
                    html.Div(
                        style={"flex": "2 1 360px"},
                        children=[
                            html.Label("Interactive Phase-Fold Period (days)", style={"fontWeight": "600"}),
                            dcc.Slider(
                                id="period-slider",
                                min=1.5,
                                max=6.0,
                                step=0.002,
                                value=3.50,
                                marks={p: f"{p:.1f}d" for p in [1.5, 2.5, 3.5, 4.5, 5.5]},
                                tooltip={"placement": "bottom", "always_visible": True},
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="metrics-banner", style={"marginBottom": "16px"}),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "2fr 1fr", "gap": "16px"},
                children=[
                    dcc.Graph(id="phase-gradcam-plot"),
                    dcc.Graph(id="shap-force-plot"),
                ],
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px", "marginTop": "16px"},
                children=[
                    dcc.Graph(id="raw-detrend-bls-plot"),
                    dcc.Graph(id="sensitivity-noise-plot"),
                ],
            ),
        ],
    )

    @app.callback(
        Output("period-slider", "value"),
        Input("candidate-select", "value"),
        Input("detrend-method", "value"),
    )
    def sync_period_to_bls(candidate_key: str, detrend_method: str) -> float:
        cand = state["candidates"][candidate_key]
        lc = cand["lc"]
        t = np.asarray(lc.time.value, dtype=float)
        f = np.asarray(lc.flux.value, dtype=float)
        det = detrend_lightcurve(t, f, method=detrend_method, window_length=41)
        bls_res = run_bls(t, det.detrended_flux)
        return round(float(bls_res.best_period), 4)

    @app.callback(
        Output("metrics-banner", "children"),
        Output("phase-gradcam-plot", "figure"),
        Output("shap-force-plot", "figure"),
        Output("raw-detrend-bls-plot", "figure"),
        Output("sensitivity-noise-plot", "figure"),
        Input("candidate-select", "value"),
        Input("detrend-method", "value"),
        Input("period-slider", "value"),
    )
    def update_dashboard(candidate_key: str, detrend_method: str, slider_period: float):
        cand = state["candidates"][candidate_key]
        lc = cand["lc"]
        t = np.asarray(lc.time.value, dtype=float)
        raw_f = np.asarray(lc.flux.value, dtype=float)

        det = detrend_lightcurve(t, raw_f, method=detrend_method, window_length=41)
        det_f = det.detrended_flux
        bls_res = run_bls(t, det_f)

        # Dynamic phase-folding at user's slider period
        pf = phase_fold_lightcurve(t, det_f, period=float(slider_period), t0=bls_res.best_t0, n_bins=2048)
        phys = extract_physics_features(
            t, det_f, period=float(slider_period), t0=bls_res.best_t0, duration=bls_res.best_duration, bls_result=bls_res
        )
        X_phys = pd.DataFrame([phys])[list(PHYSICS_FEATURE_NAMES)]
        X_phase = pf.binned_flux[np.newaxis, :]

        ens: HybridExoplanetEnsemble = state["ensemble"]
        p_planet = float(ens.predict_proba(X_phase, X_phys)[0])
        p_cnn = float(ens.cnn.predict_proba(X_phase)[0])
        p_xgb = float(ens.xgb.predict_proba(X_phys)[0])

        gradcam = compute_gradcam_1d(ens.cnn, pf.binned_flux)
        shap_res = compute_shap_explanations(ens.xgb, X_phys)

        in_mask = np.abs(((t - bls_res.best_t0 + 0.5 * bls_res.best_period) % bls_res.best_period) - 0.5 * bls_res.best_period) <= 0.5 * bls_res.best_duration
        eda_rep = analyze_noise_and_stationarity(t, det_f, in_transit_mask=in_mask)
        sens_df = window_sensitivity_analysis(
            t, raw_f, period=bls_res.best_period, t0=bls_res.best_t0, expected_duration_days=cand["true_duration"], true_depth=cand["true_depth"]
        )

        # Banner
        banner = html.Div(
            style={"display": "flex", "gap": "20px", "flexWrap": "wrap", "backgroundColor": "#1e293b", "padding": "12px 16px", "borderRadius": "8px"},
            children=[
                html.Span(f"Ensemble P(Planet): {p_planet:.3f} (CNN={p_cnn:.3f}, XGB={p_xgb:.3f})", style={"fontWeight": "700", "color": "#38bdf8"}),
                html.Span(f"BLS Peak Period: {bls_res.best_period:.4f} d | SNR: {bls_res.snr:.2f} | SDE: {bls_res.sde:.2f}"),
                html.Span(f"ADF p-val: {eda_rep.adf_pvalue:.4f} ({'Stationary' if eda_rep.is_stationary else 'Non-Stationary'}) | Red Noise Ratio: {eda_rep.red_noise_ratio:.2f}"),
            ],
        )

        # 1. Phase-folded curve + Grad-CAM overlay
        fig_phase = make_subplots(specs=[[{"secondary_y": True}]])
        fig_phase.add_trace(
            go.Scatter(x=pf.raw_phase, y=pf.raw_flux, mode="markers", name="Raw Folded Cadences", marker=dict(size=3, color="rgba(148,163,184,0.35)")),
            secondary_y=False,
        )
        fig_phase.add_trace(
            go.Scatter(x=pf.phase_grid, y=pf.binned_flux, mode="lines", name="Binned Phase Curve (2048)", line=dict(color="#38bdf8", width=2)),
            secondary_y=False,
        )
        fig_phase.add_trace(
            go.Scatter(x=pf.phase_grid, y=gradcam, mode="lines", name="1D-CNN Grad-CAM Saliency", fill="tozeroy", line=dict(color="#f97316", width=1.5), fillcolor="rgba(249,115,22,0.25)"),
            secondary_y=True,
        )
        fig_phase.update_layout(
            template="plotly_dark",
            title=f"Dynamic Phase-Fold (P = {slider_period:.4f} d) + 1D-CNN Grad-CAM Saliency",
            xaxis_title="Orbital Phase",
            yaxis_title="Normalized Flux",
            yaxis2_title="Grad-CAM Attention [0, 1]",
            margin=dict(l=40, r=40, t=50, b=40),
        )

        # 2. SHAP Force / Waterfall Contribution Plot
        sv = shap_res.shap_values[0]
        order = np.argsort(np.abs(sv))[-10:]
        feats_sorted = [shap_res.feature_names[i] for i in order]
        vals_sorted = [sv[i] for i in order]
        colors = ["#22c55e" if v >= 0 else "#ef4444" for v in vals_sorted]
        fig_shap = go.Figure(
            go.Bar(
                x=vals_sorted,
                y=feats_sorted,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in vals_sorted],
                textposition="auto",
            )
        )
        fig_shap.update_layout(
            template="plotly_dark",
            title=f"SHAP Force Breakdown (Base={shap_res.base_value:.2f})",
            xaxis_title="SHAP Contribution (+ Planet / - False Positive)",
            margin=dict(l=120, r=20, t=50, b=40),
        )

        # 3. Raw vs Detrended + BLS Periodogram
        fig_bls = make_subplots(rows=2, cols=1, subplot_titles=("Raw vs. Detrended Flux", "BLS Periodogram"))
        fig_bls.add_trace(go.Scatter(x=t, y=raw_f, mode="lines", name="Raw Flux", line=dict(color="#94a3b8", width=1)), row=1, col=1)
        fig_bls.add_trace(go.Scatter(x=t, y=det.trend, mode="lines", name="Trend", line=dict(color="#facc15", width=1.5, dash="dash")), row=1, col=1)
        fig_bls.add_trace(go.Scatter(x=t, y=det_f, mode="lines", name="Detrended", line=dict(color="#38bdf8", width=1)), row=1, col=1)
        fig_bls.add_trace(go.Scatter(x=bls_res.periods, y=bls_res.power, mode="lines", name="BLS Power", line=dict(color="#a855f7", width=1.5)), row=2, col=1)
        fig_bls.update_layout(template="plotly_dark", height=460, margin=dict(l=40, r=20, t=50, b=40))

        # 4. Detrending Window Sensitivity + Noise Scaling
        fig_sens = make_subplots(rows=2, cols=1, subplot_titles=("Detrending Window Sensitivity (Sweet Spot ~3x Duration)", "Out-of-Transit Binned RMS vs. White-Noise 1/sqrt(N)"))
        fig_sens.add_trace(go.Scatter(x=sens_df["multiplier"], y=sens_df["depth_retention"], mode="lines+markers", name="Depth Retention", line=dict(color="#22c55e")), row=1, col=1)
        fig_sens.add_trace(go.Scatter(x=eda_rep.bin_sizes, y=eda_rep.observed_rms, mode="lines+markers", name="Observed RMS", line=dict(color="#f97316")), row=2, col=1)
        fig_sens.add_trace(go.Scatter(x=eda_rep.bin_sizes, y=eda_rep.expected_white_rms, mode="lines+markers", name="White Noise 1/sqrt(N)", line=dict(color="#38bdf8", dash="dash")), row=2, col=1)
        fig_sens.update_layout(template="plotly_dark", height=460, margin=dict(l=40, r=20, t=50, b=40))

        return banner, fig_phase, fig_shap, fig_bls, fig_sens

    return app
