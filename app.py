"""Entrypoint for the Exoplanet-Hunter interactive Plotly Dash application."""

from exoplanet_hunter.viz.dashboard import build_dash_app

app = build_dash_app()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
