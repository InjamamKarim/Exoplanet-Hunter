FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    numpy==1.26.3 \
    scipy==1.12.0 \
    pandas==2.2.0 \
    astropy==6.1.7 \
    lightkurve==2.6.0 \
    wotan==2.1.1 \
    statsmodels==0.14.1 \
    scikit-learn==1.4.0 \
    xgboost==3.2.0 \
    shap==0.49.1 \
    tensorflow==2.15.0 \
    plotly==5.18.0 \
    dash==4.5.2 \
    pytest==9.2.0

COPY pyproject.toml README.md app.py ./
COPY src ./src
COPY scripts ./scripts
COPY tests ./tests

RUN pip install --no-deps -e .

EXPOSE 8050

CMD ["python", "app.py"]
