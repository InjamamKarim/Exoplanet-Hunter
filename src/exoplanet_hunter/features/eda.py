"""Statistical EDA: variance decomposition (white vs. red noise), ADF stationarity, and leakage auditing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.stats import levene
from statsmodels.tsa.stattools import adfuller


@dataclass
class NoiseStationarityReport:
    """Results of out-of-transit noise, stationarity, and heteroscedasticity tests."""

    adf_stat: float
    adf_pvalue: float
    is_stationary: bool
    heteroscedastic_pvalue: float
    is_homoscedastic: bool
    lag1_autocorr: float
    red_noise_ratio: float
    bin_sizes: list[int]
    observed_rms: list[float]
    expected_white_rms: list[float]


@dataclass
class LeakageAuditResult:
    """Correlation audit for spurious data leakage (e.g., observation baseline)."""

    correlation_matrix: pd.DataFrame
    target_correlations: pd.Series
    flagged_leakage_features: list[str]
    leakage_risk_detected: bool


def analyze_noise_and_stationarity(
    time: np.ndarray,
    flux: np.ndarray,
    in_transit_mask: Optional[np.ndarray] = None,
    bin_sizes: Iterable[int] = (1, 2, 4, 8, 16),
    alpha: float = 0.05,
) -> NoiseStationarityReport:
    """Decompose out-of-transit flux variance into white vs. red noise and test stationarity.

    - Performs Augmented Dickey-Fuller (ADF) test for stationarity.
    - Compares binned RMS against theoretical white-noise 1/sqrt(N) scaling.
    - Performs Levene's test across time quarters for heteroscedasticity.
    """
    f = np.asarray(flux, dtype=float)
    if in_transit_mask is not None:
        mask = ~np.asarray(in_transit_mask, dtype=bool)
        oot = f[mask]
    else:
        oot = f

    oot = oot[np.isfinite(oot)]
    if len(oot) < 20:
        raise ValueError("Need at least 20 out-of-transit points for stationarity analysis.")

    # Constant / zero-variance edge case
    if float(np.std(oot)) < 1e-12:
        bs = [int(b) for b in bin_sizes if b < len(oot)]
        return NoiseStationarityReport(
            adf_stat=-10.0,
            adf_pvalue=0.0,
            is_stationary=True,
            heteroscedastic_pvalue=1.0,
            is_homoscedastic=True,
            lag1_autocorr=0.0,
            red_noise_ratio=1.0,
            bin_sizes=bs,
            observed_rms=[0.0] * len(bs),
            expected_white_rms=[0.0] * len(bs),
        )

    # 1. Augmented Dickey-Fuller stationarity test
    adf_res = adfuller(oot, autolag="AIC")
    adf_stat = float(adf_res[0])
    adf_pval = float(adf_res[1])
    is_stationary = bool(adf_pval < alpha)

    # 2. Heteroscedasticity check across 4 equal time segments
    chunks = np.array_split(oot, 4)
    _, lev_pval = levene(*chunks)
    lev_pval = float(lev_pval) if np.isfinite(lev_pval) else 1.0
    is_homoscedastic = bool(lev_pval >= alpha)

    # 3. Lag-1 autocorrelation
    oot_centered = oot - np.mean(oot)
    denom = float(np.sum(oot_centered**2))
    lag1 = (
        float(np.sum(oot_centered[:-1] * oot_centered[1:]) / denom)
        if denom > 1e-15
        else 0.0
    )

    # 4. Binned RMS vs 1/sqrt(N) white-noise scaling
    sigma_1 = float(np.std(oot))
    valid_bins = [int(b) for b in bin_sizes if 1 <= int(b) <= len(oot) // 4]
    if not valid_bins:
        valid_bins = [1]

    obs_rms: list[float] = []
    exp_rms: list[float] = []
    for b in valid_bins:
        n_full = (len(oot) // b) * b
        binned = np.mean(oot[:n_full].reshape(-1, b), axis=1)
        obs_rms.append(float(np.std(binned)))
        exp_rms.append(float(sigma_1 / np.sqrt(b)))

    red_ratio = float(obs_rms[-1] / exp_rms[-1]) if exp_rms[-1] > 1e-15 else 1.0

    return NoiseStationarityReport(
        adf_stat=adf_stat,
        adf_pvalue=adf_pval,
        is_stationary=is_stationary,
        heteroscedastic_pvalue=lev_pval,
        is_homoscedastic=is_homoscedastic,
        lag1_autocorr=lag1,
        red_noise_ratio=red_ratio,
        bin_sizes=valid_bins,
        observed_rms=obs_rms,
        expected_white_rms=exp_rms,
    )


def audit_data_leakage(
    features_df: pd.DataFrame,
    labels: np.ndarray | pd.Series,
    leakage_cols: Iterable[str] = ("baseline_days", "cadence_count"),
    threshold: float = 0.25,
) -> LeakageAuditResult:
    """Audit features for spurious correlation with observation metadata (data leakage)."""
    df = features_df.copy()
    df["label"] = np.asarray(labels, dtype=float)
    corr_matrix = df.corr(numeric_only=True)
    target_corr = corr_matrix["label"].drop(labels=["label"]).sort_values(
        key=lambda s: s.abs(), ascending=False
    )

    flagged: list[str] = []
    for col in leakage_cols:
        if col in target_corr.index and abs(float(target_corr[col])) >= threshold:
            flagged.append(col)

    return LeakageAuditResult(
        correlation_matrix=corr_matrix,
        target_correlations=target_corr,
        flagged_leakage_features=flagged,
        leakage_risk_detected=len(flagged) > 0,
    )
