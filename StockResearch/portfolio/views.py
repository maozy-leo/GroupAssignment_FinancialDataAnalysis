"""Combine absolute expected-return views with an equal-weight equilibrium prior."""

import numpy as np


def posterior_returns(
    covariance: np.ndarray,
    views: np.ndarray,
    confidence: float,
    risk_aversion: float,
    risk_free_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a Black–Litterman mean for one absolute view per eligible stock.

    Args:
        covariance: Regularized annual return covariance [stocks, stocks], float64.
        views: Aligned annual total-return estimates [stocks], float64.
        confidence: Common view confidence between 0 (prior) and 1 (views).
        risk_aversion: Positive equilibrium risk-price coefficient.
        risk_free_rate: Annual cash return in the same arithmetic units as views.

    Returns:
        Prior and posterior annual total-return vectors [stocks]. The reference
        portfolio holds equal weights. Diagonal view uncertainty scales with each
        stock's variance. Common prior scale tau cancels from the posterior mean.
    """
    count = len(views)
    if not count or covariance.shape != (count, count) or not 0 <= confidence <= 1:
        raise ValueError("观点和协方差维度须匹配，confidence 须在 [0, 1]。")
    prior = risk_free_rate + risk_aversion * covariance.mean(axis=1)
    if confidence == 0:
        return prior, prior.copy()
    if confidence == 1:
        return prior, views.copy()
    noise = np.diag(np.diag(covariance)) * ((1 - confidence) / confidence)
    correction = covariance @ np.linalg.solve(covariance + noise, views - prior)
    return prior, prior + correction
