"""Exposure limits, realized downside risk and Euler volatility attribution."""

import numpy as np
import pandas as pd

from .performance import TRADING_DAYS, performance
from .types import PortfolioWeights


def limit_exposure(
    weights: PortfolioWeights,
    max_weight: float,
    industries: pd.DataFrame | None = None,
    max_industry: float = 1.0,
) -> PortfolioWeights:
    """Trim asset and point-in-time industry targets, keeping excess capital in cash.

    Args:
        weights: Proposed positions [days, assets].
        max_weight: Individual target limit in (0, 1].
        industries: Known classifications aligned to weights [days, assets].
        max_industry: Combined cap per industry in (0, 1].

    Returns:
        Capped long-only positions [days, assets].
    """
    if not 0 < max_weight <= 1 or not 0 < max_industry <= 1:
        raise ValueError("max_weight 和 max_industry 必须在 (0, 1] 内")
    capped = weights.values.clip(upper=max_weight)
    if max_industry == 1:
        return PortfolioWeights(capped)
    if industries is None or industries.reindex_like(capped).isna().any().any():
        raise ValueError("设置行业上限时 industries 必须覆盖所有日期和证券")

    groups = industries.reindex_like(capped).stack()
    values = capped.stack()
    totals = values.groupby([values.index.get_level_values(0), groups]).transform("sum")
    trimmed = values * (max_industry / totals.clip(lower=max_industry))
    return PortfolioWeights(trimmed.unstack().reindex_like(capped))


def analyze_risk(returns: pd.Series) -> dict[str, float]:
    """Calculate volatility and historical value at risk with a positive loss sign.

    Args:
        returns: Chronological finite decimal daily returns [days].

    Returns:
        Annual volatility, signed peak loss, one-day 95% VaR and expected shortfall.
        The latter averages exactly 5% of the empirical sample mass.
    """
    if len(returns) < 2:
        raise ValueError("returns 至少需要两日收益")
    summary = performance(returns)
    # Thresholding all tied observations at VaR can include much more than
    # the worst 5%, especially for strategies with many flat days.
    tail_mass = len(returns) / 20
    whole = int(tail_mass)
    fraction = tail_mass - whole
    worst = returns.nsmallest(whole + 1)
    shortfall = (worst.iloc[:whole].sum() + fraction * worst.iloc[whole]) / tail_mass
    return {
        "annual_volatility": summary["ann_vol"],
        "max_drawdown": summary["max_drawdown"],
        "var_95": float(-returns.quantile(0.05)),
        "cvar_95": float(-shortfall),
    }


def risk_attribution(returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Decompose portfolio volatility into correlated risk contributions.

    Args:
        returns: Complete daily returns [days, assets].
        weights: Long-only portfolio exposure [assets] indexed by symbol.

    Returns:
        Annual volatility contributions and shares [assets, fields].
    """
    aligned = weights.reindex(returns.columns)
    if len(returns) < 2 or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns 至少需两日完整的有限收益")
    if len(aligned) != len(weights) or not np.isfinite(aligned.to_numpy(dtype=float)).all():
        raise ValueError("weights 需与 returns 的资产一一对应")
    if aligned.lt(0).any() or aligned.sum() > 1 + 1e-10:
        raise ValueError("weights 应非负且合计不超过 1")

    variance_parts = aligned * ((returns.cov() * TRADING_DAYS) @ aligned)
    variance = variance_parts.sum()
    if variance <= 0:
        raise ValueError("组合方差为零，无法定义风险贡献占比")
    return pd.DataFrame(
        {
            "symbol": aligned.index,
            "weight": aligned.values,
            "risk_contribution": variance_parts.values / np.sqrt(variance),
            "risk_share": variance_parts.values / variance,
        }
    )
