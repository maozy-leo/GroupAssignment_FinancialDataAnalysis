"""Long-only portfolio construction without access to future observations."""

import numpy as np
import pandas as pd

from .types import PortfolioWeights, Signal


def target_weights(signal: Signal) -> PortfolioWeights:
    """Scale positive signal strengths to a unit budget, leaving inactive days flat.

    Args:
        signal: Finite nonnegative scores [decision days, assets].

    Returns:
        Target weights [decision days, assets], with no short positions.
    """
    scores = signal.values
    if scores.isna().any().any() or scores.lt(0).any().any():
        raise ValueError("signal.value 不能为负或缺失，请检查预热区间")
    budget = scores.sum(axis=1)
    return PortfolioWeights(scores.div(budget.where(budget > 0, 1.0), axis=0))


def optimize_portfolio(returns: pd.DataFrame, max_weight: float = 1.0) -> pd.Series:
    """Estimate fully invested minimum-variance weights over a supplied training set.

    Args:
        returns: Complete daily training returns [days, assets], separate from
            any out-of-sample evaluation period.
        max_weight: Per-asset upper bound as a fraction of capital.

    Returns:
        Symbol-indexed nonnegative weights [assets] summing to one.
    """
    from scipy.optimize import minimize

    count = len(returns.columns)
    if not count or not 1 / count <= max_weight <= 1:
        raise ValueError(f"{count} 个标的无法在 max_weight={max_weight} 下满仓")
    if len(returns) < 2 or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns 至少需两日完整的有限收益")
    covariance = returns.cov().to_numpy()
    # Scaling prevents premature convergence on small daily covariance values.
    covariance = covariance / max(np.trace(covariance), 1e-15)
    result = minimize(
        lambda weights: weights @ covariance @ weights,
        np.full(count, 1 / count),
        method="SLSQP",
        jac=lambda weights: 2 * covariance @ weights,
        bounds=[(0.0, max_weight)] * count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(f"最小方差组合求解失败，{result.message}")
    return pd.Series(result.x, index=returns.columns, name="weight")
