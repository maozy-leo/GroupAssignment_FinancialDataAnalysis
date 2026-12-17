"""Daily simple-return metrics with a unit initial net asset value."""

import math

import numpy as np
import pandas as pd

from .features import price_history

TRADING_DAYS = 252


def daily_returns(history: pd.DataFrame) -> pd.Series:
    """Carry the last tradable close through halts, then realize the full price gap.

    Args:
        history: Validated daily prices [sessions, fields] indexed by date.

    Returns:
        Daily simple returns [sessions]. The first quote has no preceding return.
    """
    close = history["adj_close"]
    marks = close.where(history["tradable"]).ffill().fillna(close.iloc[0])
    return marks.pct_change().fillna(0.0)


def drawdown(equity: pd.Series) -> pd.Series:
    """Compute losses below the running peak, including the original capital.

    Args:
        equity: Positive normalized net asset values [sessions].

    Returns:
        Nonpositive drawdown fractions [sessions] with a starting peak of 1.
    """
    return equity / equity.cummax().clip(lower=1.0) - 1.0


def performance(
    returns: pd.Series, annual_risk_free_rate: float = 0.02
) -> dict[str, float | int | None]:
    """Evaluate a contiguous sample using the same assumptions for every segment.

    Args:
        returns: Finite net daily simple returns [sessions], in chronological order.
        annual_risk_free_rate: Annual decimal rate, accrued linearly over 252 days.

    Returns:
        Scalar metrics with undefined ratios and sample deviations represented by None.
    """
    daily = returns.to_numpy(dtype=float)
    if returns.empty or not np.isfinite(daily).all() or (daily <= -1).any():
        raise ValueError("returns 不能为空，且每个净收益率必须有限并大于 -1")
    if not math.isfinite(annual_risk_free_rate):
        raise ValueError("annual_risk_free_rate 必须为有限数")

    equity = (1.0 + returns).cumprod()
    terminal = float(equity.iloc[-1])
    annual_return = terminal ** (TRADING_DAYS / len(returns)) - 1
    max_loss = float(drawdown(equity).min())
    deviation = float(returns.std()) if len(returns) > 1 else None
    annual_vol = deviation * math.sqrt(TRADING_DAYS) if deviation is not None else None
    excess = float(returns.mean()) * TRADING_DAYS - annual_risk_free_rate
    return {
        "n_days": len(returns),
        "total_return": terminal - 1,
        "cagr": annual_return,
        "ann_vol": annual_vol,
        "max_drawdown": max_loss,
        "sharpe": excess / annual_vol if annual_vol and annual_vol > 1e-10 else None,
        "calmar": annual_return / -max_loss if max_loss < -1e-15 else None,
    }


def baseline(prices: pd.DataFrame, start: str, end: str) -> dict[str, pd.DataFrame]:
    """Measure a single instrument before costs over the requested scoring dates.

    Args:
        prices: Single-symbol long price table [sessions, fields]. A preceding
            observation allows the first day of the study to earn its daily return.
        start: Inclusive lower scoring boundary, YYYY-MM-DD.
        end: Inclusive upper scoring boundary, YYYY-MM-DD.

    Returns:
        One-row metrics and a daily equity table [scoring sessions, fields].
        Without a preceding observation the first recorded close anchors the series.
    """
    history = price_history(prices, start, end)
    returns = daily_returns(history).loc[start:]
    equity = (1 + returns).cumprod()
    table = pd.DataFrame(
        {
            "symbol": history["symbol"].iloc[0],
            "adj_close": history.loc[start:, "adj_close"],
            "daily_return": returns,
            "equity": equity,
            "drawdown": drawdown(equity),
        }
    )
    summary = performance(returns)
    summary["cum_return"] = summary["total_return"]
    return {"metrics": pd.DataFrame([summary]), "equity": table.reset_index()}
