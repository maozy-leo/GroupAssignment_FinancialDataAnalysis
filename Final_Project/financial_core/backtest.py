"""Single-symbol daily long/cash studies, scored on explicit common dates.

The closing-price convention matches the original moving-average study. Targets
known after session t apply to the t-to-t+1 close return. This idealized model
does not simulate opening fills, intraday prices, lots or order-book liquidity.
"""

from dataclasses import dataclass

import pandas as pd

from .features import price_history, trading_date, trend_signal
from .performance import TRADING_DAYS, daily_returns, drawdown, performance


@dataclass(frozen=True)
class BacktestConfig:
    """MA windows in sessions, one-way costs in bps and annual rate in decimals.

    An optional oos_start names the first out-of-sample session. Without it,
    round 70% of the actual scoring sessions into the in-sample section.
    """

    fast: int = 20
    slow: int = 120
    commission_bps: float = 3.0
    sell_tax_bps: float = 10.0
    slippage_bps: float = 2.0
    annual_risk_free_rate: float = 0.02
    oos_start: str | None = None


    def __post_init__(self) -> None:
        """Reject inverted windows, invalid costs and malformed split dates."""
        if (
            type(self.fast) is not int
            or type(self.slow) is not int
            or not 2 <= self.fast < self.slow <= 1000
            or self.fast > 500
        ):
            raise ValueError(
                f"均线需满足 2 ≤ fast ≤ 500 且 fast < slow ≤ 1000，"
                f"收到 {self.fast!r}, {self.slow!r}"
            )

        limits = {
            "commission_bps": 500,
            "sell_tax_bps": 500,
            "slippage_bps": 500,
            "annual_risk_free_rate": 0.2,
        }
        for name, limit in limits.items():
            value = getattr(self, name)
            if type(value) not in (float, int) or not 0 <= value <= limit:
                raise ValueError(f"{name} 应为 [0, {limit}] 内的数值，收到 {value!r}")
        if self.oos_start is not None:
            trading_date(self.oos_start, "oos_start")


def _split_day(days: pd.DatetimeIndex, requested: str | None) -> pd.Timestamp:
    """Find a real trading day with at least one observation in each section."""
    if len(days) < 2:
        raise ValueError(f"样本内外评估至少需要 2 个交易日，收到 {len(days)} 日")
    if requested is None:
        return days[round(len(days) * 0.7)]

    split = trading_date(requested, "oos_start")
    if split not in days or split <= days[0]:
        raise ValueError(
            f"oos_start 应为 {days[1].date()} 至 {days[-1].date()} 的交易日，"
            f"收到 {requested}"
        )
    return split


def _custom_targets(
    signal: pd.DataFrame, symbol: str, decisions: pd.DatetimeIndex
) -> pd.Series:
    """Bind one externally computed, binary target to every required decision date.

    Args:
        signal: Rows [observations, fields] with date, symbol and value.
        symbol: Expected symbol for every row.
        decisions: Prior-close dates [scoring sessions], in chronological order.

    Returns:
        Targets [scoring sessions] ordered by date, indexed by the decision day.
    """
    if not {"date", "symbol", "value"}.issubset(signal.columns):
        raise ValueError("signal 必须含 date、symbol、value 三列")
    if not signal["symbol"].eq(symbol).fillna(False).all():
        raise ValueError(f"signal.symbol 必须与行情标的 {symbol} 一致")
    values = signal.set_index("date")["value"]
    values.index = pd.DatetimeIndex(pd.to_datetime(values.index))
    if values.index.hasnans or not values.index.is_unique:
        raise ValueError("signal.date 不能重复或为空")

    aligned = values.reindex(decisions)
    invalid = aligned[~aligned.isin([0, 1])]
    if not invalid.empty:
        raise ValueError(f"signal.value 在 {invalid.index[0].date()} 缺失或不为 0、1")
    return aligned.astype(float)


def _account(ledger: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    """Apply trading constraints and itemized fees from a flat initial portfolio.

    Args:
        ledger: One row per scoring day with target, tradable and asset_return.
        config: Trading cost assumptions.

    Returns:
        An aligned daily table with positions, trades, costs and marked wealth.
    """
    result = ledger.copy()
    tradable = result["tradable"]
    # Only scoring days may create positions. Warmup never pays an entry fee.
    held = result["target"].where(tradable).ffill().fillna(0.0)
    delta = held.diff().fillna(held.iloc[0])
    result["position"] = held
    result["delta"] = delta
    result["commission"] = delta.abs() * config.commission_bps / 10000
    result["sell_tax"] = (-delta).clip(lower=0) * config.sell_tax_bps / 10000
    result["slippage"] = delta.abs() * config.slippage_bps / 10000
    result["cost"] = result["commission"] + result["sell_tax"] + result["slippage"]
    net = held * result["asset_return"] - result["cost"]
    if net.le(-1).any():
        raise ValueError("费用与跌幅使净值非正，无法在该模型下继续回测")
    result["strategy_return"] = net
    result["equity"] = (1 + net).cumprod()
    result["drawdown"] = drawdown(result["equity"])

    # The two gross/net references share entry timing. Neither liquidates at end.
    entry = tradable & tradable.cumsum().eq(1)
    entry_cost = (config.commission_bps + config.slippage_bps) / 10000
    result["buy_hold_equity"] = (1 + result["asset_return"]).cumprod()
    result["net_buy_hold_return"] = result["asset_return"] - entry * entry_cost
    result["net_buy_hold_equity"] = (1 + result["net_buy_hold_return"]).cumprod()
    return result


def _results(ledger: pd.DataFrame, rate: float) -> dict[str, pd.DataFrame]:
    """Summarize realized trades, full-period results and independently rebased slices.

    Args:
        ledger: Indexed positions and realized daily returns [scoring days, fields].
        rate: Annual risk-free rate in decimals.

    Returns:
        Metrics, daily equity, executed trades and in/out-of-sample metrics tables.
    """
    trades = ledger.loc[ledger["delta"].ne(0)]
    turnover = float(ledger["delta"].abs().sum())
    summary = performance(ledger["strategy_return"], rate)
    summary.update({
        "n_trades": len(trades),
        "turnover_total": turnover,
        "turnover_annual": turnover * TRADING_DAYS / len(ledger),
        "cost_total": float(ledger["cost"].sum()),
        "exposure": float(ledger["position"].mean()),
    })
    references = {"buy_hold": "asset_return", "net_buy_hold": "net_buy_hold_return"}
    for prefix, field in references.items():
        benchmark = performance(ledger[field], rate)
        summary.update({f"{prefix}_{key}": value for key, value in benchmark.items()})

    segments = []
    for label, group in ledger.groupby("segment", sort=False):
        metrics = performance(group["strategy_return"], rate)
        segments.append({"period": label, **metrics})
        for key, value in metrics.items():
            suffix = "days" if key == "n_days" else key
            summary[f"{label.lower()}_{suffix}"] = value

    return {
        "metrics": pd.DataFrame([summary]),
        "equity": ledger.reset_index(),
        "trades": trades.reset_index(),
        "segments": pd.DataFrame(segments),
    }


def backtest(
    prices: pd.DataFrame,
    start: str,
    end: str,
    config: BacktestConfig,
    signal: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Backtest MA or external long/cash signals on an explicit scoring interval.

    Args:
        prices: Long daily table [sessions, fields] for one stock. Include at least
            slow pre-start rows for MA or one preceding row for external signals.
        start: First allowed scoring date, YYYY-MM-DD.
        end: Last allowed scoring date, YYYY-MM-DD.
        config: Window, cost, performance and split assumptions.
        signal: Optional long table [decisions, fields] with date, symbol, value.
            A 0 or 1 target on trade date t applies to the following session.

    Returns:
        One row of metrics, daily equity [scoring sessions, fields], trades
        [executions, fields] and segments [2, fields]. Returns and costs are fractions.
    """
    history = price_history(prices, start, end)
    first = history.index.searchsorted(pd.Timestamp(start))
    required = 1 if signal is not None else config.slow
    if first < required:
        raise ValueError(f"评分期前需要 {required} 个交易日预热，实际仅有 {first} 日")

    days = history.index[first:]
    split = _split_day(days, config.oos_start)
    decisions = history.index[first - 1 : -1]
    symbol = history["symbol"].iloc[0]
    if signal is None:
        targets = trend_signal(history["adj_close"], config.fast, config.slow).loc[decisions]
    else:
        targets = _custom_targets(signal, symbol, decisions)

    ledger = history.loc[days, ["symbol", "adj_close", "tradable"]].copy()
    # Decision and valuation dates differ by one row, align by position explicitly.
    ledger["signal_date"] = decisions
    ledger["target"] = targets.to_numpy()
    ledger["asset_return"] = daily_returns(history).loc[days]
    ledger["segment"] = "IS"
    ledger.loc[split:, "segment"] = "OOS"
    return _results(_account(ledger, config), config.annual_risk_free_rate)
