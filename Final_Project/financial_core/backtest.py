"""Daily portfolio and legacy single-symbol studies, scored on explicit common dates.

The closing-price convention matches the original moving-average study. Targets
known after session t apply to the t-to-t+1 close return. This idealized model
does not simulate opening fills, intraday prices, lots or order-book liquidity.
"""

import pandas as pd

from .data import date_range, market_panel
from .execution import Executions, execute
from .features import price_history, trading_date
from .metrics import evaluate
from .performance import TRADING_DAYS, drawdown, performance
from .portfolio import target_weights
from .risk import limit_exposure
from .signals import custom_signal, generate_signal
from .types import BacktestConfig, BacktestResult, PortfolioWeights, Signal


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


def _legacy_ledger(
    study: BacktestResult,
    history: pd.DataFrame,
    config: BacktestConfig,
) -> pd.DataFrame:
    """Expose the portfolio account using the original single-symbol field names.

    Args:
        study: Single-symbol portfolio evidence.
        history: Validated quotes [sessions, fields] including prehistory.
        config: Trading cost assumptions.

    Returns:
        Single-symbol account [scoring days, fields] including fee components.
    """
    result = study.positions.set_index("date")
    ledger = study.equity.set_index("date")
    result["adj_close"] = history["adj_close"]
    delta = result["delta"]
    result["commission"] = delta.abs() * config.commission_bps / 10000
    result["sell_tax"] = (-delta).clip(lower=0) * config.sell_tax_bps / 10000
    result["slippage"] = delta.abs() * config.slippage_bps / 10000
    for field in ("segment", "strategy_return", "equity", "drawdown"):
        result[field] = ledger[field]
    result["buy_hold_equity"] = (1 + result["asset_return"]).cumprod()
    result["net_buy_hold_return"] = ledger["benchmark_return"]
    result["net_buy_hold_equity"] = ledger["benchmark_equity"]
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
    if signal is not None and first:
        decisions = history.index[first - 1 : -1]
        symbol = history["symbol"].iloc[0]
        targets = _custom_targets(signal, symbol, decisions)
        signal = targets.rename("value").reset_index().assign(symbol=symbol)

    study = run_backtest(
        history.reset_index(),
        start,
        end,
        config,
        signal,
    )
    return _results(_legacy_ledger(study, history, config), config.annual_risk_free_rate)


def _portfolio_ledger(
    returns: pd.DataFrame,
    strategy: Executions,
    benchmark: Executions,
) -> pd.DataFrame:
    """Account for realized exposures and mark daily NAV from one unit of capital.

    Args:
        returns: Simple returns [days, assets].
        strategy: Realized strategy positions, trades and fees.
        benchmark: Initial equal-weight buy-and-hold with matching costs.

    Returns:
        Daily net portfolio, reference and cash balances [days, fields].
    """
    fees = strategy.fees.sum(axis=1)
    daily = (strategy.held * returns).sum(axis=1) - fees
    reference = (benchmark.held * returns - benchmark.fees).sum(axis=1)
    if daily.le(-1).any() or reference.le(-1).any():
        raise ValueError("费用和跌幅使账户净值非正，无法继续回测")

    equity = (1 + daily).cumprod()
    return pd.DataFrame(
        {
            "strategy_return": daily,
            "equity": equity,
            "drawdown": drawdown(equity),
            "benchmark_return": reference,
            "benchmark_equity": (1 + reference).cumprod(),
            "turnover": strategy.trades.abs().sum(axis=1),
            "cash_weight": 1 - strategy.held.sum(axis=1),
            "cost": fees,
        }
    )


def _summarize(
    ledger: pd.DataFrame,
    positions: pd.DataFrame,
    config: BacktestConfig,
) -> BacktestResult:
    """Compute portfolio-wide and independently rebased segment performance.

    Args:
        ledger: Daily account [days, fields].
        positions: Per-symbol records [days * assets, fields].
        config: Risk-free rate and split assumptions.

    Returns:
        Portfolio evidence with separate executed orders and segment statistics.
    """
    rate = config.annual_risk_free_rate
    trades = positions.loc[positions["delta"].ne(0)].reset_index(drop=True)
    summary = vars(evaluate(ledger["strategy_return"], rate)).copy()
    reference = float(ledger["benchmark_equity"].iloc[-1] - 1)
    summary.update(
        {
            "n_trades": len(trades),
            "turnover_total": float(ledger["turnover"].sum()),
            "cost_total": float(ledger["cost"].sum()),
            "benchmark_return": reference,
            "excess_return": summary["total_return"] - reference,
        }
    )
    segments = [
        {"period": label, **vars(evaluate(rows["strategy_return"], rate))}
        for label, rows in ledger.groupby("segment", sort=False)
    ]
    return BacktestResult(
        metrics=pd.DataFrame([summary]),
        equity=ledger.reset_index(),
        positions=positions,
        trades=trades,
        segments=pd.DataFrame(segments),
    )


def run_backtest(
    prices: pd.DataFrame,
    start: str,
    end: str,
    config: BacktestConfig,
    signal: pd.DataFrame | None = None,
) -> BacktestResult:
    """Run a long-only daily portfolio with one-session decision delay.

    Args:
        prices: Long quotes [observed stock days, fields], including warmup.
        start: Inclusive first scoring day, YYYY-MM-DD.
        end: Inclusive final scoring day, YYYY-MM-DD.
        config: Strategy, target limits, trading frequency and costs.
        signal: Optional nonnegative scores [decision rows, date/symbol/value].
            Scores are normalized across symbols before applying caps.

    Returns:
        Net daily returns and holdings, trades, split and whole-period metrics.
    """
    first, last = date_range(start, end)
    market = market_panel(prices)
    calendar = market.close.index
    days = calendar[(calendar >= pd.Timestamp(first)) & (calendar <= pd.Timestamp(last))]
    split = _split_day(days, config.oos_start)
    if days[0] == calendar[0]:
        raise ValueError("评分日前至少需要一个交易日预热")
    marks = market.returns.loc[days]
    missing = marks.isna().any(axis=0)
    if missing.any():
        codes = marks.columns[missing].tolist()
        raise ValueError(
            f"标的 {codes} 评分期缺少行情或前收盘价，"
            "请检查预热、上市与退市日期，缩短到共同有效区间"
        )
    decisions = calendar[calendar.get_indexer(days) - 1]
    scores = generate_signal(market, config) if signal is None else custom_signal(signal, market)
    delayed = Signal(scores.values.loc[decisions].set_axis(days))
    targets = limit_exposure(target_weights(delayed), config.max_weight)
    tradable = market.tradable.loc[days]
    strategy = execute(
        targets,
        marks,
        tradable,
        config,
        hold=config.strategy == "buy_and_hold" and signal is None,
    )
    benchmark = execute(
        PortfolioWeights(pd.DataFrame(1 / len(marks.columns), index=days, columns=marks.columns)),
        marks,
        tradable,
        config,
        hold=True,
    )

    ledger = _portfolio_ledger(marks, strategy, benchmark)
    ledger["signal_date"] = decisions
    ledger["segment"] = "IS"
    ledger.loc[split:, "segment"] = "OOS"
    positions = pd.DataFrame(
        {
            "target": targets.values.stack(),
            "position": strategy.held.stack(),
            "delta": strategy.trades.stack(),
            "asset_return": marks.stack(),
            "tradable": tradable.stack(),
            "cost": strategy.fees.stack(),
        }
    ).reset_index()
    positions["signal_date"] = positions["date"].map(ledger["signal_date"])
    return _summarize(ledger, positions, config)
