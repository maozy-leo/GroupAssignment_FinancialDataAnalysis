"""Daily backtests of one or more securities scored on common dates.

Targets known after session t apply to the t-to-t+1 close return. This model
does not simulate opening fills, intraday prices, lots or order-book liquidity.
"""

import pandas as pd

from .data import date_range, market_panel
from .execution import Executions, execute
from .features import trading_date
from .metrics import evaluate
from .performance import drawdown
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
