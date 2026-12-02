"""Shared next-close accounting for fractional, long-only research portfolios."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from FinalProject.contracts import ResearchError


TABLE_COLUMNS = {
    "nav": ["strategy_id", "date", "nav", "net_return", "drawdown", "turnover", "transaction_cost"],
    "trades": [
        "strategy_id",
        "instrument_id",
        "signal_at",
        "executed_at",
        "quantity_delta",
        "price",
        "fee",
    ],
    "positions": ["strategy_id", "date", "instrument_id", "market_value", "actual_weight"],
    "target_weights": [
        "strategy_id",
        "instrument_id",
        "signal_at",
        "effective_at",
        "target_weight",
        "reason",
    ],
}

Metrics = dict[str, float]
Tables = dict[str, pd.DataFrame]
BacktestResult = tuple[Metrics, Tables]
RecipeResult = tuple[list[dict], Tables]


def analysis_result(
    agent: str,
    request: dict,
    metrics: Metrics,
    conclusion: str,
    risk: list[str],
) -> dict:
    """Build the seven course fields for a completed numerical tool.

    Args:
        agent: Registered analysis name.
        request: Effective research request.
        metrics: Finite scalar results.
        conclusion: Interpretation of the measured quantities.
        risk: Data and model limitations.

    Returns:
        JSON-compatible analysis object.
    """
    return {
        "agent": agent,
        "as_of": request["end"],
        "universe": list(request["instruments"]),
        "params": dict(request["parameters"]),
        "metrics": metrics,
        "conclusion": conclusion,
        "risk": risk,
    }


def checked_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Validate a wide research price panel before accounting.

    Args:
        prices: Float closes [observation date, instrument]; dates sorted and distinct.

    Returns:
        Validated positive panel with the original index and column order.
    """
    if prices.empty or not isinstance(prices.index, pd.DatetimeIndex):
        raise ResearchError("INSUFFICIENT_DATA", "需要日期索引和非空的共同收盘价。")
    if (
        not prices.index.is_monotonic_increasing
        or not prices.index.is_unique
        or not prices.columns.is_unique
    ):
        raise ResearchError("INVALID_REQUEST", "价格日期需递增，日期和标的均须唯一。")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ResearchError("INVALID_REQUEST", "共同收盘价须为有限正值。")
    return prices


def market_summary(prices: pd.Series | pd.DataFrame, request: dict) -> dict:
    """Measure buy-and-hold risk and return over the requested evaluation window.

    Args:
        prices: Close series or wide prices [dates, assets].
        request: Validated research request defining interval and frequency.

    Returns:
        Course baseline result; multiple assets start equally weighted and drift.
    """
    panel = checked_prices(prices.to_frame() if isinstance(prices, pd.Series) else prices)
    panel = panel.loc[request["start"] : request["end"]]
    if len(panel) < 3:
        raise ResearchError("INSUFFICIENT_DATA", "市场基线区间至少需要三条共同价格。")
    nav = panel.div(panel.iloc[0]).mean(axis=1)
    periods = 52 if request["frequency"] == "weekly" else 252
    metrics = {
        "cum_return": float(nav.iloc[-1] - 1),
        "annual_vol": float(nav.pct_change().std() * np.sqrt(periods)),
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
    }
    effective = {
        **request,
        "end": panel.index[-1].date().isoformat(),
        "instruments": list(panel.columns),
    }
    return analysis_result(
        "market_summary",
        effective,
        metrics,
        "使用共同区间首日等额投入、持有至期末的无费用基线。",
        ["数据采用缓存的历史价格口径。"],
    )


def performance_metrics(nav: pd.DataFrame, request: dict) -> Metrics:
    """Compute account performance from daily or weekly close-to-close marks.

    Args:
        nav: One strategy's accounting table with date, net return, wealth and fees.
        request: Fee assumptions, frequency and annual risk-free rate.

    Returns:
        Finite scalar metrics. Ratios with zero denominators are omitted.
    """
    periods = 52 if request["frequency"] == "weekly" else 252
    rate = request["parameters"].get("risk_free_rate_annual", 0.0)
    period_rate = np.expm1(np.log1p(rate) / periods)
    net_returns = nav["net_return"]
    volatility = float(net_returns.std(ddof=1) * np.sqrt(periods))
    days = (nav["date"].iloc[-1] - nav["date"].iloc[0]).days
    cagr = float(np.expm1(np.log(nav["nav"].iloc[-1]) * 365.25 / days))
    drawdown = float(nav["drawdown"].min())
    metrics = {
        "cum_return": float(nav["nav"].iloc[-1] - 1),
        "annual_vol": volatility,
        "max_drawdown": drawdown,
        "cagr": cagr,
        "total_turnover": float(nav["turnover"].sum()),
        "total_fees": float(nav["transaction_cost"].sum()),
    }
    if volatility > 1e-12:
        metrics["sharpe"] = float((net_returns.mean() - period_rate) * periods / volatility)
    if drawdown < -1e-12:
        metrics["calmar"] = cagr / abs(drawdown)
    return metrics


@dataclass
class _Ledger:
    """Hold quantities [assets], zero-interest cash and append-only audit rows."""

    strategy: str
    assets: list[str]
    fee_rate: float
    cash: float = 1.0
    quantities: np.ndarray = field(init=False)
    rows: dict[str, list[tuple]] = field(
        default_factory=lambda: {name: [] for name in TABLE_COLUMNS}
    )
    prior_nav: float = 1.0
    peak: float = 1.0

    def __post_init__(self) -> None:
        self.quantities = np.zeros(len(self.assets))

    def rebalance(
        self,
        date: pd.Timestamp,
        signal: pd.Timestamp,
        weights: np.ndarray,
        prices: np.ndarray,
    ) -> tuple[float, float]:
        """Rebalance to post-fee targets and maintain a self-financing cash account.

        Args:
            date: Execution close.
            signal: Previous signal close.
            weights: Target long risky weights [assets].
            prices: Execution prices [assets].

        Returns:
            Gross traded value divided by pre-trade wealth, and total fee in NAV units.
        """
        previous = self.quantities * prices
        wealth = float(previous.sum() + self.cash)

        # Solve N_after + fee * sum(abs(w*N_after - existing_value)) = N_before.
        def funding_gap(after: float) -> float:
            return float(after + self.fee_rate * np.abs(after * weights - previous).sum() - wealth)

        after = wealth
        if funding_gap(wealth) > 1e-15:
            after = brentq(funding_gap, 0.0, wealth)
        changes = after * weights - previous
        fees = np.abs(changes) * self.fee_rate
        self.quantities = after * weights / prices
        self.cash = float(wealth - after * weights.sum() - fees.sum())

        for asset, difference, fee, price, weight in zip(
            self.assets,
            changes,
            fees,
            prices,
            weights,
        ):
            if abs(difference) > 1e-14:
                transaction = (self.strategy, asset, signal, date, difference / price, price, fee)
                self.rows["trades"].append(transaction)
            self.rows["target_weights"].append(
                (self.strategy, asset, signal, date, weight, self.strategy)
            )
        cash_target = (self.strategy, "CASH", signal, date, 1 - weights.sum(), self.strategy)
        self.rows["target_weights"].append(cash_target)
        return float(np.abs(changes).sum() / wealth), float(fees.sum())

    def mark(
        self,
        date: pd.Timestamp,
        prices: np.ndarray,
        turnover: float,
        fee: float,
    ) -> None:
        """Record closing positions, drawdown and the fee-inclusive return.

        Args:
            date: Valuation close.
            prices: Close prices [assets].
            turnover: Gross traded value relative to pre-trade NAV.
            fee: Total fee in account units.
        """
        values = self.quantities * prices
        wealth = float(self.cash + values.sum())
        self.peak = max(self.peak, wealth)
        self.rows["nav"].append(
            (
                self.strategy,
                date,
                wealth,
                wealth / self.prior_nav - 1,
                wealth / self.peak - 1,
                turnover,
                fee,
            )
        )
        self.prior_nav = wealth
        for asset, value in zip([*self.assets, "CASH"], [*values, self.cash]):
            self.rows["positions"].append((self.strategy, date, asset, value, value / wealth))


def run_backtest(
    prices: pd.DataFrame,
    targets: pd.DataFrame,
    request: dict,
    strategy_id: str,
) -> BacktestResult:
    """Simulate a long-only fractional portfolio at subsequent observed closes.

    Args:
        prices: Warmup-inclusive wide closes [date, asset].
        targets: Risky weights [signal date, asset]. Remaining weight stays in cash.
        request: Normalized research request containing dates and price frequency.
        strategy_id: Identifier written to the ledger.

    Returns:
        Performance metrics and NAV, position, target and trade tables.
    """
    panel = checked_prices(prices)
    if not targets.index.is_unique or not targets.index.isin(panel.index).all():
        raise ResearchError("INVALID_REQUEST", "目标权重信号日期须唯一且属于价格日期。")
    if set(targets.columns) != set(panel.columns) or not targets.columns.is_unique:
        raise ResearchError("INVALID_REQUEST", "目标权重标的须与价格列一致。")
    weights = targets.loc[:, panel.columns].astype(float)
    numeric = weights.to_numpy()
    if (
        not np.isfinite(numeric).all()
        or (numeric < -1e-10).any()
        or (numeric.sum(axis=1) > 1 + 1e-9).any()
    ):
        raise ResearchError("INVALID_REQUEST", "目标权重须非负、有限且合计不超过 1。")
    weights = weights.clip(lower=0)
    weights = weights.div(weights.sum(axis=1).clip(lower=1), axis=0)
    evaluation = panel.loc[request["start"] : request["end"]]
    if len(evaluation) < 2:
        raise ResearchError("INSUFFICIENT_DATA", "回测区间至少需要两条共同估值。")
    rate = request["parameters"].get("cost_bps_per_side", 0.0) / 10_000
    if not 0 <= rate < 1:
        raise ResearchError("INVALID_REQUEST", "cost_bps_per_side 应在 [0, 10000) 范围内。")
    account = _Ledger(strategy_id, list(panel.columns), rate)
    index_positions = panel.index.get_indexer(evaluation.index)
    for date, closes, position in zip(
        evaluation.index,
        evaluation.to_numpy(dtype=float),
        index_positions,
    ):
        turnover, fee = 0.0, 0.0
        if position > 0 and panel.index[position - 1] in weights.index:
            signal = panel.index[position - 1]
            turnover, fee = account.rebalance(
                date,
                signal,
                weights.loc[signal].to_numpy(),
                closes,
            )
        account.mark(
            date,
            closes,
            turnover,
            fee,
        )
    tables = {
        name: pd.DataFrame(rows, columns=TABLE_COLUMNS[name]) for name, rows in account.rows.items()
    }
    return performance_metrics(tables["nav"], request), tables


def collect_backtests(runs: dict[str, BacktestResult]) -> Tables:
    """Collect strategy ledgers with an identically dated comparison table.

    Args:
        runs: Mapping of strategy identifier to shared engine output.

    Returns:
        One long table per ledger and a one-row-per-strategy comparison.
    """
    reference_dates = next(iter(runs.values()))[1]["nav"]["date"]
    if not all(tables["nav"]["date"].equals(reference_dates) for _, tables in runs.values()):
        raise ResearchError("INVALID_REQUEST", "策略比较需要完全相同的估值日期。")
    merged = {
        name: pd.concat([tables[name] for _, tables in runs.values()], ignore_index=True)
        for name in TABLE_COLUMNS
    }
    merged["comparison"] = pd.DataFrame(
        [{"strategy_id": name, **metrics} for name, (metrics, _) in runs.items()]
    )
    return merged
