"""Constrained mean–variance allocation and market risk attribution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from FinalProject.analytics.backtest import (
    RecipeResult,
    analysis_result,
    checked_prices,
    collect_backtests,
    market_summary,
    run_backtest,
)
from FinalProject.contracts import ResearchError


@dataclass
class PortfolioModel:
    """Annual arithmetic means [assets] and covariance [assets, assets]."""

    mean: np.ndarray
    covariance: np.ndarray
    cap: float
    annual_rf: float

    @classmethod
    def fit(cls, returns: pd.DataFrame, request: dict) -> PortfolioModel:
        """Estimate moments used at a single decision time.

        Args:
            returns: Simple return observations [training periods, assets].
            request: Frequency, cap, mean shrinkage and annual risk-free rate.

        Returns:
            Fitted model with annualized moments and feasible long-only domain.
        """
        periods = 52 if request["frequency"] == "weekly" else 252
        params = request["parameters"]
        cap = float(params["max_weight"])
        if returns.shape[1] * cap < 1 - 1e-10:
            raise ResearchError("INFEASIBLE_CONSTRAINTS", "权重上限之和不足 100%。")
        if len(returns) < 3 or not np.isfinite(returns.to_numpy()).all():
            raise ResearchError("INSUFFICIENT_DATA", "估计均值和协方差至少需要三期有效收益。")
        shrink = params.get("mean_shrinkage", 0.0)
        sample_mean = returns.mean().to_numpy() * periods
        covariance = returns.cov().to_numpy() * periods
        if np.min(np.diag(covariance)) <= 1e-16:
            raise ResearchError(
                "UNDEFINED_REQUIRED_METRIC", "窗口内存在零波动资产，无法求最大夏普。"
            )
        # Annual arithmetic excess returns match the per-period CAPM and backtest convention.
        annual_rf = periods * np.expm1(np.log1p(params["risk_free_rate_annual"]) / periods)
        return cls(
            mean=(1 - shrink) * sample_mean + shrink * sample_mean.mean(),
            covariance=covariance,
            cap=cap,
            annual_rf=float(annual_rf),
        )

    def _vertices(self) -> np.ndarray:
        """Enumerate vertices of the capped simplex for the small course universes."""
        size = len(self.mean)
        full_count = min(size, int(np.floor(1 / self.cap + 1e-12)))
        remaining = max(0.0, 1 - full_count * self.cap)
        vertex_count = comb(size, full_count) * (size - full_count if remaining > 1e-12 else 1)
        if vertex_count > 4096 or vertex_count * size > 200_000:
            raise ResearchError(
                "INVALID_REQUEST",
                f"当前上限与 {size} 只资产产生 {vertex_count} 个候选顶点，"
                "超过小组合求解器容量，请减少标的或调整上限。",
            )
        vertices = []
        for full in combinations(range(size), full_count):
            base = np.zeros(size)
            base[list(full)] = self.cap
            if remaining <= 1e-12:
                vertices.append(base)
                continue
            for index in set(range(size)) - set(full):
                vertex = base.copy()
                vertex[index] = remaining
                vertices.append(vertex)
        return np.asarray(vertices)

    def volatility(self, weights: np.ndarray) -> float:
        """Compute annual volatility for risky weights [assets]."""
        return float(np.sqrt(max(0.0, weights @ self.covariance @ weights)))

    def _solve(
        self,
        objective: Callable[[np.ndarray], float],
        initial: np.ndarray,
        target_return: float | None = None,
    ) -> np.ndarray:
        """Solve a bounded simplex problem with an optional exact annual return."""
        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        if target_return is not None:
            constraints.append({"type": "eq", "fun": lambda w: w @ self.mean - target_return})
        solution = minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=[(0.0, self.cap)] * len(initial),
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 200},
        )
        if not solution.success:
            raise ResearchError("TOOL_FAILED", f"均值方差优化未收敛：{solution.message}")
        weights = np.clip(solution.x, 0.0, self.cap)
        if abs(weights.sum() - 1) > 1e-7 or (
            target_return is not None and abs(weights @ self.mean - target_return) > 1e-7
        ):
            raise ResearchError("TOOL_FAILED", "优化结果未通过权重或收益约束复核。")
        return weights / weights.sum()

    def max_sharpe(self) -> np.ndarray:
        """Return maximizing long-only weights [assets], including negative-premium cases."""
        vertices = self._vertices()
        expected_excess = self.mean - self.annual_rf

        def sharpe(weights: np.ndarray) -> float:
            volatility = self.volatility(weights)
            if volatility < 1e-12:
                raise ResearchError("UNDEFINED_REQUIRED_METRIC", "组合方差为零，预期夏普无定义。")
            return float(weights @ expected_excess / volatility)

        best = max(vertices, key=sharpe)
        # With all premiums nonpositive, the triangle inequality bounds any mixture's
        # Sharpe by its best vertex. An interior SLSQP start can miss that maximum.
        if best @ expected_excess <= 0 or len(vertices) == 1:
            return best
        solution = self._solve(lambda w: -sharpe(w), best)
        return solution if sharpe(solution) >= sharpe(best) else best

    def efficient_frontier(self) -> tuple[np.ndarray, pd.DataFrame]:
        """Trace the upper minimum-variance frontier under the same weight constraints.

        Returns:
            Global minimum-variance weights [assets] and sampled volatility/return pairs.
        """
        vertices = self._vertices()
        equal = np.full(len(self.mean), 1 / len(self.mean))
        minimum = self._solve(self.volatility, equal) if len(vertices) > 1 else equal
        high = vertices[np.argmax(vertices @ self.mean)]
        low_return, high_return = float(minimum @ self.mean), float(high @ self.mean)
        points = [minimum]
        if high_return > low_return + 1e-9:
            for fraction in np.linspace(0, 1, 22)[1:-1]:
                initial = (1 - fraction) * minimum + fraction * high
                points.append(self._solve(self.volatility, initial, float(initial @ self.mean)))
            # Several assets can tie at the maximum return. Optimize along that face.
            tied = vertices[
                np.isclose(
                    vertices @ self.mean,
                    high_return,
                    rtol=0,
                    atol=1e-11,
                )
            ]
            if len(tied) > 1:
                high = self._solve(self.volatility, tied.mean(axis=0), high_return)
            points.append(high)

        frontier = pd.DataFrame(
            {
                "volatility": [self.volatility(weights) for weights in points],
                "expected_return": [float(weights @ self.mean) for weights in points],
            }
        )
        return minimum, frontier


def signal_calendar(prices: pd.DataFrame, request: dict) -> pd.DatetimeIndex:
    """Choose evaluation bootstrap and period-end signals executable inside the window.

    Args:
        prices: Price history indexed by common observation dates.
        request: Requested dates, lookback and rebalance cadence.

    Returns:
        Increasing signal dates including the close immediately before the first execution.
    """
    dates = prices.index
    first = dates.searchsorted(pd.Timestamp(request["start"]))
    last = dates.searchsorted(pd.Timestamp(request["end"]), side="right") - 1
    lookback = request["parameters"]["lookback_bars"]
    if first <= lookback or first >= last:
        raise ResearchError(
            "INSUFFICIENT_DATA", f"评估前需要至少 {lookback + 1} 条价格，且至少两期估值。"
        )
    period = "M" if request["parameters"]["rebalance_frequency"] == "monthly" else "W-SUN"
    executed = dates[first : last + 1]
    preceding = dates[first - 1 : last]
    selected = preceding.to_period(period) != executed.to_period(period)
    selected[0] = True
    return preceding[selected]


def generate_allocation_targets(
    prices: pd.DataFrame,
    dates: pd.DatetimeIndex,
    request: dict,
) -> pd.DataFrame:
    """Fit constrained maximum Sharpe at each signal using a trailing window.

    Args:
        prices: Prices [date, asset], including warmup.
        dates: Permitted signal closes, already filtered by the trading calendar.
        request: Portfolio estimate settings.

    Returns:
        Target weights [signal date, asset] for next-close execution.
    """
    returns = prices.pct_change(fill_method=None).iloc[1:]
    lookback = request["parameters"]["lookback_bars"]
    records = []
    for date in dates:
        sample = returns.loc[:date].tail(lookback)
        if len(sample) < lookback:
            raise ResearchError(
                "INSUFFICIENT_DATA", f"{date.date()} 的估计窗口只有 {len(sample)} 条收益。"
            )
        records.append(PortfolioModel.fit(sample, request).max_sharpe())
    return pd.DataFrame(records, columns=prices.columns, index=dates)


def analyze_portfolio_risk(
    panel: pd.DataFrame,
    benchmark: pd.Series,
    weights: np.ndarray,
    model: PortfolioModel,
    request: dict,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Attribute conditional volatility and estimate CAPM on common weekly endpoints.

    Args:
        panel: Training prices [date, asset], including initial price.
        benchmark: Market prices labeled with equivalent week endpoints.
        weights: Current optimized long weights [assets].
        model: Covariance used to compute those weights.
        request: Rate assumption, effective end date and instrument identifiers.

    Returns:
        Course result, asset risk contributions and CAPM for individual assets/portfolio.
    """
    volatility = model.volatility(weights)
    contribution = weights * (model.covariance @ weights) / volatility
    risk_table = pd.DataFrame(
        {
            "instrument_id": panel.columns,
            "weight": weights,
            "volatility_contribution": contribution,
            "risk_share": contribution / volatility,
        }
    )
    joint = panel.join(benchmark.rename("market"), how="inner").dropna().pct_change().iloc[1:]
    if len(joint) < 4 or joint["market"].var() <= 1e-14:
        raise ResearchError("INSUFFICIENT_DATA", "CAPM 需要至少四期共同、具有市场波动的收益。")
    periods = 52 if request["frequency"] == "weekly" else 252
    cash_rate = model.annual_rf / periods
    market = joint["market"] - cash_rate
    responses = joint[panel.columns].copy()
    responses["portfolio"] = responses.to_numpy() @ weights
    capm_rows = []
    for symbol, series in responses.items():
        excess = series - cash_rate
        beta = float(market.cov(excess) / market.var())
        alpha = float((excess.mean() - beta * market.mean()) * periods)
        r_squared = float(excess.corr(market) ** 2) if excess.var() > 1e-16 else 0.0
        capm_rows.append((symbol, beta, alpha, r_squared, len(market)))
    capm_table = pd.DataFrame(
        capm_rows, columns=["instrument_id", "beta", "alpha_annual", "r_squared", "observations"]
    )
    last = capm_table.iloc[-1]
    result = analysis_result(
        "analyze_portfolio_risk",
        request,
        {
            "beta": float(last.beta),
            "alpha_annual": float(last.alpha_annual),
            "r_squared": float(last.r_squared),
            "capm_observations": int(last.observations),
            "max_risk_share": float(risk_table["risk_share"].max()),
        },
        "将期末最优权重固定后回看同一估计窗口，估计其市场暴露与风险贡献。",
        ["CAPM 使用沪深300作为市场代理。", "固定权重归因描述估计窗口内的暴露。"],
    )
    return result, risk_table, capm_table


def optimize_portfolio(
    returns: pd.DataFrame, request: dict
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Compute the capped frontier, minimum-variance and maximum-Sharpe allocations.

    Args:
        returns: Unannualized simple returns [observations, assets] indexed by close date.
        request: Normalized request with date cutoff, trailing window, cap and rate.

    Returns:
        Seven-field analysis result and frontier/portfolio_weights tables.
    """
    symbols = request["instruments"]
    if not isinstance(returns.index, pd.DatetimeIndex) or not returns.index.is_monotonic_increasing:
        raise ResearchError("INVALID_REQUEST", "收益表必须按日期升序排列。")
    if (
        not returns.index.is_unique
        or set(symbols) != set(returns.columns)
        or not returns.columns.is_unique
    ):
        raise ResearchError("INVALID_REQUEST", "收益表日期和标的应唯一，标的须与研究请求一致。")
    lookback = request["parameters"]["lookback_bars"]
    sample = returns.loc[: request["end"], symbols].tail(lookback)
    if len(sample) < lookback:
        raise ResearchError(
            "INSUFFICIENT_DATA", f"截至请求日期需要 {lookback} 条收益，实际为 {len(sample)}。"
        )
    model = PortfolioModel.fit(sample, request)
    weights = model.max_sharpe()
    minimum, frontier = model.efficient_frontier()
    volatility = model.volatility(weights)
    expected = float(weights @ model.mean)
    as_of = sample.index[-1]
    result = analysis_result(
        "optimize_portfolio",
        {**request, "end": as_of.date().isoformat()},
        {
            "expected_return": expected,
            "volatility": volatility,
            "expected_sharpe": (expected - model.annual_rf) / volatility,
            "minimum_volatility": model.volatility(minimum),
        },
        "用评估期末可见的历史收益估计最大夏普组合与受限有效前沿。",
        ["历史均值估计误差会放大权重集中。"],
    )
    weight_table = pd.concat(
        [
            pd.DataFrame(
                {
                    "solution_id": name,
                    "as_of": as_of,
                    "instrument_id": symbols,
                    "weight": target,
                }
            )
            for name, target in {"max_sharpe": weights, "minimum_variance": minimum}.items()
        ],
        ignore_index=True,
    )
    return result, {"frontier": frontier, "portfolio_weights": weight_table}


def run_portfolio(prices: pd.DataFrame, benchmark: pd.Series, request: dict) -> RecipeResult:
    """Run the five-stock comparison, end-date frontier and CAPM attribution.

    Args:
        prices: Weekly stock prices [week, asset], including estimation history.
        benchmark: Broad market closes on equivalent week labels.
        request: Validated portfolio research request.

    Returns:
        Course analysis results and version-compatible tabular artifacts.
    """
    panel = checked_prices(prices).loc[: request["end"]]
    dates = signal_calendar(panel, request)
    request = {**request, "end": panel.index[-1].date().isoformat()}
    maximum_targets = generate_allocation_targets(panel, dates, request)
    equal_targets = pd.DataFrame(1 / panel.shape[1], columns=panel.columns, index=dates)
    runs = {
        name: run_backtest(
            panel,
            targets,
            request,
            name,
        )
        for name, targets in {"equal_weight": equal_targets, "max_sharpe": maximum_targets}.items()
    }
    tables = collect_backtests(runs)
    tables["target_weights"]["reason"] = tables["target_weights"]["strategy_id"].map(
        {
            "equal_weight": "调仓日恢复各资产等额配置",
            "max_sharpe": "按当前估计窗口与持仓上限重新求最大夏普组合",
        }
    )
    estimation = panel.tail(request["parameters"]["lookback_bars"] + 1)
    sample = estimation.pct_change().iloc[1:]
    optimization, allocation_tables = optimize_portfolio(sample, request)
    tables.update(allocation_tables)
    current = tables["portfolio_weights"].query("solution_id == 'max_sharpe'")
    weights = current.set_index("instrument_id").loc[panel.columns, "weight"].to_numpy()
    if benchmark is None:
        raise ResearchError("INSUFFICIENT_DATA", "组合归因需要市场基准收盘价。")
    risk, tables["risk_contributions"], tables["capm"] = analyze_portfolio_risk(
        estimation,
        benchmark,
        weights,
        PortfolioModel.fit(sample, request),
        request,
    )
    realized = runs["max_sharpe"][0]
    difference = realized["cum_return"] - runs["equal_weight"][0]["cum_return"]
    results = [
        market_summary(panel, request),
        optimization,
        risk,
        analysis_result(
            "compare_backtests",
            request,
            {**realized, "return_difference": difference},
            "最大夏普组合扣费后累计收益"
            + ("高于" if difference > 0 else "等于或低于")
            + "等权基准。",
            ["成交按下一有效周收盘价模拟。", "固定股票池可能有选择偏差。"],
        ),
    ]
    return results, tables
