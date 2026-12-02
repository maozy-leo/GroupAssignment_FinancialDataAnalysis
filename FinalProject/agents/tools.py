"""Versioned financial tool calls with in-memory, run-scoped table references."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from FinalProject.analytics import backtest, portfolio, strategies, timeseries
from FinalProject.contracts import PARAMETER_RULES, ResearchError, validate_result


@dataclass
class ToolContext:
    """Trusted run state. Tables supplied to the model are addressed by artifact ID."""

    request: dict
    artifacts: dict[str, pd.DataFrame]
    run_id: str = "interactive"

    def table(self, artifact_id: str) -> pd.DataFrame:
        """Resolve an existing table in the current run.

        Args:
            artifact_id: Exact registered identifier.

        Returns:
            DataFrame supplied by the caller or an earlier tool execution.
        """
        frame = self.artifacts.get(artifact_id)
        if not isinstance(frame, pd.DataFrame):
            raise ResearchError("INVALID_REQUEST", f"当前运行没有表格 {artifact_id!r}。")
        return frame


ToolResult = tuple[dict, dict[str, pd.DataFrame]]
Handler = Callable[[ToolContext, dict, dict], ToolResult]
REFERENCE = {"type": "string", "minLength": 1, "maxLength": 200}
AS_OF = {"type": "string", "format": "date"}


@dataclass(frozen=True)
class ToolSpec:
    """Financial tool discovery information and its validated in-process handler."""

    name: str
    description: str
    schema: dict
    handler: Handler
    version: str = "1.0"


_TOOLS: dict[str, ToolSpec] = {}


def _register(
    name: str,
    description: str,
    required: list[str],
    options: dict | None = None,
    constraints: dict | None = None,
) -> Callable[[Handler], Handler]:
    properties = {key: REFERENCE for key in required}
    properties.update(options or {})
    properties["as_of"] = AS_OF
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": required,
        **(constraints or {}),
    }

    def register(handler: Handler) -> Handler:
        _TOOLS[name] = ToolSpec(
            name=name,
            description=description,
            schema=schema,
            handler=handler,
        )
        return handler

    return register


def _parameters(*names: str) -> dict:
    return {name: PARAMETER_RULES[name] for name in names}


def _panel(context: ToolContext, artifact_id: str, end: str) -> pd.DataFrame:
    frame = context.table(artifact_id)
    if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_monotonic_increasing:
        raise ResearchError("INVALID_REQUEST", f"{artifact_id} 需要按日期升序的 DatetimeIndex。")
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ResearchError("INVALID_REQUEST", f"{artifact_id} 的日期和列名必须唯一。")
    sample = frame.loc[:end]
    if sample.empty:
        raise ResearchError("INSUFFICIENT_DATA", f"{end} 以前没有可用的 {artifact_id} 观测。")
    return sample


def _instrument(frame: pd.DataFrame, args: dict) -> pd.Series:
    symbol = args.get("instrument_id")
    if symbol is None and frame.shape[1] == 1:
        symbol = frame.columns[0]
    if symbol not in frame.columns:
        raise ResearchError("INVALID_REQUEST", "单标的工具需要指定表中的 instrument_id。")
    return frame[symbol]


def _result(
    name: str,
    request: dict,
    metrics: dict,
    conclusion: str,
    risk: str,
) -> dict:
    return backtest.analysis_result(
        name,
        request,
        metrics,
        conclusion,
        [risk],
    )


def list_financial_tools() -> list[dict]:
    """Describe every callable financial tool and its accepted JSON arguments.

    Returns:
        JSON-compatible tool descriptions, versions, input schemas and result type.
    """
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "version": spec.version,
            "input_schema": deepcopy(spec.schema),
            "output_type": "AnalysisResult",
        }
        for spec in _TOOLS.values()
    ]


def execute_tool(tool_name: str, arguments: dict, context: ToolContext) -> dict:
    """Validate and execute a single financial tool using trusted artifact references.

    Args:
        tool_name: Name returned by list_financial_tools.
        arguments: JSON object containing registered table IDs and optional parameters.
        context: Run-scoped request and mutable table store.

    Returns:
        Course analysis object with references to newly registered output tables.

    Raises:
        ResearchError: Unknown tool, malformed input or undefined required result.
    """
    if tool_name not in _TOOLS:
        raise ResearchError("INVALID_REQUEST", f"未登记工具 {tool_name!r}。")
    spec = _TOOLS[tool_name]
    validator = Draft202012Validator(spec.schema, format_checker=FormatChecker())
    error = next(validator.iter_errors(arguments), None)
    if error:
        raise ResearchError("INVALID_REQUEST", f"{tool_name} {error.json_path}: {error.message}")
    if any(isinstance(v, float) and not np.isfinite(v) for v in arguments.values()):
        raise ResearchError("INVALID_REQUEST", "数值参数必须有限。")
    request = deepcopy(context.request)
    end = arguments.get("as_of", request["end"])
    if pd.Timestamp(end) > pd.Timestamp(request["end"]):
        raise ResearchError("INVALID_REQUEST", "工具信息截点超过本次运行的截止日期。")
    request["end"] = end
    request["parameters"].update({k: v for k, v in arguments.items() if k in PARAMETER_RULES})
    try:
        result, frames = spec.handler(context, arguments, request)
    except ResearchError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ResearchError("INVALID_REQUEST", f"{tool_name} 数据或参数不符合协议：{exc}") from exc

    validate_result(result)
    refs = []
    pending = {}
    for name, frame in frames.items():
        sequence = 1
        base = f"{tool_name}.{name}"
        while f"{base}.{sequence}" in context.artifacts:
            sequence += 1
        artifact_id = f"{base}.{sequence}"
        refs.append({"artifact_id": artifact_id, "schema": f"{name}.v1", "format": "dataframe"})
        pending[artifact_id] = frame
    context.artifacts.update(pending)
    return {
        **result,
        "artifacts": refs,
        "tool_version": spec.version,
        "run_id": context.run_id,
        "snapshot_id": request["snapshot_id"],
        "arguments": dict(arguments),
    }


@_register(
    "market_summary",
    "计算共同样本的区间收益、年化波动和最大回撤。",
    ["prices_artifact_id"],
)
def _summary(context: ToolContext, args: dict, request: dict) -> ToolResult:
    prices = _panel(context, args["prices_artifact_id"], request["end"])
    return backtest.market_summary(prices, request), {}


@_register(
    "optimize_portfolio",
    "在指定截点求受约束的最大夏普、最小方差权重与有效前沿。",
    ["returns_artifact_id"],
    {
        **_parameters(
            "max_weight",
            "mean_shrinkage",
            "risk_free_rate_annual",
            "lookback_bars",
        ),
        "method": {"enum": ["max_sharpe"]},
    },
)
def _optimize(context: ToolContext, args: dict, request: dict) -> ToolResult:
    returns = _panel(context, args["returns_artifact_id"], request["end"])
    request = {**request, "instruments": returns.columns.tolist()}
    return portfolio.optimize_portfolio(returns, request)


@_register(
    "analyze_portfolio_risk",
    "计算指定优化解的波动贡献并对市场超额收益做 CAPM 回归。",
    ["prices_artifact_id", "weights_artifact_id", "benchmark_artifact_id"],
    {**_parameters("lookback_bars", "risk_free_rate_annual"), "solution_id": REFERENCE},
)
def _risk(context: ToolContext, args: dict, request: dict) -> ToolResult:
    prices = _panel(context, args["prices_artifact_id"], request["end"])
    prices = prices.tail(request["parameters"]["lookback_bars"] + 1)
    market = _instrument(_panel(context, args["benchmark_artifact_id"], request["end"]), {})
    weights = context.table(args["weights_artifact_id"])
    selected = weights[
        (weights["solution_id"] == args.get("solution_id", "max_sharpe"))
        & (pd.to_datetime(weights["as_of"]) <= request["end"])
    ]
    selected = selected.loc[selected["as_of"].eq(selected["as_of"].max())]
    values = selected.set_index("instrument_id")["weight"].reindex(prices.columns).to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1):
        raise ResearchError("INVALID_REQUEST", "风险分析需要与价格列一致的单位和权重。")
    model = portfolio.PortfolioModel.fit(prices.pct_change(fill_method=None).iloc[1:], request)
    result, attribution, capm = portfolio.analyze_portfolio_risk(
        prices,
        market,
        values,
        model,
        request,
    )
    return result, {"risk_contributions": attribution, "capm": capm}


@_register(
    "generate_allocation_targets",
    "在每个调仓时点用当时可见的历史收益估计组合权重。",
    ["prices_artifact_id"],
    _parameters(
        "lookback_bars",
        "rebalance_frequency",
        "max_weight",
        "mean_shrinkage",
        "risk_free_rate_annual",
    ),
)
def _allocation(context: ToolContext, args: dict, request: dict) -> ToolResult:
    prices = _panel(context, args["prices_artifact_id"], request["end"])
    dates = portfolio.signal_calendar(prices, request)
    targets = portfolio.generate_allocation_targets(prices, dates, request)
    result = _result(
        "generate_allocation_targets",
        request,
        {"signals": len(targets)},
        "每个信号仅使用当时窗口拟合权重。",
        "估计均值在短窗口内可能不稳定。",
    )
    return result, {"target_matrix": targets}


@_register(
    "generate_rule_signals",
    "用双均线产生收盘时点可见的多头或现金信号。",
    ["prices_artifact_id"],
    {**_parameters("fast_window", "slow_window"), "instrument_id": REFERENCE},
)
def _rule(context: ToolContext, args: dict, request: dict) -> ToolResult:
    close = _instrument(_panel(context, args["prices_artifact_id"], request["end"]), args)
    params = request["parameters"]
    signals = strategies.generate_rule_signals(
        close,
        params.get("fast_window", 20),
        params.get("slow_window", 120),
    )
    if signals.empty:
        raise ResearchError("INSUFFICIENT_DATA", "价格历史不足以计算慢均线。")
    signals["instrument_id"] = close.name
    result = _result(
        "generate_rule_signals",
        {**request, "instruments": [close.name]},
        {"signal_count": len(signals), "latest_target": float(signals.equity_target.iloc[-1])},
        "双均线方向已按收盘时点计算。",
        "震荡价格可能产生多次换向。",
    )
    return result, {"signals": signals.reset_index()}


@_register(
    "train_predict_walk_forward",
    "逐折拟合逻辑回归或浅层决策树，生成样本外上涨概率。",
    ["prices_artifact_id"],
    {
        **_parameters(
            "lookback_bars",
            "forecast_horizon",
            "probability_threshold",
            "classifier",
        ),
        "instrument_id": REFERENCE,
        "benchmark_artifact_id": REFERENCE,
    },
)
def _predict(context: ToolContext, args: dict, request: dict) -> ToolResult:
    close = _instrument(_panel(context, args["prices_artifact_id"], request["end"]), args)
    market = None
    if "benchmark_artifact_id" in args:
        market = _instrument(_panel(context, args["benchmark_artifact_id"], request["end"]), {})
    params = request["parameters"]
    first = max(0, close.index.searchsorted(pd.Timestamp(request["start"])) - 1)
    predictions = strategies.walk_forward_predictions(
        close,
        close.index[first:],
        horizon=params.get("forecast_horizon", 1),
        train_window=params.get("lookback_bars", 120),
        benchmark=market,
        classifier=params.get("classifier", "logistic"),
    )
    if predictions.empty:
        raise ResearchError("INSUFFICIENT_DATA", "请求区间缺少模型训练与预测观测。")
    observed = predictions.dropna(subset=["actual"])
    metrics = {"forecasts": len(predictions), "folds": int(predictions["fold"].nunique())}
    if not observed.empty:
        metrics.update(
            strategies.score_probabilities(observed, params.get("probability_threshold", 0.5))
        )
    predictions["instrument_id"] = close.name
    result = _result(
        "train_predict_walk_forward",
        {**request, "instruments": [close.name]},
        metrics,
        "使用已成熟的交易标签训练并记录各折样本外概率。",
        "未实现的未来标签留空。",
    )
    return result, {"predictions": predictions.reset_index()}


@_register(
    "build_target_weights",
    "将单资产规则信号或上涨概率变成目标权益敞口与剩余现金。",
    ["signals_artifact_id"],
    _parameters("probability_threshold"),
)
def _targets(context: ToolContext, args: dict, request: dict) -> ToolResult:
    signals = context.table(args["signals_artifact_id"]).set_index("date").sort_index()
    signals = signals.loc[: request["end"]]
    if signals.empty or signals["instrument_id"].nunique() != 1 or not signals.index.is_unique:
        raise ResearchError("INVALID_REQUEST", "仓位映射需要同一标的、每个日期一行的信号表。")
    values = signals["probability"] if "probability" in signals else signals["equity_target"]
    if not np.isfinite(values).all() or not values.between(0, 1).all():
        raise ResearchError("INVALID_REQUEST", "信号敞口或概率须为 [0, 1] 内的有限值。")
    if "probability" in signals:
        values = values.ge(request["parameters"].get("probability_threshold", 0.5)).astype(float)
    targets = values.to_frame(signals["instrument_id"].iloc[0])
    result = _result(
        "build_target_weights",
        request,
        {"observations": len(targets)},
        "已将信号转为下一次收盘可执行的目标权重。",
        "剩余现金按零收益处理。",
    )
    return result, {"target_matrix": targets}


@_register(
    "run_backtest",
    "按下一收盘成交复核仓位、费用、净值及回撤。",
    ["prices_artifact_id", "targets_artifact_id", "strategy_id"],
    _parameters("cost_bps_per_side", "risk_free_rate_annual"),
)
def _backtest(context: ToolContext, args: dict, request: dict) -> ToolResult:
    prices = _panel(context, args["prices_artifact_id"], request["end"])
    targets = _panel(context, args["targets_artifact_id"], request["end"])
    metrics, tables = backtest.run_backtest(
        prices.loc[:, targets.columns],
        targets,
        request,
        args["strategy_id"],
    )
    result = _result(
        "run_backtest",
        request,
        metrics,
        "净值和实际仓位由逐笔成交账本计算。",
        "收盘价模拟成交，现金按零收益估值。",
    )
    tables["nav"].attrs["comparison_basis"] = (
        request["snapshot_id"],
        request["frequency"],
        request["parameters"].get("cost_bps_per_side", 0),
        request["parameters"].get("risk_free_rate_annual", 0),
    )
    return result, tables


@_register(
    "compare_backtests",
    "在同一估值日历上比较多个策略的扣费后结果。",
    ["nav_artifact_ids"],
    {"nav_artifact_ids": {"type": "array", "items": REFERENCE, "minItems": 1, "uniqueItems": True}},
)
def _compare(context: ToolContext, args: dict, request: dict) -> ToolResult:
    inputs = [context.table(key) for key in args["nav_artifact_ids"]]
    bases = {table.attrs.get("comparison_basis") for table in inputs}
    if len(bases) != 1:
        raise ResearchError("INVALID_REQUEST", "净值表的快照、费用或年化口径不一致。")
    nav = pd.concat(inputs, ignore_index=True)
    if pd.to_datetime(nav["date"]).max() > pd.Timestamp(request["end"]):
        raise ResearchError("INVALID_REQUEST", "净值表包含晚于评估截点的日期。")
    if nav.duplicated(["date", "strategy_id"]).any() or nav["strategy_id"].nunique() < 2:
        raise ResearchError("INVALID_REQUEST", "比较至少需要两个策略且各策略日期唯一。")
    rows = []
    common_dates = None
    for name, ledger in nav.groupby("strategy_id"):
        ledger = ledger.sort_values("date").reset_index(drop=True)
        if common_dates is not None and not common_dates.equals(ledger["date"]):
            raise ResearchError("INVALID_REQUEST", "比较需要相同的估值日期。")
        common_dates = ledger["date"]
        rows.append({"strategy_id": name, **backtest.performance_metrics(ledger, request)})
    summary = pd.DataFrame(rows)
    result = _result(
        "compare_backtests",
        request,
        {
            "strategies": len(rows),
            "return_spread": float(summary.cum_return.max() - summary.cum_return.min()),
        },
        "在相同估值日期计算各策略的绩效。",
        "收益差异受策略风险敞口影响。",
    )
    return result, {"comparison": summary}


@_register(
    "diagnose_series",
    "计算对数价格与收益的 ADF、KPSS 以及收益和平方收益的 ACF。",
    ["prices_artifact_id"],
    {"instrument_id": REFERENCE},
)
def _diagnose(context: ToolContext, args: dict, request: dict) -> ToolResult:
    close = _instrument(_panel(context, args["prices_artifact_id"], request["end"]), args)
    metrics, correlations = timeseries.diagnose_series(close.loc[request["start"] :])
    result = _result(
        "diagnose_series",
        {**request, "instruments": [close.name]},
        metrics,
        "已计算价格与收益的平稳性检验以及自相关。",
        "KPSS 的区间外 p 值取表列边界。",
    )
    return result, {"acf": correlations}


@_register(
    "forecast_series",
    "预测收益区间或比较 ARIMA 与随机游走的国债利率水平预测。",
    [],
    {
        **_parameters("lookback_bars", "forecast_horizon", "interval_level"),
        "instrument_id": REFERENCE,
        "prices_artifact_id": REFERENCE,
        "series_artifact_id": REFERENCE,
        "model_family": {"enum": ["return_volatility", "rate_levels"]},
    },
    constraints={
        "oneOf": [
            {
                "required": ["prices_artifact_id"],
                "not": {"required": ["series_artifact_id"]},
                "properties": {"model_family": {"const": "return_volatility"}},
            },
            {
                "required": ["series_artifact_id", "model_family"],
                "not": {"required": ["prices_artifact_id"]},
                "properties": {"model_family": {"const": "rate_levels"}},
            },
        ],
    },
)
def _forecast(context: ToolContext, args: dict, request: dict) -> ToolResult:
    if args.get("model_family") == "rate_levels":
        return _rate_forecast(context, args, request)
    close = _instrument(_panel(context, args["prices_artifact_id"], request["end"]), args)
    params = request["parameters"]
    horizon = params.get("forecast_horizon", 1)
    first = max(0, close.index.searchsorted(pd.Timestamp(request["start"])) - horizon)
    forecasts, paths = timeseries.forecast_series(
        close,
        close.index[first:],
        horizon=horizon,
        lookback=params.get("lookback_bars", 120),
        level=params.get("interval_level", 0.9),
    )
    if paths.empty:
        raise ResearchError("INSUFFICIENT_DATA", "请求区间缺少方差估计所需的预热观测。")
    result = _result(
        "forecast_series",
        {**request, "instruments": [close.name]},
        {"garch_aic": float(paths.aic.iloc[-1]), "origins": len(paths)},
        "按历史窗口估计波动，生成相同水平的两组区间。",
        "区间基于零均值高斯创新。",
    )
    return result, {"forecasts": forecasts, "garch_parameters": paths.reset_index()}


def _rate_forecast(context: ToolContext, args: dict, request: dict) -> ToolResult:
    """Fit rate-level models and evaluate all matured forecasts on the same dates.

    Args:
        context: Run with named, dated yield observations.
        args: Validated forecast_series arguments for the rate_levels family.
        request: Effective user interval and estimator parameters.

    Returns:
        Summary plus forecast, conditional fit and available evaluation tables.
    """
    rates = _instrument(_panel(context, args["series_artifact_id"], request["end"]), args)
    params = request["parameters"]
    horizon = params.get("forecast_horizon", 1)
    first = max(0, rates.index.searchsorted(pd.Timestamp(request["start"])) - horizon)
    forecasts, fit_parameters = timeseries.forecast_rate_levels(
        rates,
        rates.index[first:],
        horizon=horizon,
        lookback=params.get("lookback_bars", 120),
        level=params.get("interval_level", 0.90),
    )
    latest = forecasts[forecasts["as_of"] == rates.index[-1]].set_index("model")
    metrics = {
        "origins": len(fit_parameters),
        "arima_point_yield": float(latest.at["arima_1_1_0", "point_forecast"]),
        "random_walk_point_yield": float(latest.at["random_walk", "point_forecast"]),
    }
    tables = {"forecasts": forecasts, "rate_parameters": fit_parameters}
    observed = forecasts.dropna(subset=["actual"])
    if not observed.empty:
        scores = timeseries.evaluate_forecast(observed)
        scores["rmse_bps"] = scores["rmse"] * 10_000
        scores["mean_width_bps"] = scores["mean_width"] * 10_000
        tables["coverage"] = scores
        for row in scores.itertuples():
            metrics[f"{row.model}_rmse_bps"] = float(row.rmse_bps)
    result = _result(
        "forecast_series",
        {**request, "instruments": [rates.name]},
        metrics,
        "以同一历史窗口比较含漂移的 ARIMA(1,1,0) 与无漂移随机游走，利率预测用小数、误差用基点。",
        "区间采用高斯创新和已估参数，预测期按有效观察日计。",
    )
    return result, tables


@_register(
    "evaluate_forecast",
    "按已实现目标日期计算区间覆盖率、宽度和点预测误差。",
    ["forecasts_artifact_id"],
)
def _evaluate(context: ToolContext, args: dict, request: dict) -> ToolResult:
    table = context.table(args["forecasts_artifact_id"])
    dates = pd.to_datetime(table["date"])
    scores = timeseries.evaluate_forecast(table[dates.between(request["start"], request["end"])])
    metrics = {f"{row.model}_coverage": float(row.coverage) for row in scores.itertuples()}
    result = _result(
        "evaluate_forecast",
        request,
        metrics,
        "用已实现收益独立核对区间命中和误差。",
        "多步预测之间的目标日期可能重叠。",
    )
    return result, {"coverage": scores}


@_register(
    "evaluate_factor",
    "对股票面板检验动量排序的横截面 Rank IC 和分组未来收益。",
    ["prices_artifact_id"],
    {
        "momentum_bars": {"type": "integer", "minimum": 1, "maximum": 500},
        "groups": {"type": "integer", "minimum": 2, "maximum": 10},
        **_parameters("forecast_horizon"),
    },
)
def _factor(context: ToolContext, args: dict, request: dict) -> ToolResult:
    prices = _panel(context, args["prices_artifact_id"], request["end"])
    periods = args.get("momentum_bars", 20)
    groups = args.get("groups", 3)
    horizon = request["parameters"].get("forecast_horizon", 5)
    if prices.shape[1] < groups:
        raise ResearchError("INSUFFICIENT_DATA", "横截面可选资产数量不足以分组。")
    prices = prices.astype(float)
    if np.isinf(prices.to_numpy()).any() or (prices <= 0).any().any():
        raise ResearchError("INVALID_REQUEST", "横截面观测价格须为有限正值或缺失值。")
    scores = prices.pct_change(periods, fill_method=None)
    returns = prices.shift(-(horizon + 1)).div(prices.shift(-1)).sub(1)
    ic_rows = []
    group_rows = []
    for date, signal in scores.loc[request["start"] :].iterrows():
        # Preassign quantiles using all available signals before checking future coverage.
        ranked = signal.dropna().rank(method="average")
        if len(ranked) < groups or ranked.nunique() < 2:
            continue
        quantiles = np.floor((ranked - 1) / (len(ranked) - 1) * groups).clip(upper=groups - 1) + 1
        realized = returns.loc[date, ranked.index].dropna()
        if len(realized) < groups or realized.nunique() < 2:
            continue
        aligned = ranked.loc[realized.index]
        if aligned.nunique() < 2:
            continue
        ic = aligned.rank().corr(realized.rank())
        ic_rows.append(
            {
                "date": date,
                "rank_ic": float(ic),
                "eligible": len(ranked),
                "observed": len(realized),
                "coverage": len(realized) / len(ranked),
            }
        )
        for group, observations in realized.groupby(quantiles.loc[realized.index]):
            group_rows.append(
                {
                    "date": date,
                    "group": int(group),
                    "mean_forward_return": float(observations.mean()),
                    "observed": len(observations),
                }
            )
    if not ic_rows:
        raise ResearchError("INSUFFICIENT_DATA", "没有可评分的横截面日期。")
    daily = pd.DataFrame(ic_rows)
    result = _result(
        "evaluate_factor",
        {**request, "instruments": prices.columns.tolist()},
        {
            "mean_rank_ic": float(daily.rank_ic.mean()),
            "observations": len(daily),
            "mean_coverage": float(daily.coverage.mean()),
        },
        "以调仓信号时点的动量排名评估下一收盘后持有期的横截面收益。",
        "区间和股票池选择可能影响横截面排序结论，分组收益尚未扣费。",
    )
    return result, {"rank_ic": daily, "factor_groups": pd.DataFrame(group_rows)}
