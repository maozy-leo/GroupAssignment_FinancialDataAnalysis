"""Four comparable equity/bond allocations with nested volatility and ML overlays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from FinalProject.analytics.backtest import (
    RecipeResult,
    analysis_result,
    checked_prices,
    collect_backtests,
    market_summary,
    run_backtest,
)
from FinalProject.analytics.portfolio import generate_allocation_targets, signal_calendar
from FinalProject.analytics.strategies import walk_forward_predictions
from FinalProject.analytics.timeseries import garch_risk_forecasts
from FinalProject.contracts import ResearchError


def run_combined(
    prices: pd.DataFrame,
    benchmark: pd.Series | None,
    request: dict,
) -> RecipeResult:
    """Attribute the incremental changes from optimization, volatility and direction signals.

    Args:
        prices: Common ETF closes [dates, equity and bond ETF] with training history.
        benchmark: Optional broad equity-market proxy used by the directional model.
        request: Validated combined experiment request with common costs and dates.

    Returns:
        Analysis records and artifacts including per-signal diagnostics and trade ledgers.
    """
    equity, bond = request["instruments"]
    panel = checked_prices(prices.loc[: request["end"], [equity, bond]])
    request = {**request, "end": panel.index[-1].date().isoformat()}
    params = request["parameters"]
    dates = signal_calendar(panel, request)
    optimized = generate_allocation_targets(panel, dates, request)
    forecasts = garch_risk_forecasts(
        panel[equity],
        dates,
        horizon=5,
        lookback=params["lookback_bars"],
    ).reindex(dates)
    predictions = walk_forward_predictions(
        panel[equity],
        dates,
        horizon=5,
        train_window=params["lookback_bars"],
        benchmark=benchmark,
    ).reindex(dates)
    probabilities = predictions["probability"]
    if (
        not np.isfinite(forecasts).all()
        or (forecasts <= 0).any()
        or not np.isfinite(probabilities).all()
    ):
        raise ResearchError("INSUFFICIENT_DATA", "共同调仓时间缺少完整的波动预测或样本外方向概率。")

    floor = 1 - params["max_weight"]
    unconstrained = params["risk_budget"] / forecasts
    risk_limited = np.minimum(optimized[equity], unconstrained).clip(lower=floor)
    gated = risk_limited.where(probabilities >= params["probability_threshold"], floor)
    exposures = {
        "fixed_60_40": pd.Series(0.6, index=dates),
        "mean_variance": optimized[equity],
        "volatility_overlay": risk_limited,
        "ml_overlay": gated,
    }
    runs = {
        name: run_backtest(
            panel,
            pd.DataFrame({equity: weights, bond: 1 - weights}),
            request,
            name,
        )
        for name, weights in exposures.items()
    }
    tables = collect_backtests(runs)
    diagnostics = pd.DataFrame(
        {
            **exposures,
            "forecast_annual_vol": forecasts,
            "up_probability": probabilities,
            "risk_budget": params["risk_budget"],
            "probability_threshold": params["probability_threshold"],
            "train_label_end": predictions["train_label_end"],
            "constraint_floor": floor,
        }
    )
    tables["allocation_signals"] = diagnostics.rename_axis("signal_at").reset_index()
    reasons = pd.DataFrame(
        {
            "fixed_60_40": "调仓日恢复六四配置",
            "mean_variance": "按当期滚动最大夏普权重再平衡",
            "volatility_overlay": np.where(
                risk_limited < optimized[equity] - 1e-9, "权益波动预算触发减仓", "保留均值方差权重"
            ),
            "ml_overlay": np.where(
                probabilities < params["probability_threshold"],
                "上涨概率低于阈值",
                "维持波动约束后的权重",
            ),
        },
        index=dates,
    )
    reason_table = (
        reasons.rename_axis("signal_at")
        .reset_index()
        .melt(id_vars="signal_at", var_name="strategy_id", value_name="reason")
    )
    tables["target_weights"] = (
        tables["target_weights"]
        .drop(columns="reason")
        .merge(
            reason_table,
            on=["signal_at", "strategy_id"],
            validate="many_to_one",
        )
    )
    tables["comparison"]["incremental_return"] = tables["comparison"]["cum_return"].diff().fillna(0)
    comparison = tables["comparison"].set_index("strategy_id")
    variance_metrics = {
        "optimization_return_difference": float(
            comparison.at["mean_variance", "incremental_return"]
        ),
        "rebalance_count": len(dates),
    }
    overlay_metrics = {
        "volatility_return_difference": float(
            comparison.at["volatility_overlay", "incremental_return"]
        ),
        "direction_return_difference": float(comparison.at["ml_overlay", "incremental_return"]),
        "volatility_reductions": int((risk_limited < optimized[equity] - 1e-9).sum()),
        "ml_reductions": int((gated < risk_limited - 1e-9).sum()),
    }
    results = [
        market_summary(panel, request),
        analysis_result(
            "generate_allocation_targets",
            request,
            variance_metrics,
            "同一交易日历比较固定六四配置和滚动最大夏普配置。",
            ["滚动均值估计会随窗口变化。"],
        ),
        analysis_result(
            "apply_risk_overlay",
            request,
            overlay_metrics,
            "先按权益波动预算限制权益比重，方向概率低于阈值时将权益降至持仓约束下限，差额转入债券。",
            ["单资产上限可能限制可实现的去风险幅度。", "五日目标与节假日实际持有期可能不同。"],
        ),
        analysis_result(
            "compare_backtests",
            request,
            runs["ml_overlay"][0],
            "四组均按同一成交与费率假设记录每笔交易，比较表的差值是相邻两组累计收益之差。",
            ["收益差异与叠加规则的先后顺序有关。"],
        ),
    ]
    return results, tables
