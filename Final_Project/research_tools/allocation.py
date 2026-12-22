"""Fit one allocation on a training window and audit it against an equal-weight control."""

from __future__ import annotations

import math

import pandas as pd
from pydantic import Field, field_validator

from financial_core import portfolio, risk
from financial_core.features import trading_date
from financial_core.metrics import evaluate
from financial_core.performance import TRADING_DAYS
from financial_core.visualization import plot_series

from .contracts import StrictModel
from .datasets import Day, Selection, select
from .registry import Experiment, Identifier, RESEARCH_REGISTRY, require_samples


class AllocationEvaluation(StrictModel):
    """Compare frozen targets on a held-out portion of an authorized price snapshot."""

    dataset_id: Identifier
    oos_start: Day = Field(description="首个样本外收益日，训练集严格早于此日期")
    max_weight: float = Field(gt=0, le=1, description="单股目标权重上限，以小数表示")


    @field_validator("oos_start")
    @classmethod
    def validate_date(cls, value: str) -> str:
        trading_date(value, "oos_start")
        return value


def _split_returns(
    params: AllocationEvaluation,
    call: Experiment,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split common returns after calculating close-to-close changes across the cutoff.

    Args:
        params: Frozen price reference and first permissible evaluation date.
        call: Scoped tool context that records the effective observation windows.

    Returns:
        Daily decimal returns [training days, assets] and [test days, assets],
        with identical column order. Pre-sample rows supply marks only.
    """
    sample = select(Selection(dataset_id=params.dataset_id), call)
    matrix = sample.returns(call)
    # One mask per return date, including the return ending on the boundary.
    before = matrix.index < pd.Timestamp(params.oos_start)
    training = matrix.loc[before]
    held_out = matrix.loc[~before]
    require_samples(len(training), 2, "训练期共同收益日")
    require_samples(len(held_out), 2, "样本外共同收益日")

    call.provenance.update({
        "train_start": training.index[0].date().isoformat(),
        "train_end": training.index[-1].date().isoformat(),
        "oos_start": held_out.index[0].date().isoformat(),
        "oos_end": held_out.index[-1].date().isoformat(),
        "rebalance": "daily",
        "annualization_days": TRADING_DAYS,
        "return_basis": "gross",
    })
    return training, held_out


def _targets(training: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Fit a long-only minimum-variance portfolio and form its equal-weight control.

    Args:
        training: Historical daily decimal returns [training days, assets].
        cap: Per-security exposure ceiling, as a decimal fraction.

    Returns:
        Frozen targets [assets, 2], indexed by symbol with one column per variant.
    """
    optimal = portfolio.optimize_portfolio(training, cap)
    if not optimal.between(0, cap).all() or not math.isclose(optimal.sum(), 1, abs_tol=1e-10):
        raise ValueError("最小方差权重未满足非负、满仓和单股上限约束")
    return pd.DataFrame({
        "min_variance": optimal,
        "equal_weight": 1 / len(optimal),
    }).rename_axis("symbol")


def _compare(
    held_out: pd.DataFrame,
    weights: pd.DataFrame,
    call: Experiment,
) -> None:
    """Compare daily rebalanced portfolios and reconcile ex-post volatility shares.

    Args:
        held_out: Common out-of-sample decimal returns [test days, assets].
        weights: Frozen, fully invested targets [assets, 2].
        call: Experiment receiving summary metrics and complete evidence.

    Returns:
        None. Stores daily returns and wealth [test days, 3], performance
        [2, 4] and Euler risk attribution [2 * assets, 5] for the two portfolios.
    """
    daily: pd.DataFrame = held_out @ weights
    curves = (1.0 + daily).cumprod().reset_index()
    summaries: list[dict] = []
    parts: list[pd.DataFrame] = []
    for variant, target in weights.items():
        stats = evaluate(daily[variant])
        allocation = risk.risk_attribution(held_out, target)
        if stats.ann_vol is None or not math.isclose(
            float(allocation["risk_contribution"].sum()),
            stats.ann_vol,
            abs_tol=1e-10,
        ):
            raise ValueError(f"{variant} 各股风险贡献之和与组合年化波动不一致")

        figures = {
            "total_return": stats.total_return,
            "max_drawdown": stats.max_drawdown,
            "ann_vol": stats.ann_vol,
        }
        call.metrics.update({f"{variant}_{key}": value for key, value in figures.items()})
        summaries.append({"variant": variant, **figures})
        allocation.insert(0, "variant", variant)
        parts.append(allocation)

        # Keep larger universes in the evidence table to bound the agent context.
        if len(target) > 10:
            continue
        prefix = "equal_weight_" if variant == "equal_weight" else ""
        for row in allocation.itertuples():
            call.metrics[f"{prefix}{row.symbol}_risk_share"] = row.risk_share
            if variant == "min_variance":
                call.metrics[f"{row.symbol}_weight"] = row.weight

    call.tables.update({
        "daily_returns": daily.reset_index(),
        "comparison_equity": curves,
        "comparison": pd.DataFrame(summaries),
        "attribution": pd.concat(parts, ignore_index=True),
    })
    call.images["comparison_plot"] = plot_series(curves, list(weights), "Out-of-sample gross NAV")


@RESEARCH_REGISTRY.register(
    "portfolio",
    (
        "weights", "daily_returns", "comparison_equity", "comparison",
        "attribution", "comparison_plot",
    ),
    requires=("prices",),
    capabilities=("out_of_sample_allocation", "minimum_variance", "risk_decomposition"),
    components=("optimize_portfolio", "analyze_portfolio", "risk_attribution"),
)
def evaluate_allocation(params: AllocationEvaluation, call: Experiment) -> str:
    """用训练期估计一次限仓最小方差权重，冻结后与等权组比较样本外毛收益和分股波动风险贡献。

    Args:
        params: Authorized dataset, inclusive evaluation cutoff and position limit.
        call: Scoped experiment receiving the fitted targets and out-of-sample evidence.

    Returns:
        Chinese summary of the chronological split and baseline comparison.
    """
    training, held_out = _split_returns(params, call)
    weights = _targets(training, params.max_weight)
    call.provenance["portfolio_weights"] = weights["min_variance"].to_dict()
    call.tables["weights"] = weights.reset_index()
    call.metrics.update({
        "train_days": len(training),
        "oos_days": len(held_out),
        "n_symbols": len(weights),
        "max_weight": float(weights["min_variance"].max()),
    })
    call.check_deadline()
    _compare(held_out, weights, call)
    call.warnings.append(
        "两组每日恢复冻结的目标权重，未计交易费用和成交限制。风险贡献按样本外协方差事后分解。"
    )
    return (
        f"已用截至 {training.index[-1].date()} 的收益估计一次最小方差权重，"
        f"自 {held_out.index[0].date()} 起与等权组合进行样本外比较"
    )
