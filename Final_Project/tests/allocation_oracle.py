"""Independent audit of the six-stock, frozen-target portfolio experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from workspace.artifacts import ArtifactContext


SYMBOLS = {"600519.SH", "000858.SZ", "600036.SH", "601318.SH", "000333.SZ", "600276.SH"}
CUTOFF = "2025-01-02"
CAP = 0.25


def _close(observed: object, expected: object) -> None:
    np.testing.assert_allclose(
        observed,
        expected,
        rtol=1e-9,
        atol=1e-11,
        equal_nan=False,
    )


def verify_ledgers(
    held_out: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    metrics: dict,
) -> None:
    """Rebuild out-of-sample accounting from individual prices and portfolio targets.

    Args:
        held_out: Simple returns [test days, stocks] in chronological order.
        tables: Weight, accounting, comparison and attribution artifacts.
        metrics: Published scalar summaries for the two portfolios.

    Returns:
        None. Raises AssertionError if any figure or date is inconsistent.
    """
    targets = tables["weights"].set_index("symbol").sort_index()
    daily = tables["daily_returns"].set_index("date")
    wealth = tables["comparison_equity"].set_index("date")
    summary = tables["comparison"].set_index("variant")
    parts = tables["attribution"].set_index(["variant", "symbol"]).sort_index()
    pd.testing.assert_index_equal(targets.index, held_out.columns, exact=False)
    for frame in (daily, wealth):
        pd.testing.assert_index_equal(frame.index, held_out.index, exact=False)
    _close(targets["equal_weight"], 1 / len(targets))

    for variant in ("min_variance", "equal_weight"):
        weights = targets[variant]
        _close(weights.sum(), 1.0)
        gross = (held_out * weights).sum(axis=1)
        curve = (1 + gross).cumprod()
        loss = curve / curve.cummax().clip(lower=1.0) - 1
        volatility = gross.std() * np.sqrt(252)
        _close(daily[variant], gross)
        _close(wealth[variant], curve)
        for key, value in (
            ("total_return", curve.iloc[-1] - 1),
            ("max_drawdown", loss.min()),
            ("ann_vol", volatility),
        ):
            _close(summary.loc[variant, key], value)
            _close(metrics[f"{variant}_{key}"], value)

        # Use observed covariances with portfolio returns, independent of matrix attribution.
        contributions = parts.loc[variant]
        pd.testing.assert_index_equal(contributions.index, weights.index, exact=False)
        covariance = held_out.apply(lambda asset: asset.cov(gross))
        shares = weights * covariance / gross.var()
        _close(contributions["weight"], weights)
        _close(contributions["risk_share"], shares)
        _close(contributions["risk_contribution"], shares * volatility)
        prefix = "equal_weight_" if variant == "equal_weight" else ""
        for symbol, share in shares.items():
            _close(metrics[f"{prefix}{symbol}_risk_share"], share)
            if variant == "min_variance":
                _close(metrics[f"{symbol}_weight"], weights[symbol])


def _check_fit(training: pd.DataFrame, weights: pd.Series, cap: float) -> None:
    """Check optimality of the capped allocation without calling the production optimizer.

    Args:
        training: Daily training returns [training days, stocks].
        weights: Fitted target vector [stocks], indexed by symbol.
        cap: Expected upper bound per security as a fraction.

    Returns:
        None. Rejects infeasible or materially suboptimal allocations.
    """
    if not weights.between(0, cap).all():
        raise AssertionError("最小方差组合违反非负或单股上限约束")
    _close(weights.sum(), 1.0)
    # A feasible transfer from a held stock to one below the cap cannot reduce
    # variance at the optimum. This condition is sufficient for convex variance.
    covariance = training.cov()
    marginal = covariance @ weights
    source = marginal[weights > 1e-8].max()
    destination = marginal[weights < cap - 1e-8].min()
    if source - destination > 2e-6 * np.trace(covariance):
        raise AssertionError("仅用训练期协方差可进一步降低组合方差")


def verify_allocation(reply: dict, context: ArtifactContext, cap: float = CAP) -> dict:
    """Audit the PORTFOLIO live study using only its authenticated price snapshot.

    Args:
        reply: Completed ChatService response for the six-stock study.
        context: Artifact access restricted to the response's grants.
        cap: Upper limit requested for this study, supplied independently of model outputs.

    Returns:
        The verified tool metrics, including decimal returns and risk shares.
    """
    results = [
        item for task in reply["tasks"] for item in task["results"]
        if item["tool"] == "evaluate_allocation"
    ]
    if len(results) != 1 or results[0]["status"] != "success":
        raise AssertionError("应且仅应有一项成功的 evaluate_allocation 研究")
    result = results[0]
    metrics = result["metrics"]
    source = result["provenance"]
    expected = {"dataset_id": source["dataset_id"], "oos_start": CUTOFF, "max_weight": cap}
    if source["parameters"] != expected:
        raise AssertionError("组合参数与指定快照、切分日或单股上限不符")
    if source["rebalance"] != "daily" or source["return_basis"] != "gross":
        raise AssertionError("组合须按日恢复目标权重并报告毛收益")

    prices = context.read_table(source["dataset_id"])
    if set(prices["symbol"]) != SYMBOLS or metrics["n_symbols"] != len(SYMBOLS):
        raise AssertionError("组合研究的六只股票不匹配")
    close = prices.pivot(index="date", columns="symbol", values="adj_close")
    tradable = prices.pivot(index="date", columns="symbol", values="tradable")
    marks = close.where(tradable.eq(True)).ffill().where(close.notna())
    returns = (marks / marks.shift() - 1).loc["2023-01-03":"2025-12-31"].dropna()
    training = returns.loc[returns.index < CUTOFF]
    test = returns.loc[returns.index >= CUTOFF]
    for key, window, start, end in (
        ("train", training, "2023-01-03", "2024-12-31"),
        ("oos", test, CUTOFF, "2025-12-31"),
    ):
        if (
            source[f"{key}_start"] != start or source[f"{key}_end"] != end
            or window.index.min() != pd.Timestamp(start) or window.index.max() != pd.Timestamp(end)
            or len(window) != metrics[f"{key}_days"]
        ):
            raise AssertionError(f"{key} 日期或收益日数量不符")

    tables = {
        ref["type"]: context.read_table(ref["id"])
        for ref in result["artifacts"] if ref["format"] == "parquet"
    }
    weights = tables["weights"].set_index("symbol")["min_variance"].sort_index()
    _check_fit(training, weights, cap)
    _close(pd.Series(source["portfolio_weights"]).sort_index(), weights)
    _close(metrics["max_weight"], weights.max())
    verify_ledgers(test, tables, metrics)
    return metrics
