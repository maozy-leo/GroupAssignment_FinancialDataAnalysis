"""Independent numerical audit for the six-stock live factor question."""

from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.stats import pearsonr, rankdata, zscore
from statsmodels.regression.linear_model import OLS

from workspace.artifacts import ArtifactContext


SYMBOLS = {"600519.SH", "000858.SZ", "600036.SH", "601318.SH", "000333.SZ", "600276.SH"}


def _table(item: dict, name: str, context: ArtifactContext) -> pd.DataFrame:
    reference, = [ref for ref in item["artifacts"] if ref["type"] == name]
    return context.read_table(reference["id"])


def _match(value: float, expected: float, field: str) -> None:
    np.testing.assert_allclose(
        value,
        expected,
        rtol=1e-9,
        atol=1e-11,
        err_msg=field,
    )


def _expected(scores: np.ndarray, outcomes: np.ndarray, horizon: int) -> dict:
    """Recompute daily cross sections, two-stock bucket means and HAC inference.

    Args:
        scores: Signal scores [valid signal dates, 6 securities].
        outcomes: Forward simple returns [valid signal dates, 6 securities].
        horizon: Number of sessions to realization.

    Returns:
        Equal-date means, effective days and an intercept-only robust t test.
    """
    ic = pearsonr(scores, outcomes, axis=1).statistic
    signal_ranks = rankdata(scores, axis=1)
    rank_ic = pearsonr(signal_ranks, rankdata(outcomes, axis=1), axis=1).statistic
    ordered = np.take_along_axis(outcomes, scores.argsort(axis=1), axis=1)
    groups = ordered.reshape(len(ic), 3, 2).mean(axis=(0, 2))
    lags = max(horizon - 1, int(4 * (len(ic) / 100) ** (2 / 9)))
    intercept = OLS(ic, np.ones(len(ic))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "n_days": len(ic),
        "ic": ic.mean(),
        "rank_ic": rank_ic.mean(),
        "group_1": groups[0],
        "group_2": groups[1],
        "group_3": groups[2],
        "spread": groups[2] - groups[0],
        "nw_lags": lags,
        "ic_nw_t": intercept.tvalues[0],
    }


def _verify_risk(returns: pd.DataFrame, item: dict, context: ArtifactContext) -> dict:
    """Recompute Euler shares using each asset's covariance with portfolio returns.

    Args:
        returns: Daily decimal returns [scoring days, 6 securities].
        item: Persisted risk attribution response.
        context: Capability to read that task's evidence.

    Returns:
        Annualized volatility, largest risk contributor and its share.
    """
    portfolio = returns.mean(axis=1)
    volatility = float(portfolio.std() * np.sqrt(252))
    shares = returns.apply(portfolio.cov) / (len(SYMBOLS) * portfolio.var())
    details = _table(item, "attribution", context).set_index("symbol")
    if set(details.index) != SYMBOLS or not details.index.is_unique:
        raise AssertionError("风险归因明细应对每个标的恰有一行")
    metrics = item["metrics"]
    _match(metrics["annual_volatility"], volatility, "annual_volatility")
    _match(metrics["n_days"], len(returns), "n_days")
    for symbol, share in shares.items():
        _match(details.at[symbol, "weight"], 1 / len(SYMBOLS), symbol)
        for key, expected in (("risk_share", share), ("risk_contribution", volatility * share)):
            _match(details.at[symbol, key], expected, f"{symbol}.{key}")
            _match(metrics[f"{symbol}_{key}"], expected, f"{symbol}_{key}")
    if shares.idxmax() != metrics["largest_contributor"]:
        raise AssertionError("最大风险贡献标的不符")
    _match(metrics["largest_risk_share"], shares.max(), "largest_risk_share")
    return {"volatility": volatility, "largest": shares.idxmax(), "share": float(shares.max())}


def verify_factors(reply: dict, context: ArtifactContext) -> dict:
    """Verify live factor and independent risk results against frozen quotes only.

    Args:
        reply: Completed ChatService reply to the six-stock 2023–2025 question.
        context: Scoped reader of its price, comparison and attribution tables.

    Returns:
        Audited factor rows plus equal-weight volatility and largest risk share.
    """
    items = [item for task in reply["tasks"] for item in task["results"]]
    compare, = [item for item in items if item["tool"] == "compare_factors"]
    risk, = [item for item in items if item["tool"] == "risk_attribution"]
    dataset = compare["provenance"]["dataset_id"]
    if dataset != risk["provenance"]["dataset_id"]:
        raise AssertionError("风险归因与因子研究未复用同一快照")
    prices = context.read_table(dataset)
    close = prices.pivot(index="date", columns="symbol", values="adj_close").sort_index()
    if set(close) != SYMBOLS or close.isna().any().any() or not prices.tradable.all():
        raise AssertionError("指定六股快照应包含完整可交易的复权收盘价")
    start, end = "2023-01-03", "2025-12-31"
    if not prices.is_evaluation.eq(prices.date.between(start, end)).all():
        raise AssertionError("评分期标记不符")
    scored = close.loc[start:end]
    if len(scored) != 727 or close.index.get_loc(start) < 20:
        raise AssertionError("该研究需要 727 个评分日及至少 20 个预热日")

    # Rebuild each historical window independently from its 21 observed prices.
    history = close.loc[:end].tail(len(scored) + 20).to_numpy()
    windows = sliding_window_view(history, 21, axis=0)
    daily = windows[:, :, 1:] / windows[:, :, :-1] - 1
    momentum = windows[:, :, -1] / windows[:, :, 0] - 1
    low_volatility = -daily.std(axis=2, ddof=1)
    signals = {"momentum": momentum, "low_volatility": low_volatility}
    if compare["provenance"]["parameters"].get("include_composite"):
        signals["composite"] = (zscore(momentum, axis=1) + zscore(low_volatility, axis=1)) / 2
    rows = _table(compare, "factor_comparison", context).to_dict("records")
    pairs = set(product(signals, (1, 5, 10)))
    if len(rows) != len(pairs) or {(row["factor"], row["horizon"]) for row in rows} != pairs:
        raise AssertionError("因子或收益期限缺失、重复或超出范围")

    marks = scored.to_numpy()
    for row in rows:
        name, horizon = row["factor"], row["horizon"]
        outcomes = marks[horizon:] / marks[:-horizon] - 1
        expected = _expected(signals[name][:-horizon], outcomes, horizon)
        for field, value in expected.items():
            key = f"{name}_{horizon}d_{field}"
            _match(row[field], value, key)
            _match(compare["metrics"][key], value, key)
    returns = pd.DataFrame(daily[:, :, -1], columns=scored.columns)
    return {"rows": rows, **_verify_risk(returns, risk, context)}
