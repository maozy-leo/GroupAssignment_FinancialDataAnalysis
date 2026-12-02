"""C tools for causal feature construction, rolling classification and strategy backtests."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from FinalProject.analytics.backtest import (
    analysis_result,
    checked_prices,
    collect_backtests,
    market_summary,
    run_backtest,
)
from FinalProject.contracts import ResearchError


REFIT_BARS = 20
CLASSIFIER_LABELS = {"logistic": "逻辑回归", "decision_tree": "浅层决策树"}


def validate_close(close: pd.Series) -> None:
    """Validate the chronological price boundary used by the research tools.

    Args:
        close: Numeric, positive prices indexed by unique ascending close dates.

    Returns:
        None. Invalid observations or index values raise a research error.
    """
    checked_prices(close.to_frame())


def _features(close: pd.Series, benchmark: pd.Series | None) -> pd.DataFrame:
    returns = close.pct_change(fill_method=None)
    features = pd.DataFrame(
        {
            "momentum_1": returns,
            "momentum_5": close.pct_change(5, fill_method=None),
            "momentum_20": close.pct_change(20, fill_method=None),
            "volatility_20": returns.rolling(20).std(),
        }
    )
    if benchmark is not None:
        market = benchmark.reindex(close.index)
        features["relative_momentum_5"] = features["momentum_5"] - market.pct_change(
            5, fill_method=None
        )
    return features


def generate_rule_signals(close: pd.Series, fast: int, slow: int) -> pd.DataFrame:
    """Compute observable dual-moving-average exposures.

    Args:
        close: Daily closes indexed by signal date.
        fast: Length of the short moving average in price observations.
        slow: Length of the long moving average, strictly above the short one.

    Returns:
        Ready-to-trade signals indexed by observation date, after both warmups.
    """
    validate_close(close)
    if fast < 2 or slow <= fast:
        raise ResearchError("INVALID_REQUEST", "均线应满足 2 ≤ fast_window < slow_window。")
    table = pd.DataFrame(
        {
            "close": close,
            "fast_ma": close.rolling(fast).mean(),
            "slow_ma": close.rolling(slow).mean(),
        }
    ).dropna()
    table["equity_target"] = table["fast_ma"].gt(table["slow_ma"]).astype(float)
    return table.rename_axis("date")


def walk_forward_predictions(
    close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    horizon: int = 5,
    train_window: int = 120,
    benchmark: pd.Series | None = None,
    classifier: str = "logistic",
) -> pd.DataFrame:
    """Fit a rolling classifier on fully observed labels and emit held-out probabilities.

    Args:
        close: Positive daily closes with a sorted DatetimeIndex.
        signal_dates: Dates on which a signal can be issued after the close.
        horizon: Holding length in trading bars beginning at the next close.
        train_window: Number of eligible observations in each training fold.
        benchmark: Optional close series for the relative momentum feature.
        classifier: logistic or decision_tree; each uses the same causal training folds.

    Returns:
        Rows indexed by signal date, including probability, fold, training cutoff,
        execution and target dates, realized forward return and binary outcome.
        Incomplete future outcomes remain missing, preserving live predictions.
    """
    validate_close(close)
    if classifier not in CLASSIFIER_LABELS:
        raise ResearchError("INVALID_REQUEST", f"未登记的方向分类器 {classifier!r}。")
    if horizon < 1 or train_window < 20:
        raise ResearchError("INVALID_REQUEST", "预测期至少为一根行情，训练窗口至少为二十根。")
    features = _features(close, benchmark)
    dates = close.index.to_series()
    target_start = dates.shift(-1)
    target_end = dates.shift(-(horizon + 1))
    future_return = close.shift(-(horizon + 1)).div(close.shift(-1)).sub(1)
    outcomes = future_return.gt(0).where(future_return.notna())
    valid_features = features.notna().all(axis=1)
    signal_dates = close.index.intersection(signal_dates).sort_values()

    rows: list[dict] = []
    model = None
    constant_probability = 0.0
    last_fit = -REFIT_BARS
    fold = 0
    train_label_end = pd.NaT
    for date in signal_dates:
        if not valid_features.loc[date]:
            continue
        location = close.index.get_loc(date)
        if location - last_fit >= REFIT_BARS:
            eligible = features.index[valid_features & (target_end <= date)][-train_window:]
            if len(eligible) < train_window:
                continue
            labels = outcomes.loc[eligible].astype(int)
            # One-class training windows have a defined empirical probability.
            constant_probability = float(labels.iloc[0])
            model = None
            if labels.nunique() > 1:
                if classifier == "decision_tree":
                    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0)
                else:
                    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=0))
                model.fit(features.loc[eligible], labels)
            last_fit = location
            train_label_end = target_end.loc[eligible].max()
            fold += 1
        probability = constant_probability
        if model is not None:
            probability = float(model.predict_proba(features.loc[[date]])[0, 1])
        rows.append(
            {
                "date": date,
                "fold": fold,
                "classifier": classifier,
                "train_label_end": train_label_end,
                "target_start": target_start.loc[date],
                "target_end": target_end.loc[date],
                "probability": probability,
                "forward_return": future_return.loc[date],
                "actual": outcomes.loc[date],
            }
        )
    columns = [
        "date",
        "fold",
        "classifier",
        "train_label_end",
        "target_start",
        "target_end",
        "probability",
        "forward_return",
        "actual",
    ]
    return pd.DataFrame(rows, columns=columns).set_index("date")


def score_probabilities(observed: pd.DataFrame, threshold: float) -> dict[str, float]:
    """Score labeled predictions at one probability threshold.

    Args:
        observed: Predictions with known binary actual values and finite probabilities.
        threshold: Threshold for assigning the positive class.

    Returns:
        Number of scored predictions, F1 and AUC when both labels occur.
    """
    labels = observed["actual"].astype(int)
    scores = {
        "observations": int(len(labels)),
        "f1": float(f1_score(labels, observed["probability"] >= threshold, zero_division=0)),
    }
    if labels.nunique() == 2:
        scores["auc"] = float(roc_auc_score(labels, observed["probability"]))
    return scores


def run_strategy(
    prices: pd.DataFrame,
    benchmark: pd.Series | None,
    request: dict,
) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    """Compare buy-and-hold, moving averages and rolling classification signals after costs.

    Args:
        prices: Daily closes shaped [bars, instruments], including prehistory.
        benchmark: Optional market index closes for a relative momentum feature.
        request: Validated C request with evaluation interval and parameters.

    Returns:
        Course analysis objects and dated tables for signals, OOS scores and ledger.
    """
    symbol = request["instruments"][0]
    close = prices[symbol].loc[: request["end"]]
    validate_close(close)
    request = {**request, "end": close.index[-1].date().isoformat()}
    params = request["parameters"]
    fast = params["fast_window"]
    slow = params["slow_window"]
    threshold = params["probability_threshold"]
    classifier = params.get("classifier", "logistic")
    train_window = params.get("lookback_bars", 120)
    horizon = params.get("forecast_horizon", 1)
    start = close.index.searchsorted(pd.Timestamp(request["start"]))
    if start < 1 or start >= len(close) - 2:
        raise ResearchError("INSUFFICIENT_DATA", "策略区间需要预热数据及至少三个估值日。")

    signal_dates = close.index[start - 1 : -1]
    predictions = walk_forward_predictions(
        close,
        signal_dates,
        horizon=horizon,
        train_window=train_window,
        benchmark=benchmark,
        classifier=classifier,
    )
    averages = generate_rule_signals(close, fast, slow)
    if not predictions.index.equals(signal_dates) or not signal_dates.isin(averages.index).all():
        raise ResearchError("INSUFFICIENT_DATA", "所选区间的首笔交易缺少足够的均线或模型预热数据。")
    observed = predictions.dropna(subset=["actual"])
    if observed.empty or observed["actual"].nunique() < 2:
        raise ResearchError(
            "UNDEFINED_REQUIRED_METRIC", "区间内已实现的涨跌标签需要同时包含两个类别才能计算 AUC。"
        )

    scores = score_probabilities(observed, threshold)
    folds = [
        {"fold": int(fold), **score_probabilities(group, threshold)}
        for fold, group in observed.groupby("fold")
    ]
    averages = averages.loc[signal_dates]
    strategies = {
        "buy_hold": pd.Series(1.0, index=signal_dates[:1]),
        "dual_ma": averages["equity_target"],
        classifier: predictions["probability"].ge(threshold).astype(float),
    }
    runs = {
        name: run_backtest(
            close.to_frame(symbol),
            exposure.to_frame(symbol),
            request,
            name,
        )
        for name, exposure in strategies.items()
    }
    artifacts = collect_backtests(runs)
    artifacts.update(
        {
            "predictions": predictions.reset_index(),
            "validation": pd.DataFrame(folds),
            "ma_signals": averages.rename_axis("date").reset_index(),
        }
    )
    results = [
        market_summary(close, request),
        analysis_result(
            "generate_rule_signals",
            request,
            runs["dual_ma"][0],
            "双均线策略在短均线高于长均线时持有权益，按下一收盘价模拟成交。",
            ["盘整期容易反复换仓。"],
        ),
        analysis_result(
            "train_predict_walk_forward",
            request,
            {**scores, "folds": len(folds), "uses_market_feature": int(benchmark is not None)},
            f"{CLASSIFIER_LABELS[classifier]}仅使用信号日已成熟的标签拟合，在后续预测折计算上涨概率。",
            ["各折样本量有限，单一类别折的 AUC 留空。", "概率阈值影响换手和费用。"],
        ),
        analysis_result(
            "run_backtest",
            request,
            runs[classifier][0],
            "样本外概率超过或等于阈值时持有权益，投向现金的部分按零收益计。",
            ["收盘模拟成交的费率和流动性假设会影响结果。"],
        ),
    ]
    return results, artifacts
