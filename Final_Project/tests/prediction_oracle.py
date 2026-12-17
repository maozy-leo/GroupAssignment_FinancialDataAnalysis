"""Audit the live 1/5/10-session classification study using frozen artifacts."""

from math import isclose

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from workspace.artifacts import ArtifactContext


def _check_scores(rows: pd.DataFrame, metrics: dict) -> None:
    """Independently score a fold or the combined sample with scikit-learn.

    Args:
        rows: Dated out-of-sample labels, probabilities and controls [days, fields].
        metrics: Scores from a training fold or a public tool result.

    Returns:
        None. Each reported score must match the recomputed value.
    """
    truth = rows["y_true"]
    scores = rows["proba_up"]
    forecast = scores >= 0.5
    baseline = rows["baseline_pred"]
    expected = {
        "auc": roc_auc_score(truth, scores),
        "accuracy": accuracy_score(truth, forecast),
        "f1": f1_score(truth, forecast, zero_division=0),
        "baseline_accuracy": accuracy_score(truth, baseline),
        "baseline_f1": f1_score(truth, baseline, zero_division=0),
    }
    for key, value in expected.items():
        if not isclose(metrics[key], value, abs_tol=1e-12):
            raise AssertionError(f"{key} 与独立评分不符")


def _check_folds(
    prices: pd.DataFrame,
    horizon: int,
    predictions: pd.DataFrame,
    folds: pd.DataFrame,
) -> None:
    """Rebuild labels and training-majority forecasts from the full market clock.

    Args:
        prices: Frozen single-stock quotes [sessions, fields], indexed by date.
        horizon: Trading sessions between decision and label.
        predictions: Forecast evidence [test days, fields].
        folds: Expanding-window boundaries and scores [folds, fields].

    Returns:
        None. Raises if a training label crosses a test boundary.
    """
    close = prices["adj_close"]
    # The longest feature requires 20 returns, i.e. 21 prices. A zero rolling
    # volume invalidates the volume ratio. Shift before filtering eligible dates.
    has_volume = prices["volume"].rolling(20).sum().gt(0)
    eligible = prices["tradable"] & close.shift(20).notna() & has_volume
    maturity = prices.index.to_series().shift(-horizon).where(eligible).dropna()
    actual = (close.shift(-horizon) > close).astype(int)
    rows = predictions.set_index("date")
    expected = maturity.loc["2023-01-03":]
    if not rows.index.equals(expected.index) or not rows["label_date"].eq(expected).all():
        raise AssertionError(f"{horizon} 日预测日期、标签日期或样本覆盖有误")
    valid_labels = rows["y_true"].eq(actual.loc[rows.index]).all()
    if not valid_labels or not rows["proba_up"].between(0, 1).all():
        raise AssertionError(f"{horizon} 日真实标签或概率不符合行情")
    if folds["fold"].tolist() != [1, 2, 3, 4, 5] or not rows["fold"].is_monotonic_increasing:
        raise AssertionError("样本外折序不完整")
    if rows["fold"].unique().tolist() != folds["fold"].tolist():
        raise AssertionError("样本外预测未被五个测试窗口完整覆盖")

    for fold in folds.itertuples():
        testing = rows.loc[rows["fold"].eq(fold.fold)]
        if testing.empty or (testing.index[0], testing.index[-1]) != (
            fold.test_start_date, fold.test_end_date
        ):
            raise AssertionError("测试日期与逐折记录不一致")
        train = maturity[maturity < testing.index[0]]
        if (
            fold.train_label_end != train.max()
            or fold.train_end_date != train.index[-1]
            or fold.n_train != len(train)
            or fold.n_test != len(testing)
        ):
            raise AssertionError("训练边界或样本量与严格剔除未实现标签后的结果不符")
        majority = int(actual.loc[train.index].mean() >= 0.5)
        if not testing["baseline_pred"].eq(majority).all():
            raise AssertionError("多数类基准与该折训练期不符")
        _check_scores(testing, fold._asdict())


def verify_predictions(
    reply: dict,
    context: ArtifactContext,
    horizons: tuple[int, ...] = (1, 5, 10),
) -> list[dict]:
    """Verify one shared sample, requested horizons and one evaluation per artifact.

    Args:
        reply: Reviewed live prediction exchange from ChatService.
        context: Read permissions for the current exchange's artifacts.
        horizons: Expected forecast horizons in exchange sessions.

    Returns:
        Training metric records in increasing horizon order.
    """
    results = [item for task in reply["tasks"] for item in task["results"]]
    trains = [item for item in results if item["tool"] == "train_predictor"]
    evaluations = [item for item in results if item["tool"] == "evaluate_predictor"]
    if not horizons or len(trains) != len(horizons) or len(evaluations) != len(horizons):
        raise AssertionError("每个期限应有一次训练和复核")
    if any(item["status"] != "success" for item in trains + evaluations):
        raise AssertionError("预测或复核未成功")
    datasets = {item["provenance"]["dataset_id"] for item in trains}
    if len(datasets) != 1:
        raise AssertionError("不同期限未使用同一冻结行情")
    prices = context.read_table(datasets.pop()).set_index("date").sort_index()
    if set(prices["symbol"]) != {"600519.SH"} or not prices.index.is_unique:
        raise AssertionError("预测样本必须为 600519.SH 唯一日行情")
    bounds = (pd.Timestamp("2023-01-03"), pd.Timestamp("2025-12-31"))
    if bounds[0] not in prices.index or prices.index[-1] != bounds[1]:
        raise AssertionError("预测样本区间不符")
    if not prices["is_evaluation"].eq(prices.index >= bounds[0]).all():
        raise AssertionError("预测样本评分期标记不符")

    by_id = {item["provenance"]["parameters"]["artifact_id"]: item for item in evaluations}
    output = []
    for train in trains:
        horizon = train["provenance"]["parameters"]["horizon"]
        refs = {ref["type"]: ref["id"] for ref in train["artifacts"]}
        evaluation = by_id.pop(refs["predictions"], None)
        if not evaluation or evaluation["provenance"]["horizon"] != horizon:
            raise AssertionError("独立评分未一一引用对应期限的样本外预测")
        predictions = context.read_table(refs["predictions"])
        folds = context.read_table(refs["folds"])
        if train["metrics"]["n_folds"] != len(folds):
            raise AssertionError("训练报告的折数与明细不一致")
        _check_folds(
            prices,
            horizon,
            predictions,
            folds,
        )
        for item in (train, evaluation):
            if item["metrics"]["n_samples"] != len(predictions):
                raise AssertionError("汇总评分样本数不符")
            _check_scores(predictions, item["metrics"])
        output.append({"horizon": horizon, **train["metrics"]})

    output.sort(key=lambda row: row["horizon"])
    if [row["horizon"] for row in output] != sorted(horizons):
        raise AssertionError(f"预测期限应为 {sorted(horizons)} 个交易日")
    return output
