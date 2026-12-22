"""Price/volume direction research with expanding, label-purged test folds."""

import numpy as np
import pandas as pd

from .features import price_history, price_volume_features
from .machine_learning import purged_folds

MIN_TRAIN = 60
MIN_TEST = 10
MAX_FOLDS = 5


def _probabilities(
    train: pd.DataFrame, target: pd.Series, test: pd.DataFrame
) -> np.ndarray:
    """Fit L2 logistic regression by Newton updates on training statistics only.

    Args:
        train: Numeric predictor matrix [train sessions, features].
        target: Binary observed outcomes [train sessions].
        test: Predictor matrix [test sessions, features] in the same order.

    Returns:
        Float64 probabilities [test sessions]. A constant training label gets
        its empirical frequency rather than an unidentifiable logistic model.
    """
    if target.nunique() == 1:
        return np.full(len(test), float(target.iloc[0]))

    mean = train.mean()
    scale = train.std(ddof=0)
    scale = scale.where(scale.ge(1e-12), 1.0)
    standardized = ((train - mean) / scale).to_numpy(dtype=float)
    # Design [train sessions, 1 + features]. The intercept has no L2 penalty.
    design = np.column_stack([np.ones(len(train)), standardized])
    y = target.to_numpy(dtype=float)
    weights = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    for _ in range(80):
        scores = np.clip(design @ weights, -35, 35)
        probability = 1.0 / (1.0 + np.exp(-scores))
        curvature = (probability * (1.0 - probability)).clip(min=1e-9)
        gradient = design.T @ (probability - y) + penalty @ weights
        hessian = design.T @ (design * curvature[:, None]) + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    else:
        raise ValueError("逻辑回归未收敛，请检查训练样本和特征尺度")

    score = ((test - mean) / scale).to_numpy(dtype=float) @ weights[1:] + weights[0]
    return 1.0 / (1.0 + np.exp(-np.clip(score, -35, 35)))


def _f1(actual: pd.Series, predicted: pd.Series) -> float:
    count = actual.sum() + predicted.sum()
    return float(2 * (actual & predicted).sum() / count) if count else 0.0


def _classification_scores(rows: pd.DataFrame) -> dict[str, float | None]:
    """Score the classifier and its training-majority control on the same dates.

    Args:
        rows: Out-of-sample predictions [test sessions, fields].

    Returns:
        AUC (undefined with a single test class), F1 and accuracy at 0.5, and
        baseline metrics. Average ranks give equal scores half credit.
    """
    required = {"y_true", "baseline_pred", "proba_up"}
    if rows.empty or not required <= set(rows):
        raise ValueError("rows 需要非空的 y_true、baseline_pred 和 proba_up")
    if not rows[["y_true", "baseline_pred"]].isin([0, 1]).all().all():
        raise ValueError("y_true、baseline_pred 必须为二元标记")
    if not rows["proba_up"].between(0, 1).fillna(False).all():
        raise ValueError("proba_up 必须在 [0, 1] 内")
    actual = rows["y_true"].astype(bool)
    predicted = rows["proba_up"].ge(0.5)
    baseline = rows["baseline_pred"].astype(bool)
    positives = int(actual.sum())
    negatives = len(actual) - positives
    auc = None
    if positives and negatives:
        ranks = rows["proba_up"].rank(method="average")
        u_stat = ranks[actual].sum() - positives * (positives + 1) / 2
        auc = float(u_stat / (positives * negatives))

    return {
        "auc": auc,
        "f1": _f1(actual, predicted),
        "accuracy": float(actual.eq(predicted).mean()),
        "baseline_f1": _f1(actual, baseline),
        "baseline_accuracy": float(actual.eq(baseline).mean()),
    }


def evaluate_predictions(rows: pd.DataFrame) -> dict[str, float | int | None]:
    """Compute pooled scores and, if available, equally weighted fold scores.

    Args:
        rows: Out-of-sample predictions [test sessions, fields] with y_true,
            baseline_pred and proba_up. An optional integer fold identifies
            the model used to generate each forecast.

    Returns:
        Pooled scores and optional per-fold means, sample deviations for AUC
        and F1, total folds, and folds with both classes. Single-class folds
        only drop out of the AUC calculations.
    """
    scores: dict[str, float | int | None] = dict(_classification_scores(rows))
    if "fold" not in rows:
        return scores
    if rows["fold"].isna().any() or not pd.api.types.is_integer_dtype(rows["fold"]):
        raise ValueError("fold 应为无缺失的整数折编号")

    # Pooling ranks across separately fitted models can reverse the ranking
    # observed within each fold. Report both without replacing the pooled AUC.
    folds = pd.DataFrame([
        _classification_scores(group) for _, group in rows.groupby("fold", sort=False)
    ])
    scores["n_folds"] = len(folds)
    scores["n_auc_folds"] = int(folds["auc"].count())
    for name, values in folds.items():
        valid = values.dropna()
        scores[f"fold_mean_{name}"] = float(valid.mean()) if len(valid) else None
        if name in {"auc", "f1"}:
            scores[f"fold_std_{name}"] = float(valid.std()) if len(valid) > 1 else None
    return scores


def _walk_forward(
    features: pd.DataFrame, labels: pd.DataFrame, start: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce chronological test forecasts from fully matured training labels.

    Args:
        features: Finite predictors [signal dates, 6] indexed by date.
        labels: Realized outcomes [labeled dates, 2] with y_true and label_date.
        start: Earliest permitted test date in YYYY-MM-DD format.

    Returns:
        Fold details [folds, fields] and dated predictions [test dates, fields].
    """
    splits = purged_folds(
        labels["label_date"],
        start,
        min_train=MIN_TRAIN,
        min_test=MIN_TEST,
        max_folds=MAX_FOLDS,
    )
    folds: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for index, (train_days, test_days) in enumerate(splits):
        testing = labels.loc[test_days].copy()
        training = labels.loc[train_days]
        testing["fold"] = index + 1
        testing["baseline_pred"] = int(training["y_true"].mean() >= 0.5)
        testing["proba_up"] = _probabilities(
            features.loc[training.index], training["y_true"], features.loc[testing.index]
        )
        predictions.append(testing)
        folds.append(
            {
                "fold": index + 1,
                "train_end_date": training.index[-1],
                "train_label_end": training["label_date"].max(),
                "test_start_date": testing.index[0],
                "test_end_date": testing.index[-1],
                "n_train": len(training),
                "n_test": len(testing),
                **_classification_scores(testing),
            }
        )
    return pd.DataFrame(folds), pd.concat(predictions).reset_index()


def predict(
    prices: pd.DataFrame,
    start: str,
    end: str,
    horizon: int = 5,
) -> dict[str, pd.DataFrame]:
    """Evaluate daily direction forecasts, then fit the latest available estimate.

    Args:
        prices: Single-symbol history [sessions, fields] with price, volume and
            tradability. Rows before start may be used for training.
        start: Earliest allowed out-of-sample forecast date, YYYY-MM-DD.
        end: Inclusive information cutoff, YYYY-MM-DD.
        horizon: Positive number of trading sessions (1 to 30) per outcome.

    Returns:
        One-row metrics pooled across test dates, folds, predictions and a
        one-row latest forecast. The latter has no realized label or score.
    """
    if type(horizon) is not int or not 1 <= horizon <= 30:
        raise ValueError(f"horizon 应为 1 至 30 的整数，收到 {horizon!r}")

    history = price_history(prices, start, end)
    features = price_volume_features(history).loc[history["tradable"]].dropna()
    # Shift on the full session calendar before filtering eligible signal dates.
    labels = pd.DataFrame(
        {
            "label_date": history.index.to_series().shift(-horizon),
            "y_true": history["adj_close"].shift(-horizon).gt(history["adj_close"]).astype(int),
        }
    ).loc[features.index].dropna()
    folds, predictions = _walk_forward(features, labels, start)

    latest_day = features.index[-1]
    observed = labels[labels["label_date"] < latest_day]
    probability = _probabilities(
        features.loc[observed.index], observed["y_true"], features.loc[[latest_day]]
    )[0]
    latest = {
        "date": latest_day,
        "symbol": history["symbol"].iloc[0],
        "proba_up": float(probability),
        "horizon": horizon,
    }
    summary = {
        **evaluate_predictions(predictions),
        "n_samples": len(predictions),
        "latest_proba_up": float(probability),
    }
    return {
        "metrics": pd.DataFrame([summary]),
        "folds": folds,
        "predictions": predictions,
        "latest": pd.DataFrame([latest]),
    }
