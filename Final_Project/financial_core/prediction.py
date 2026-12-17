"""Price/volume direction research with expanding, label-purged test folds."""

import numpy as np
import pandas as pd

from .features import price_history, price_volume_features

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


def _evaluate(rows: pd.DataFrame) -> dict[str, float | None]:
    """Score the classifier and its training-majority control on the same dates.

    Args:
        rows: Out-of-sample predictions [test sessions, fields].

    Returns:
        AUC (undefined with a single test class), F1 and accuracy at 0.5, and
        baseline metrics. Average ranks give equal scores half credit.
    """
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
    if len(labels) < MIN_TRAIN + MIN_TEST:
        raise ValueError(f"有效预测样本仅 {len(labels)} 条，需至少 {MIN_TRAIN + MIN_TEST} 条")
    last_initial_label = labels["label_date"].iloc[MIN_TRAIN - 1]
    test_days = labels.loc[start:].index
    test_days = test_days[test_days > last_initial_label]
    if len(test_days) < MIN_TEST:
        raise ValueError(
            f"评分期内仅有 {len(test_days)} 条可评估样本，"
            f"需要至少 {MIN_TRAIN} 条已实现训练标签和 {MIN_TEST} 条测试记录"
        )

    n_folds = min(MAX_FOLDS, len(test_days) // MIN_TEST)
    folds: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for index in range(n_folds):
        lo = index * len(test_days) // n_folds
        hi = (index + 1) * len(test_days) // n_folds
        testing = labels.loc[test_days[lo:hi]].copy()
        # Using actual label dates keeps the gap valid across suspensions.
        training = labels[labels["label_date"] < testing.index[0]]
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
                **_evaluate(testing),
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
        **_evaluate(predictions),
        "n_folds": len(folds),
        "n_samples": len(predictions),
        "latest_proba_up": float(probability),
    }
    return {
        "metrics": pd.DataFrame([summary]),
        "folds": folds,
        "predictions": predictions,
        "latest": pd.DataFrame([latest]),
    }
