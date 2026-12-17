"""Out-of-sample tree comparisons, grouped ablations and probability calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .features import price_history, price_volume_features
from .machine_learning import purged_folds
from .prediction import MAX_FOLDS, MIN_TEST, MIN_TRAIN, _probabilities, evaluate_predictions


TreeModel = Literal["decision_tree", "random_forest", "gbdt"]
Classifier = Literal[TreeModel, "logistic"]
StudyKind = Literal["comparison", "ablation", "calibration"]
TREE_MODELS: tuple[TreeModel, ...] = ("decision_tree", "random_forest", "gbdt")
CLASSIFIERS: tuple[Classifier, ...] = (*TREE_MODELS, "logistic")
FEATURE_GROUPS = {
    "trend": ("ret_1", "ret_5", "ret_20", "ma_dev_20"),
    "volatility": ("vol_20",),
    "volume": ("vol_ratio_20",),
}
FEATURES = [column for group in FEATURE_GROUPS.values() for column in group]


@dataclass(frozen=True)
class TreeSettings:
    """One prespecified study. All model variants use the same test dates."""

    kind: StudyKind
    model: TreeModel = "random_forest"
    models: tuple[Classifier, ...] = CLASSIFIERS
    horizon: int = 5
    max_depth: int = 3
    min_samples_leaf: int = 20
    n_estimators: int = 80
    seed: int = 42
    calibration_size: int = 100


    def __post_init__(self) -> None:
        """Reject unsupported estimators and unbounded training workloads."""
        if self.kind not in ("comparison", "ablation", "calibration"):
            raise ValueError(f"不支持的研究类型 kind={self.kind!r}")
        if self.model not in TREE_MODELS:
            raise ValueError(f"model 应为 {TREE_MODELS} 之一，收到 {self.model!r}")
        if (
            not isinstance(self.models, tuple)
            or not self.models
            or any(name not in CLASSIFIERS for name in self.models)
            or len(set(self.models)) != len(self.models)
        ):
            raise ValueError(f"models 应为非空且无重复的分类器组合，收到 {self.models!r}")
        bounds = {
            "horizon": (1, 30),
            "max_depth": (1, 12),
            "min_samples_leaf": (1, 100),
            "n_estimators": (1, 300),
            "seed": (0, 2**32 - 1),
            "calibration_size": (30, 500),
        }
        for field, (lower, upper) in bounds.items():
            value = getattr(self, field)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{field} 应为 {lower} 至 {upper} 的整数，收到 {value!r}")


def _fit_tree(
    train: pd.DataFrame,
    target: pd.Series,
    test: pd.DataFrame,
    model: TreeModel,
    settings: TreeSettings,
) -> np.ndarray:
    """Fit once per fold and forecast all held-out rows without refitting.

    Args:
        train: Float predictors [train days, features].
        target: Binary labels [train days], aligned with train.
        test: Matching float predictors [test days, features].
        model: Tree family to train.
        settings: Prespecified depths, leaf size, ensemble size and seed.

    Returns:
        Float64 probabilities [test days]. Single-class samples predict their
        empirical frequency, including for models that require both classes.
    """
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    if target.nunique() == 1:
        return np.full(len(test), float(target.iloc[0]))

    options = {
        "max_depth": settings.max_depth,
        "min_samples_leaf": settings.min_samples_leaf,
        "random_state": settings.seed,
    }
    if model == "decision_tree":
        estimator = DecisionTreeClassifier(**options)
    elif model == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=settings.n_estimators,
            n_jobs=1,
            **options,
        )
    else:
        estimator = GradientBoostingClassifier(
            n_estimators=settings.n_estimators,
            learning_rate=0.05,
            **options,
        )
    estimator.fit(train, target)
    return estimator.predict_proba(test)[:, 1]


def _calibrate(scores: np.ndarray, actual: pd.Series) -> np.ndarray:
    """Fit a sigmoid to held-out log-odds and apply it to later dates.

    Args:
        scores: Float64 raw probabilities [calibration days + test days].
        actual: Binary calibration outcomes [calibration days] in the same order.

    Returns:
        Float64 recalibrated probabilities [test days].
    """
    from sklearn.linear_model import LogisticRegression

    cut = len(actual)
    if actual.nunique() == 1:
        return np.full(len(scores) - cut, float(actual.iloc[0]))

    # Clip only for the logit transform. Raw forecast scores remain unchanged.
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    sigmoid = LogisticRegression(C=1.0).fit(logits[:cut], actual)
    return sigmoid.predict_proba(logits[cut:])[:, 1]


@dataclass(frozen=True)
class _Fold:
    """Matched train/test frames [days, features + labels] for a single split."""

    train: pd.DataFrame
    test: pd.DataFrame
    settings: TreeSettings


    def _forecast(self, model: TreeModel, features: list[str]) -> np.ndarray:
        """Return probabilities [test days] for one model and feature subset."""
        return _fit_tree(
            self.train[features],
            self.train["y_true"],
            self.test[features],
            model,
            self.settings,
        )


    def _calibration(self) -> tuple[dict[str, np.ndarray], dict]:
        """Purge a second boundary before fitting a reduced model and its calibrator.

        Returns:
            Paired float64 forecasts [test days] and internal split metadata.
            The calibration labels never participate in fitting the reduced tree.
        """
        calibration = self.train.tail(self.settings.calibration_size)
        fit = self.train.loc[self.train["label_date"] < calibration.index[0]]
        if len(fit) < MIN_TRAIN:
            raise ValueError(f"校准前可用训练标签有 {len(fit)} 个，至少需要 {MIN_TRAIN}")

        combined = pd.concat([calibration[FEATURES], self.test[FEATURES]])
        raw = _fit_tree(
            fit[FEATURES],
            fit["y_true"],
            combined,
            self.settings.model,
            self.settings,
        )
        forecasts = {
            "full": self._forecast(self.settings.model, FEATURES),
            "raw": raw[len(calibration):],
            "calibrated": _calibrate(raw, calibration["y_true"]),
        }
        boundary = {
            "fit_label_end": fit["label_date"].max(),
            "calibration_start": calibration.index[0],
            "calibration_label_end": calibration["label_date"].max(),
            "n_fit": len(fit),
            "n_calibration": len(calibration),
            "calibration_classes": calibration["y_true"].nunique(),
        }
        return forecasts, boundary


    def forecasts(self) -> tuple[dict[str, np.ndarray], dict]:
        """Run each prespecified variant, preserving the full model as a control.

        Returns:
            Per-variant float64 predictions [test days] and optional calibration
            boundaries. Ablations refit the model after removing each feature group.
        """
        if self.settings.kind == "calibration":
            return self._calibration()
        if self.settings.kind == "comparison":
            forecasts = {}
            for name in self.settings.models:
                if name == "logistic":
                    forecasts[name] = _probabilities(
                        self.train[FEATURES],
                        self.train["y_true"],
                        self.test[FEATURES],
                    )
                else:
                    forecasts[name] = self._forecast(name, FEATURES)
            return forecasts, {}

        model = self.settings.model
        forecasts = {"full": self._forecast(model, FEATURES)}
        for group, excluded in FEATURE_GROUPS.items():
            retained = [column for column in FEATURES if column not in excluded]
            forecasts[f"without_{group}"] = self._forecast(model, retained)
        return forecasts, {}


    def evaluate(self, number: int) -> tuple[list[pd.DataFrame], list[dict]]:
        """Attach auditable dates, labels and per-fold scores to the forecasts.

        Args:
            number: One-based fold number.

        Returns:
            Predictions [test days, fields] and score records, one per variant.
        """
        predictions = []
        scores = []
        forecasts, boundary = self.forecasts()
        frequency = float(self.train["y_true"].mean())
        for model, probability in forecasts.items():
            rows = self.test[["label_date", "y_true"]].assign(
                model=model,
                fold=number,
                proba_up=probability,
                baseline_proba=frequency,
                baseline_pred=int(frequency >= 0.5),
            )
            predictions.append(rows.reset_index())
            scores.append({
                "model": model,
                "fold": number,
                "train_end_date": self.train.index[-1],
                "train_label_end": self.train["label_date"].max(),
                "test_start_date": self.test.index[0],
                "test_end_date": self.test.index[-1],
                "n_train": len(self.train),
                "n_test": len(self.test),
                **boundary,
                **_scores(rows.drop(columns="fold")),
            })
        return predictions, scores


def _scores(rows: pd.DataFrame) -> dict[str, float | int | None]:
    """Combine classification, squared probability loss and training-rate controls.

    Args:
        rows: Single model's aligned forecasts [test days, fields].

    Returns:
        Pooled scores and, when fold is supplied, equally weighted fold statistics.
    """
    return {
        **evaluate_predictions(rows),
        "brier": float((rows["proba_up"] - rows["y_true"]).pow(2).mean()),
        "baseline_brier": float((rows["baseline_proba"] - rows["y_true"]).pow(2).mean()),
    }


def _reliability(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize nonempty probability deciles, assigning p=1 to the highest bin.

    Args:
        rows: Stacked forecasts [test days × models, fields].

    Returns:
        Bin counts and predicted versus realized event rates [occupied bins, fields].
        Bins are left-closed with the upper endpoint included only at one.
    """
    bins = (rows["proba_up"] * 10).astype(int).clip(upper=9)
    summary = rows.groupby(["model", bins.rename("bin")]).agg(
        count=("date", "size"),
        mean_probability=("proba_up", "mean"),
        up_rate=("y_true", "mean"),
    ).reset_index()
    summary["lower"] = summary["bin"] / 10
    summary["upper"] = (summary["bin"] + 1) / 10
    return summary


def _summarize(
    predictions: pd.DataFrame,
    folds: pd.DataFrame,
    kind: StudyKind,
) -> dict[str, pd.DataFrame]:
    """Reduce aligned out-of-sample paths to model and experiment-level summaries.

    Args:
        predictions: Dated rows [test days × models, fields].
        folds: Per-model fold details [folds × models, fields].
        kind: Study design, controlling supplementary comparisons.

    Returns:
        Named tables including scores [models, fields] and metrics [1, fields].
    """
    scores = pd.DataFrame.from_records([
        {"model": model, **_scores(rows)}
        for model, rows in predictions.groupby("model", sort=False)
    ]).set_index("model")
    metrics = {
        "n_samples": predictions["date"].nunique(),
        "n_folds": int(scores.iloc[0]["n_folds"]),
        "baseline_accuracy": scores.iloc[0]["baseline_accuracy"],
        "baseline_brier": scores.iloc[0]["baseline_brier"],
    }
    tables = {"tree_predictions": predictions, "tree_folds": folds}
    columns = ["auc", "fold_mean_auc", "accuracy", "brier"]
    if kind == "calibration":
        reliability = _reliability(predictions)
        tables["calibration_bins"] = reliability
        gap = (reliability["mean_probability"] - reliability["up_rate"]).abs()
        weighted = gap * reliability["count"]
        scores["ece"] = weighted.groupby(reliability["model"]).sum() / metrics["n_samples"]
        columns.append("ece")
    if kind == "ablation":
        losses = folds.pivot(index="fold", columns="model", values="brier")
        scores["delta_brier"] = scores["brier"] - scores.at["full", "brier"]
        scores["worse_folds"] = losses.gt(losses["full"], axis=0).sum()
        columns.extend(["delta_brier", "worse_folds"])

    for name in scores.index:
        for column in columns:
            metrics[f"{name}_{column}"] = scores.at[name, column]
    tables["tree_scores"] = scores.reset_index()
    tables["metrics"] = pd.DataFrame([metrics])
    return tables


def tree_study(
    prices: pd.DataFrame,
    start: str,
    end: str,
    settings: TreeSettings,
) -> dict[str, pd.DataFrame]:
    """Forecast a single stock's direction on label-purged expanding time folds.

    Args:
        prices: Ordered daily quotes [sessions, fields] with adjusted close, volume,
            tradability and optional warmup days.
        start: First permissible test signal, YYYY-MM-DD.
        end: Inclusive cutoff for both signals and outcomes, YYYY-MM-DD.
        settings: Model settings and analysis to run on all prespecified folds.

    Returns:
        Model summaries, fold boundaries, dated out-of-sample predictions and
        optional reliability bins. No latest unlabeled forecast enters scoring.
    """
    history = price_history(prices, start, end)
    features = price_volume_features(history)
    # Advance on the complete session calendar before removing unusable signal days.
    future = history["adj_close"].shift(-settings.horizon)
    features["label_date"] = history.index.to_series().shift(-settings.horizon)
    features["y_true"] = future.gt(history["adj_close"]).astype(int)
    observations = features.loc[history["tradable"]].dropna()
    min_train = MIN_TRAIN
    if settings.kind == "calibration":
        min_train += settings.calibration_size + settings.horizon
    splits = purged_folds(
        observations["label_date"],
        start,
        min_train=min_train,
        min_test=MIN_TEST,
        max_folds=MAX_FOLDS,
    )
    predictions: list[pd.DataFrame] = []
    scores: list[dict] = []
    for number, (train_days, test_days) in enumerate(splits, start=1):
        fold = _Fold(observations.loc[train_days], observations.loc[test_days], settings)
        rows, details = fold.evaluate(number)
        predictions.extend(rows)
        scores.extend(details)
    return _summarize(
        pd.concat(predictions, ignore_index=True),
        pd.DataFrame(scores),
        settings.kind,
    )
