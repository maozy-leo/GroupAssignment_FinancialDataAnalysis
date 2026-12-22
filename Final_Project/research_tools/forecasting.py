"""Expanding-window prediction and independent scoring of stored forecasts."""

import pandas as pd
from pydantic import Field

from financial_core.prediction import evaluate_predictions, predict
from financial_core.visualization import plot_series

from .datasets import Reference, Selection, select
from .registry import Experiment, RESEARCH_REGISTRY, require_samples


class Predictor(Selection):
    """Forecast horizon in exchange sessions."""

    horizon: int = Field(default=5, ge=1, le=30)


@RESEARCH_REGISTRY.register(
    "machine_learning",
    ("metrics", "folds", "predictions", "latest", "prediction_plot"),
    requires=("prices", "volume"),
)
def train_predictor(params: Predictor, call: Experiment) -> str:
    """训练单股票量价逻辑回归，按扩张窗口生成样本外预测和最新估计。

    Args:
        params: One-symbol sample and forward trading horizon.
        call: Experiment receiving label-purged folds and predictions.

    Returns:
        Description of training and validation.
    """
    sample = select(params, call, 300)
    if sample.prices["symbol"].nunique() != 1:
        raise ValueError("train_predictor 仅支持单只股票")
    tables = predict(
        sample.prices,
        sample.start,
        sample.end,
        horizon=params.horizon,
    )
    call.collect(tables)
    rows = tables["predictions"]
    actual = rows["y_true"]
    tracking = pd.DataFrame({
        "date": rows["label_date"],
        "logistic": rows["proba_up"].ge(0.5).eq(actual).expanding().mean(),
        "training_majority": rows["baseline_pred"].eq(actual).expanding().mean(),
    })
    call.images["prediction_plot"] = plot_series(
        tracking,
        ["logistic", "training_majority"],
        f"{params.horizon}-session forecast  |  Cumulative out-of-sample accuracy",
    )
    call.warnings.append(
        "auc 对全部样本外预测合并排序，fold_mean_auc 为有效折的等权均值。"
        "训练标签严格早于各折首次预测日。各期限的末端可评分日期不同，"
        "多日标签可重叠，不应按独立观测推断显著性。最新估计未参与评分。"
    )
    return f"已训练 {params.horizon} 日涨跌预测模型并逐折评估"


@RESEARCH_REGISTRY.register("machine_learning", ("metrics",), requires=("predictions",))
def evaluate_predictor(params: Reference, call: Experiment) -> str:
    """重新读取样本外预测，核算 AUC、F1、准确率和多数类基准。

    Args:
        params: Reference to out-of-sample predictions.
        call: Scoped read permissions and resulting metrics.

    Returns:
        Description of verification.
    """
    columns = {"date", "y_true", "baseline_pred", "proba_up"}
    rows = call.read(params.artifact_id, columns)
    require_samples(len(rows), 1, "样本外预测")
    if rows["date"].duplicated().any() or rows[list(columns)].isna().any().any():
        raise ValueError("预测不能缺失或包含重复日期")
    if not rows[["y_true", "baseline_pred"]].isin([0, 1]).all().all():
        raise ValueError("标签和基准预测必须为 0 或 1")
    if not rows["proba_up"].between(0, 1).all():
        raise ValueError("proba_up 应在 [0, 1] 内")
    call.metrics.update(evaluate_predictions(rows))
    call.metrics["n_samples"] = len(rows)
    call.tables["metrics"] = pd.DataFrame([call.metrics])
    return "已从样本外明细重新计算模型表现"
