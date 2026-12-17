"""Registered model comparisons, feature ablations and calibration studies."""

from pydantic import Field

from financial_core.tree_models import (
    CLASSIFIERS,
    Classifier,
    StudyKind,
    TreeModel,
    TreeSettings,
    tree_study,
)
from financial_core.visualization import plot_series

from .datasets import Selection, select
from .registry import Experiment, RESEARCH_REGISTRY


OUTPUTS = ("metrics", "tree_scores", "tree_folds", "tree_predictions", "tree_plot")


class TreeSample(Selection):
    """Common training settings for one-symbol expanding-window studies."""

    horizon: int = Field(default=5, ge=1, le=30)
    max_depth: int = Field(default=3, ge=1, le=12)
    min_samples_leaf: int = Field(default=20, ge=1, le=100)
    n_estimators: int = Field(default=80, ge=1, le=300)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class TreeComparison(TreeSample):
    """Use all four classifiers by default, or compare a specified subset."""

    models: list[Classifier] = Field(
        default=list(CLASSIFIERS),
        min_length=1,
        max_length=len(CLASSIFIERS),
        description="按指定分类器训练，默认三种树模型及逻辑回归",
    )


class TreeExperiment(TreeSample):
    """Select the tree family to retrain under alternative specifications."""

    model: TreeModel = "random_forest"


class TreeCalibration(TreeExperiment):
    """Hold out the latest matured training observations for probability calibration."""

    calibration_size: int = Field(
        default=100,
        ge=30,
        le=500,
        description="每折训练段末端保留的独立校准样本数",
    )


def _run(params: TreeSample, call: Experiment, kind: StudyKind) -> None:
    """Publish one study and the trajectory of its cumulative Brier scores.

    Args:
        params: Frozen single-symbol scope and model settings.
        call: Scoped storage receiving model metrics, detailed tables and a PNG.
        kind: Method registered by the calling handler.

    Returns:
        None. All results are materialized together by the registry.
    """
    sample = select(params, call, 300)
    if sample.prices["symbol"].nunique() != 1:
        raise ValueError("树模型预测需要单只股票，请指定一个标的")
    options = params.model_dump(exclude=set(Selection.model_fields))
    if isinstance(params, TreeComparison):
        options["models"] = tuple(params.models)
    settings = TreeSettings(kind=kind, **options)
    tables = tree_study(
        sample.prices,
        sample.start,
        sample.end,
        settings,
    )
    call.collect(tables)
    rows = tables["tree_predictions"]
    unique = rows.drop_duplicates("label_date").set_index("label_date")
    forecasts = rows.pivot(index="label_date", columns="model", values="proba_up")
    forecasts["training_rate"] = unique["baseline_proba"]
    loss = forecasts.sub(unique["y_true"], axis=0).pow(2).expanding().mean()
    call.images["tree_plot"] = plot_series(
        loss.rename_axis("date").reset_index(),
        list(loss.columns),
        f"{params.horizon}-session {kind}  |  Cumulative Brier score (lower is better)",
    )
    call.provenance["methodology"] = (
        "按时间扩张训练窗，训练标签严格早于测试折首日。"
        "1/5/20 日收益、20 日均线偏离、20 日波动率和量比预测复权收盘价是否上涨。"
        "baseline_brier 使用各折训练上涨频率，baseline_accuracy 使用训练多数类。"
        "Brier 越低越好，AUC 另列逐折均值。"
    )
    call.warnings.append(
        "仅在有完整特征、可交易且标签已到期的信号日评分。多日标签可重叠，"
        "合并 AUC 会跨折排序。比较结果未计交易成本，不能作独立样本推断或交易收益。"
    )


@RESEARCH_REGISTRY.register(
    "machine_learning",
    OUTPUTS,
    requires=("prices", "volume"),
    capabilities=("decision_tree", "random_forest", "gbdt", "walk_forward_classification"),
)
def compare_tree_models(params: TreeComparison, call: Experiment) -> str:
    """同折比较单股决策树、随机森林、GBDT 和逻辑回归的样本外 AUC、准确率与 Brier。

    Args:
        params: Single-stock sample and common tree hyperparameters.
        call: Scoped experiment receiving forecasts and paired scores.

    Returns:
        Description of the requested models and historical controls.
    """
    _run(params, call, "comparison")
    names = "、".join(params.models)
    return f"已用相同时间折比较 {params.horizon} 日方向的 {names} 与训练期上涨频率基准"


@RESEARCH_REGISTRY.register(
    "machine_learning",
    OUTPUTS,
    requires=("prices", "volume"),
    capabilities=("grouped_ablation", "feature_importance"),
)
def tree_feature_ablation(params: TreeExperiment, call: Experiment) -> str:
    """单股树模型依次去掉趋势、波动率、成交量特征组并重训，比较样本外 Brier 与 AUC。

    Args:
        params: Single-symbol sample, classifier and hyperparameters.
        call: Scoped evidence including fold-level ablations.

    Returns:
        Interpretation of the signed change in probability loss.
    """
    _run(params, call, "ablation")
    call.warnings.append("分组消融反映给定其他特征和模型后的预测增量，相关特征可以相互替代。")
    return (
        f"{params.model} 预测 {params.horizon} 日方向，delta_brier 为消融减完整模型，"
        "正值表示删除后变差，worse_folds 为删除后 Brier 上升的折数"
    )


@RESEARCH_REGISTRY.register(
    "machine_learning",
    (*OUTPUTS, "calibration_bins"),
    requires=("prices", "volume"),
    capabilities=("probability_calibration", "reliability", "brier_score"),
)
def tree_probability_calibration(params: TreeCalibration, call: Experiment) -> str:
    """单股树模型在独立时间段做 sigmoid 概率校准，对照全量训练和未校准结果，评估 Brier 与 ECE。

    Args:
        params: Model, horizon and number of matured labels reserved per fold.
        call: Scoped experiment receiving raw and calibrated forecasts and bins.

    Returns:
        Description of the calibration and both controls.
    """
    _run(params, call, "calibration")
    folds = call.tables["tree_folds"]
    if folds["calibration_classes"].eq(1).any():
        call.warnings.append("存在单类别校准段，该折校准预测回退为校准段的上涨频率。")
    call.provenance["methodology"] += (
        "每折在训练集末尾留出指定数量的校准样本，基础模型标签严格早于校准起点，"
        "基于原始预测的 logit 拟合 L2 逻辑回归。ECE 使用十个等宽概率区间。"
    )
    call.warnings.append("校准分箱误差受分箱及样本数影响，校准段也会占用基础模型的训练样本。")
    return (
        f"{params.model} 预测 {params.horizon} 日方向，full 用全部训练标签，"
        "raw 和 calibrated 共用缩短训练集的模型，后者另作 sigmoid 校准"
    )
