"""Evidence checks and Markdown reports over bounded research summaries."""

from __future__ import annotations

import math
import re
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from financial_core.prediction import MAX_FOLDS, MIN_TEST, MIN_TRAIN
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .design import Scope
from .model import Model
from .report_tables import comparison_overview, render_sections
from .validation import (
    check_allocation,
    check_did,
    check_event,
    check_factors,
    check_forecast_labels,
    check_prediction,
    check_prediction_splits,
)


class ReviewDecision(StrictModel):
    """Extra experiments may only strengthen the original design, never tune it."""

    note: str = Field(min_length=1, max_length=500)
    approved: bool
    supplement: Literal["costs", "sensitivity", "risk"] | None = None


class Commentary(StrictModel):
    """Optional qualitative explanation. All figures come from stored evidence."""

    text: str = Field(min_length=1, max_length=1200)


def _method_details(result: dict) -> dict:
    """Expose actual signal settings, observation dates and data quality to the reviewer.

    Args:
        result: Serialized successful tool result.

    Returns:
        Bounded provenance without table contents, artifacts or execution logs.
    """
    source = result["provenance"]
    parameters = {
        key: value for key, value in source.get("parameters", {}).items()
        if value is not None and key not in {"dataset_id", "artifact_id"}
    }
    # Shared L2 schemas have defaults for both signals. Keep only active windows.
    if "strategies" in parameters:
        parameters["strategies"] = [dict(spec) for spec in parameters["strategies"]]
    for spec in parameters.get("strategies", [parameters]):
        if "strategy" not in spec:
            continue
        keys = {
            "moving_average_cross": ("fast", "slow"),
            "momentum": ("lookback",),
            "buy_and_hold": (),
        }[spec["strategy"]]
        spec["parameters"] = {key: spec["parameters"][key] for key in keys}
    fields = (
        "dataset_id", "evaluation_start", "evaluation_end", "common_start", "common_end",
        "common_days", "strategy_label", "missing_by_column", "portfolio_weights",
        "tests_passed", "assertions_run", "csv_rows", "horizon",
        "train_start", "train_end", "oos_start", "oos_end", "return_basis", "rebalance",
    )
    details = {"parameters": parameters, **{key: source[key] for key in fields if key in source}}
    if result["tool"] == "train_predictor":
        parameters.update(
            model="量价逻辑回归",
            min_train=MIN_TRAIN,
            min_test=MIN_TEST,
            max_folds=MAX_FOLDS,
        )
    if result["tool"] == "evaluate_allocation":
        for field in ("evaluation_start", "evaluation_end", "common_start", "common_end", "common_days"):
            details.pop(field, None)
        details["performance_sample"] = "只在 oos_start 至 oos_end 计算毛收益和风险，训练期不参与"
    return details


def summaries(tasks: list[dict]) -> list[dict]:
    """Build model context without materializing any of the underlying tables.

    Args:
        tasks: Recorded DAG nodes for this exchange.

    Returns:
        Goals, method settings, observation scope, summary measurements and warnings.
    """
    return [
        {
            "goal": task["goal"],
            "industry": task.get("industry"),
            "task_id": item["task_id"],
            "tool": item["tool"],
            "summary": item["summary"],
            **_method_details(item),
            "metrics": item["metrics"],
            "warnings": item["warnings"],
        }
        for task in tasks for item in task["results"] if item["status"] == "success"
    ]


def _check_ledger(frame: pd.DataFrame, metrics: dict) -> None:
    """Recompute daily NAV, drawdown and dates independently of the backtest.

    Args:
        frame: Ordered daily ledger [sessions, fields].
        metrics: Tool's reported scalar measurements.

    Returns:
        None. Any inconsistency blocks publication.
    """
    if frame.empty or not frame["date"].is_monotonic_increasing or frame["date"].duplicated().any():
        raise ValueError("净值日期为空、乱序或重复")
    column = "daily_return"
    if "strategy_return" in frame:
        column = "strategy_return"
        if not (frame["signal_date"] < frame["date"]).all() or (frame["cost"] < 0).any():
            raise ValueError("信号时序或交易成本不合法")
    wealth = np.cumprod(1 + frame[column].to_numpy(dtype=float))
    losses = wealth / np.maximum.accumulate(np.maximum(wealth, 1)) - 1
    if not np.allclose(wealth, frame["equity"]) or not np.allclose(losses, frame["drawdown"]):
        raise ValueError("独立复算的逐日净值或回撤与账本不一致")
    for field, expected in (("total_return", wealth[-1] - 1), ("max_drawdown", losses.min())):
        if not math.isclose(metrics[field], expected, abs_tol=1e-9):
            raise ValueError(f"{field} 与账本复算结果不符")


def _check_trades(trades: pd.DataFrame, result: dict, ledger: pd.DataFrame) -> None:
    """Recompute turnover and directional costs from the per-security executions.

    Args:
        trades: Actual orders [nonzero stock-day transactions, fields].
        result: Serialized backtest settings and aggregate metrics.
        ledger: Daily account with costs, turnover and sample labels [sessions, fields].

    Returns:
        None. A discrepancy blocks approval.
    """
    parameters = result["provenance"]["parameters"]
    settings = parameters["execution"]
    changes = trades["delta"]
    turnover = changes.abs().sum()
    costs = changes.abs() * (settings["commission"] + settings["slippage"])
    costs += (-changes).clip(lower=0) * settings["sell_tax"]
    metrics = result["metrics"]
    if len(changes) != metrics["n_trades"] or changes.eq(0).any():
        raise ValueError("成交明细笔数与汇总不符")
    if not math.isclose(turnover, metrics["turnover_total"], abs_tol=1e-10):
        raise ValueError("逐笔权重变化与累计换手不符")
    if not np.allclose(costs, trades["cost"]) or not math.isclose(
        costs.sum(), metrics["cost_total"], abs_tol=1e-10
    ):
        raise ValueError("逐笔费用复算与回测不符")

    dates = pd.DatetimeIndex(ledger["date"])
    if not trades["date"].isin(dates).all():
        raise ValueError("成交日期超出回测区间")
    daily = pd.DataFrame({"cost": costs, "turnover": changes.abs()})
    totals = daily.groupby(trades["date"]).sum().reindex(dates, fill_value=0)
    for field, label in (("cost", "费用"), ("turnover", "换手")):
        if not np.allclose(
            totals[field],
            ledger[field],
            rtol=1e-9,
            atol=1e-10,
        ):
            raise ValueError(f"逐日{label}与成交明细不符")

    split = parameters.get("oos_start")
    cutoff = pd.Timestamp(split) if split else dates[round(len(dates) * 0.7)]
    expected = np.where(dates < cutoff, "IS", "OOS")
    if cutoff not in dates or cutoff <= dates[0] or not ledger["segment"].eq(expected).all():
        raise ValueError("样本分段与回测设置不一致")


def _check_baselines(tasks: list[dict]) -> bool:
    """Reconcile strategies across standalone, comparison and unit-cost calls.

    Args:
        tasks: All completed rounds, potentially covering several industries.

    Returns:
        Whether any matching pair of independent summaries was verified.
    """
    baselines: dict[tuple, tuple[float, float]] = {}
    matched = False
    for task in tasks:
        for item in task["results"]:
            source = item["provenance"]
            inputs = source.get("parameters", {})
            if "execution" not in inputs:
                continue
            key = (
                source["dataset_id"],
                source["evaluation_start"],
                source["evaluation_end"],
                tuple(sorted(inputs["execution"].items())),
            )
            metrics = item["metrics"]
            if item["tool"] == "compare_strategies":
                prefixes = {
                    name.removesuffix("_total_return"): name.removesuffix("total_return")
                    for name in metrics if name.endswith("_total_return")
                }
            elif item["tool"] in {"backtest_strategy", "evaluate_strategy"}:
                prefixes = {source["strategy_label"]: ""}
            elif item["tool"] in {"transaction_cost_test", "stress_test"}:
                if "cost_1.0x_total_return" not in metrics:
                    continue
                prefixes = {source["strategy_label"]: "cost_1.0x_"}
            else:
                continue
            for label, prefix in prefixes.items():
                pair = (metrics[f"{prefix}total_return"], metrics[f"{prefix}max_drawdown"])
                identity = (*key, label)
                if identity in baselines:
                    if not np.allclose(
                        baselines[identity],
                        pair,
                        rtol=1e-9,
                        atol=1e-12,
                    ):
                        raise ValueError(f"{label} 同样本、同费用下的收益或回撤跨任务不一致")
                    matched = True
                baselines[identity] = pair
    return matched


class ReviewerAgent:
    """Hard numerical checks precede optional method and source review."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def review(
        self,
        question: str,
        reply: dict,
        context: ArtifactContext,
        prior: dict | None = None,
    ) -> ReviewDecision:
        """Inspect stored evidence and request a bounded, independent supplement.

        Args:
            question: Research question.
            reply: Current exchange with all rounds.
            context: Grant for exactly these published artifacts.
            prior: Preceding study selected for a follow-up, if any.

        Returns:
            Approval, rejection or a new methodological objective.
        """
        scripts = {}
        for ref in reply["artifacts"]:
            context.read_file(ref["id"])
        checks = ["已校验全部产物的 SHA-256 摘要"]
        for task in reply["tasks"]:
            for result in task["results"]:
                refs = {ref["type"]: ref["id"] for ref in result["artifacts"]}
                metrics = result["metrics"]
                method = result["tool"]
                if method == "evaluate_allocation":
                    checks.append(check_allocation(result, refs, context))
                if method == "estimate_did" and "did_panel" in refs:
                    checks.append(check_did(result, refs, context))
                if method == "compare_factors" and result["provenance"]["parameters"].get("horizons"):
                    checks.append(check_factors(result, refs, context))
                if method in {"event_study", "train_predictor"}:
                    spec = result["provenance"]
                    parameters = spec["parameters"]
                    tables = {
                        ref["type"]: context.read_table(ref["id"])
                        for ref in result["artifacts"] if ref["format"] == "parquet"
                    }
                    if method == "train_predictor":
                        prices = context.read_table(spec["dataset_id"])
                        scope = Scope(
                            start=spec["evaluation_start"],
                            end=spec["evaluation_end"],
                            universe=[prices["symbol"].iat[0]],
                            horizon=parameters["horizon"],
                        )
                        checks.append(check_prediction(scope, prices, tables))
                    else:
                        scope = Scope(
                            direction=parameters["direction"],
                            start=parameters["start"],
                            end=parameters["end"],
                            window=parameters["window"],
                        )
                        checks.append(check_event(scope, tables))
                if "equity_curve" in refs and "total_return" in metrics:
                    ledger = context.read_table(refs["equity_curve"])
                    _check_ledger(ledger, metrics)
                    checks.append("已复算逐日净值与最大回撤")
                    if "strategy_return" in ledger:
                        _check_trades(context.read_table(refs["trades"]), result, ledger)
                        checks.append("已核对信号时序、样本分段及逐笔成交，并按日复算换手和费用")
                if "comparison" in refs and "comparison_equity" in refs:
                    table = context.read_table(refs["comparison"])
                    curves = context.read_table(refs["comparison_equity"])
                    for row in table.itertuples():
                        curve = curves[row.variant]
                        drawdown = curve / curve.cummax().clip(lower=1) - 1
                        for field, observed in (
                            ("total_return", curve.iloc[-1] - 1),
                            ("max_drawdown", drawdown.min()),
                        ):
                            key = f"{row.variant}_{field}"
                            if not np.isclose(observed, getattr(row, field)) or (
                                key in metrics and not np.isclose(observed, metrics[key])
                            ):
                                raise ValueError(f"比较组净值与 {key} 不符")
                    checks.append("已逐组核对期末净值、累计收益与最大回撤")
                if method == "execute_python":
                    source = result["provenance"]
                    if not source["tests_passed"]:
                        raise ValueError("自定义算法缺少有效测试")
                    if task.get("custom_predictor"):
                        if not {"folds", "predictions"}.issubset(refs):
                            raise ValueError("自定义预测缺少训练折或样本外预测明细")
                        scope = Scope.model_validate(reply["design"]["scope"])
                        source["parameters"] = {
                            "requested_predictor": task["custom_predictor"],
                            "horizons": scope.horizons or [scope.horizon],
                            "start": scope.start,
                            "end": scope.end,
                        }
                        prices = context.read_table(source["dataset_id"])
                        folds, _ = context.read_file(refs["folds"])
                        predictions, _ = context.read_file(refs["predictions"])
                        check_prediction_splits(scope, prices, folds)
                        checks.append("已按交易日历复核每折训练标签均严格早于该折首个测试日")
                        checks.append(check_forecast_labels(scope, prices, predictions))
                    # Failed revisions remain downloadable, but only review the pair executed.
                    program_refs = {
                        ref["type"]: ref["id"] for ref in result["artifacts"]
                        if ref["format"] == "py"
                    }
                    for role in ("study", "checks"):
                        name = f"{role}_{source['attempts']}"
                        raw, _ = context.read_file(program_refs[name])
                        scripts[f"{result['task_id']}/{name}"] = raw.decode()
                    checks.append(f"Docker 隔离测试通过，实际执行 {source['assertions_run']} 条断言")
                    for name, rows in source["csv_rows"].items():
                        checks.append(f"已校验 {name} 的字段数量和格式，共 {rows} 条数据")
        if _check_baselines(reply["tasks"]):
            checks.append("同一行情快照和执行配置下，各策略基准档的收益及最大回撤跨任务一致")
        reply["review"].extend(
            note for note in dict.fromkeys(checks) if note not in reply["review"]
        )
        completed = {node["objective"] for node in reply["tasks"]}
        available = set()
        if completed.intersection({"comparison", "backtest", "robustness"}):
            available = {"costs", "sensitivity", "risk"} - completed
        prior_methods = []
        if prior and any(task.get("custom_predictor") for task in reply["tasks"]):
            prior_methods = [
                _method_details(item) for task in prior["tasks"] for item in task["results"]
                if item["tool"] in {"train_predictor", "execute_python"}
            ]
        decision = self.model.decide(
            "Reviewer",
            "审查研究方法、代码时序、测试有效性与证据是否覆盖问题。禁止调整参数追逐收益。"
            "自定义方法的 parameters 为请求约束，实际实现与超参数需核对 scripts 中归档的运行源码。"
            "换模时对照 prior_methods 检查保留条件，区分训练折标签截止日与事后评分截止日。"
            "仅在原问题缺少必要检验时从 allowed_supplements 中选一项，其他情况 supplement 为 null。"
            "costs 只衡量信号交易策略的费用，risk 是股票池等权风险测算，不能代替统计推断。"
            "不通过时说明真实缺陷。区分方法局限和执行错误，不要把额外研究建议作为必做项。"
            "给出简洁审查意见。",
            {
                "question": question,
                "evidence": summaries(reply["tasks"]),
                "scripts": scripts,
                "prior_reviews": reply["review"],
                "prior_methods": prior_methods,
                "allowed_supplements": sorted(available),
            },
            ReviewDecision,
        )
        if decision:
            if decision.supplement and decision.supplement not in available:
                return ReviewDecision(approved=False, note="补充实验不适用于当前方法，" + decision.note[:460])
            return decision
        if scripts:
            return ReviewDecision(approved=False, note="自定义代码尚未通过独立方法审查，保留实验文件。")
        if "backtest" in completed and "costs" not in completed and re.search("摩擦|成本翻倍", question):
            return ReviewDecision(approved=False, note="需补充交易成本压力检验", supplement="costs")
        return ReviewDecision(approved=True, note="已核对本轮研究任务和结果引用。")


class ReportAgent:
    """Write the numerical report locally and keep optional interpretation separate."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def combine(self, question: str, studies: dict[int, dict]) -> str:
        """Assemble a source-bound final report from this thread's checked studies.

        Args:
            question: User's instructions for synthesizing existing results.
            studies: Reviewed exchanges keyed by one-based study number.

        Returns:
            Markdown with comparable metrics, source IDs and separate experiment details.
        """
        evidence = {number: summaries(study["tasks"]) for number, study in studies.items()}
        overview = comparison_overview(evidence)
        # Keep inference bounded while the local tables retain all source evidence.
        context = {
            "question": question,
            "comparison": "\n".join(overview)[:8000],
            "studies": [
                {
                    "number": number,
                    "question": study.get("question", "")[:1000],
                    "scope": study["design"]["scope"],
                    "evidence": [
                        item for item in evidence[number]
                        if item["tool"] not in {"prepare_dataset", "inspect_dataset"}
                    ][:8],
                }
                for number, study in list(studies.items())[:6]
            ],
        }
        interpretation = self.model.decide(
            "Report",
            "综合已通过审查的研究，用中文写一段简短的结论摘要，回应问题，指出结果差异、"
            "稳健性和局限。严格按各研究的实际条件解释，区分样本内外和毛收益、费后收益。"
            "只作定性比较，限一百五十个汉字以内。用中文概述。不使用阿拉伯数字、"
            "证券代码、英文缩写、链接或交易建议。等权不保证风险均匀，不能把模拟干预解释为因果关系。",
            context,
            Commentary,
        )
        lines = ["## 最终研究报告", "", f"本对话共引用 **{len(studies)} 次**已审查的研究。", ""]
        if interpretation:
            # F1 is a metric name. Keep independent qualitative sentences when
            # another sentence contains a number that has not been verified.
            sentences = re.split(r"(?<=[。！？])", interpretation.text.strip())
            safe = [
                part.strip() for part in sentences
                if not re.search(r"[0-9<>\[\]]|https?://", part.replace("F1", ""))
            ]
            if any(safe):
                lines.extend(["".join(safe), ""])
        lines.extend(overview)
        warnings = {}
        for number, study in studies.items():
            scope = Scope.model_validate(study["design"]["scope"])
            lines.extend([f"## 研究 {number} · `{study['run_id'][:8]}`", ""])
            if prompt := study.get("question"):
                escaped = re.sub(r"([\\`*_{}\[\]()<>#!|$])", r"\\\1", " ".join(prompt.split()))
                lines.extend([f"> {escaped}", ""])
            lines.extend(self._results(scope, study, evidence[number]))
            for item in evidence[number]:
                for warning in item["warnings"]:
                    warnings.setdefault(warning, []).append(number)
        if warnings:
            lines.extend(["### 口径与局限", ""])
            for note, sources in warnings.items():
                labels = "、".join(map(str, dict.fromkeys(sources)))
                lines.append(f"- 研究 {labels}　{note}")
        lines.extend(["", "所有表格均取自本对话已审查的实验。不同样本、区间和交易假设的结果应分别解读。"])
        return "\n".join(lines)


    def write(self, question: str, scope: Scope, reply: dict) -> str:
        """Render only reviewed evidence from the current study.

        Args:
            question: Current user request.
            scope: Shared assumptions.
            reply: Reviewed exchange.

        Returns:
            Markdown with metrics, methodology, warnings and evidence identifiers.
        """
        evidence = summaries(reply["tasks"])
        commentary = self.model.decide(
            "Report",
            "仅写两句简洁中文，解释定性结论和局限。表格会另列数字，不要复述。"
            "禁止使用任何阿拉伯数字、日期、证券代码、百分号、链接或买卖建议。"
            "仅描述本次证据和审查意见明确支持的方法与结果。"
            "不要推断未提供的历史研究内容，也不要为其他实验补充假设。",
            {"question": question, "evidence": evidence, "review": reply["review"]},
            Commentary,
        )
        lines = ["## 研究结果", ""]
        if commentary and not re.search(r"[0-9<>\[\]]", commentary.text):
            lines.extend([commentary.text, ""])
        lines.extend(self._results(scope, reply, evidence))
        warnings = dict.fromkeys(note for item in evidence for note in item["warnings"])
        if warnings:
            lines.extend(["### 口径与局限", ""])
            for note in warnings:
                note = note.replace("ic_nw_t", "IC 均值 t 值").replace("spread", "高低组收益差")
                lines.append(f"- {note}")
        lines.extend(["", "结论仅适用于本次样本和模型假设。历史结果不能保证未来表现。"])
        return "\n".join(lines)


    @staticmethod
    def _results(scope: Scope, reply: dict, evidence: list[dict]) -> list[str]:
        """Render one study independently, even when task IDs recur across runs.

        Args:
            scope: Verified sample and assumptions.
            reply: Study with the original tasks.
            evidence: Tool summaries from this study only.

        Returns:
            Sample definition, execution settings, tables and supporting citations.
        """
        lines: list[str] = []
        if any(task["objective"] != "coverage" for task in reply["tasks"]):
            market = "、".join(scope.universe) or "全市场"
            if scope.industries:
                market = f"{'、'.join(scope.industries)}，各取期初前一交易日市值前 {scope.sample_size} 名"
            if all(task["objective"] == "event" for task in reply["tasks"]):
                market = "全市场"
            lines.extend([f"**{market}**　{scope.start} 至 {scope.end}", ""])

        strategies = {
            "backtest_strategy", "compare_strategies", "evaluate_strategy",
            "transaction_cost_test", "stress_test", "parameter_sensitivity",
        }
        if any(item["tool"] in strategies for item in evidence):
            schedule = {
                "daily": "每个评分交易日调仓",
                "weekly": "按周五划分周界，每周首个评分交易日调仓",
                "monthly": "每月首个评分交易日调仓",
            }[scope.rebalance]
            lines.extend([
                f"佣金 {scope.commission:.3%}，滑点 {scope.slippage:.3%}，卖出税费 {scope.sell_tax:.3%}。"
                f"信号策略用前一交易日收盘信号，{schedule}。非调仓日权重随价格漂移，停牌持仓锁定。",
                "",
            ])

        lines.extend(render_sections(reply["tasks"]))
        return lines
