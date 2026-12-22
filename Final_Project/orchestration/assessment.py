"""Evidence checks and Markdown reports over bounded research summaries."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from pydantic import Field

from financial_core.performance import TRADING_DAYS
from financial_core.prediction import MAX_FOLDS, MIN_TEST, MIN_TRAIN
from research_tools.contracts import StrictModel
from workspace.artifacts import ArtifactContext

from .design import Scope
from .findings import (
    FOLLOWUP_INSTRUCTION,
    ReportEvidence,
    ReportSelection,
    Suggestion,
    finish_report,
    qualitative,
)
from .market_plans import MARKET_METHODS, TREE_MODELS
from .market_validation import check_market_study
from .model import Model
from .report_tables import (
    allocation_comparison,
    comparison_note,
    comparison_overview,
    render_sections,
)
from .validation import (
    check_allocation,
    check_did,
    check_event,
    check_event_evidence,
    check_factors,
    check_forecast_labels,
    check_prediction,
    check_prediction_splits,
    check_risk,
    check_stock,
    prediction_boundaries,
)


STOCK_METHOD = (
    "按复权收盘价计算日简单收益，停牌日沿用最近可交易价格。"
    f"年化波动率为日收益样本标准差乘以 $\\sqrt{{{TRADING_DAYS}}}$。"
)


ALLOCATION_LIMITS = (
    "权重仅按训练期协方差估计一次，股票间的相关性在样本外可能变化。",
    "模拟每天恢复目标权重，未扣交易费用，也未模拟成交限制，实盘结果可能不同。",
    "风险贡献使用样本外已实现的协方差计算，不能视为建仓时已知的风险预测。",
)


class AllocationCaveat(StrictModel):
    """Choose an applicable explanation without rewriting numerical conclusions."""

    focus: int = Field(ge=1, le=len(ALLOCATION_LIMITS))
    suggestions: list[Suggestion] = Field(default_factory=list, max_length=2)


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
        "methodology", "fold_boundaries",
    )
    details = {"parameters": parameters, **{key: source[key] for key in fields if key in source}}
    if note := comparison_note(result["tool"], result["metrics"]):
        details["checked_comparison"] = note
    if "event_label" in source:
        parameters["event_label"] = source["event_label"]
    plots = [
        ref["type"] for ref in result.get("artifacts", []) if ref.get("format") == "png"
    ]
    if plots:
        details["plots"] = plots
    # Rescoring takes only an artifact ID. Cite the horizon of that artifact
    # so its verified scores and the original training scores share a label.
    if result["tool"] == "evaluate_predictor" and "horizon" in source:
        parameters["horizon"] = source["horizon"]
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
            "validation": task.get("validation"),
            "industry": task.get("industry"),
            "task_id": item["task_id"],
            "tool": item["tool"],
            "summary": item["summary"],
            **_method_details(item),
            "metrics": item["metrics"],
            "warnings": item["warnings"],
        }
        for task in tasks if not task.get("excluded")
        for item in task["results"] if item["status"] == "success"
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

    @staticmethod
    def inspect(reply: dict, context: ArtifactContext) -> dict[str, str]:
        """Verify immutable evidence before a model can assess its implications.

        Args:
            reply: Current exchange with eligible tasks.
            context: Grant for exactly these published artifacts.

        Returns:
            Only the executed revisions of any generated programs and tests.
        """
        scripts = {}
        plot_ids: set[str] = set()
        for ref in reply["artifacts"]:
            content, extension = context.read_file(ref["id"])
            if extension == "png":
                if not content.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("图表文件缺少有效的 PNG 标识")
                plot_ids.add(ref["id"])
        checks = ["已校验全部产物的 SHA-256 摘要"]
        for task in reply["tasks"]:
            for result in task["results"]:
                if any(
                    ref["format"] == "png" and ref["id"] not in plot_ids
                    for ref in result["artifacts"]
                ):
                    raise ValueError("研究结果引用了未发布的图表")
                refs = {ref["type"]: ref["id"] for ref in result["artifacts"]}
                metrics = result["metrics"]
                method = result["tool"]
                if method in MARKET_METHODS:
                    checks.append(check_market_study(result, refs, context))
                if method in {"analyze_risk", "risk_attribution"}:
                    checks.append(check_risk(result, refs, context))
                if method == "evaluate_allocation":
                    checks.append(check_allocation(result, refs, context))
                if method == "estimate_did" and "did_panel" in refs:
                    checks.append(check_did(result, refs, context))
                if method in {"match_controls", "summarize_event_windows", "estimate_matched_did"}:
                    checks.append(check_event_evidence(result, refs, context))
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
                        spec["fold_boundaries"] = prediction_boundaries(scope, prices, tables["folds"])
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
                    if method == "analyze_stock":
                        checks.append(check_stock(result, ledger, context))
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
        return scripts


class ReportAgent:
    """Write the numerical report locally and keep optional interpretation separate."""

    def __init__(self, model: Model) -> None:
        self.model = model


    def _intro(
        self,
        context: dict,
        evidence: dict[int | None, list[dict]],
    ) -> tuple[list[str], list[dict[str, str]]]:
        """Select key findings and optional next steps in a single model request.

        Args:
            context: Question and the reviewed observations for this report.
            evidence: Current results keyed by study number, if available.

        Returns:
            Locally valued headlines and evidence-linked, unexecuted suggestions.
        """
        question = context["question"]
        sources = ReportEvidence(evidence)
        lines = allocation_comparison(evidence)
        if lines:
            choice = self.model.decide(
                "Report",
                "配置比较已由本地核算。根据问题和实测对比，选择最相关的局限说明，"
                "focus 只填 limits 对应的整数编号。不要改写结论或比较方向。"
                + FOLLOWUP_INSTRUCTION,
                {
                    "question": question,
                    "comparison": lines,
                    "limits": dict(enumerate(ALLOCATION_LIMITS, 1)),
                    "sources": sources.catalog(),
                },
                AllocationCaveat,
            )
            caveat = choice if isinstance(choice, AllocationCaveat) else AllocationCaveat(focus=1)
            lines.extend([
                "差值按未舍入的波动率计算，不能据此判断统计显著性。"
                f"{ALLOCATION_LIMITS[caveat.focus - 1]}",
                "",
            ])
            return lines, sources.cards(question, caveat.suggestions)

        findings = self.model.decide(
            "Report",
            "先回答用户要求。在 highlights 按重要性给出关键结果的 source 整数与 metric 原始键名。"
            "只引用 sources 中可用的指标，数值由系统从对应任务中读取。"
            "计算任务选齐用户指定的指标，text 只简述必要口径或留空。"
            "实验报告和综合报告用两三句中文在 text 回答问题，解释实测差异和局限。"
            "解释仅依据已核验数据，不得杜撰方向、原因或历史结论。区分样本内外、毛收益和费后收益。"
            "无对照不做成本归因，不把方向差异解释为显著性或因果，不把模拟干预解释为因果。"
            "系数没有相应检验时不得说显著或不显著。以本地复核为准，不可把协整检验当作调整系数检验。"
            "有 checked_comparison 的研究仅选择 highlights 和建议，text 留空。"
            "数值与升降方向将由本地输出。"
            "text 不含阿拉伯数字、证券代码、链接、Markdown 或买卖建议。"
            + FOLLOWUP_INSTRUCTION,
            {**context, "sources": sources.catalog()},
            ReportSelection,
        )
        titles = sources.headlines(question, findings)
        if titles:
            lines.extend(["　".join(f"**{title}**" for title in titles[:2]), ""])
            lines.extend(f"- {title}" for title in titles[2:])
            if len(titles) > 2:
                lines.append("")
        text = getattr(findings, "text", "")
        interpretation = qualitative(text) if isinstance(text, str) else ""
        tools = {item["tool"] for items in evidence.values() for item in items}
        numerical = {*TREE_MODELS, "rolling_allocation", "test_cointegration"}
        if tools.intersection(numerical):
            # These reports already carry deterministic comparisons for every
            # direction and scenario. Free prose can contradict the scores.
            interpretation = ""
        if tools.intersection({"train_predictor", "transaction_cost_test"}):
            # Directions and rankings are computed from the checked tables.
            # A prose comparison can reverse them even without quoting digits.
            interpretation = "".join(
                sentence for sentence in re.split(r"(?<=[。！？])", interpretation)
                if not re.search(
                    r"高于|低于|超过|优于|劣于|好于|差于|持平|上升|下降|更[高低大小强弱]|"
                    r"提升|降低|增加|减少|优劣|排名|排序|反转|领先|落后|跑赢|跑输|胜过|不及",
                    sentence,
                )
            )
        if interpretation and (titles or context.get("mode") != "calculation"):
            lines.extend([interpretation, ""])
        proposals = findings.suggestions if isinstance(findings, ReportSelection) else []
        return lines, sources.cards(question, proposals)


    def combine(
        self,
        question: str,
        studies: dict[int, dict],
        reply: dict | None = None,
    ) -> str:
        """Assemble a source-bound final report from this thread's checked studies.

        Args:
            question: User's instructions for synthesizing existing results.
            studies: Reviewed exchanges keyed by one-based study number.
            reply: Optional destination exchange for editable follow-up drafts.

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
        intro, cards = self._intro(context, evidence)
        lines = ["## 最终研究报告", "", *intro, f"引用本对话的 **{len(studies)} 次**已审查研究。", ""]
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
        return finish_report(lines, reply if reply is not None else {}, cards)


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
        state = reply.get("research_state", {})
        experiments = [
            record for record in state.get("rounds", [])
            if record["decision"] not in {"repair", "stop"}
        ]
        context = {
            "question": question,
            "mode": state.get("mode"),
            "requirements": state.get("requirements", []),
            "scope": scope.model_dump(),
            "evidence": evidence,
            "review": reply["review"],
            "experiments": experiments,
            "prior_run": state.get("prior_run"),
            "prior_evidence": reply.get("prior_evidence", []),
        }
        intro, cards = self._intro(context, {reply.get("study_number"): evidence})
        lines = ["## 研究结果", "", *intro]
        measurements = [
            item for item in evidence
            if item["tool"] not in {"prepare_dataset", "inspect_dataset", "select_industry"}
        ]
        # A named scalar can be answered directly. Keep the full ledger in the
        # task details and use the complete report for ambiguous or mixed goals.
        if (
            state.get("mode", "calculation") == "calculation"
            and len(measurements) == 1
            and measurements[0]["tool"] == "analyze_stock"
            and len(state.get("requirements", [])) <= 1
            and "n_days" in measurements[0]["metrics"]
            and not measurements[0]["warnings"]
            and intro
        ):
            item = measurements[0]
            dates = (
                f"{item.get('evaluation_start', scope.start)} 至 "
                f"{item.get('evaluation_end', scope.end)}"
            )
            lines.extend([
                f"{'、'.join(scope.universe)}　{dates}，共 {item['metrics']['n_days']} 个评分日。",
                "",
                STOCK_METHOD,
            ])
            return finish_report(lines, reply, cards)

        lines.extend(self._results(scope, reply, evidence))
        warnings = dict.fromkeys(note for item in evidence for note in item["warnings"])
        if warnings:
            lines.extend(["### 口径与局限", ""])
            for note in warnings:
                note = note.replace("ic_nw_t", "IC 均值 t 值").replace("spread", "高低组收益差")
                lines.append(f"- {note}")
        lines.extend(["", "结论仅适用于本次样本和计算口径。历史结果不能保证未来表现。"])
        return finish_report(lines, reply, cards)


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
        tasks = [task for task in reply["tasks"] if not task.get("excluded")]
        if any(task["objective"] != "coverage" for task in tasks):
            market = "、".join(scope.universe) or "全市场"
            if scope.industries:
                market = f"{'、'.join(scope.industries)}，各取期初前一交易日市值前 {scope.sample_size} 名"
            if all(task["objective"] == "event" for task in tasks):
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

        if any(item["tool"] == "analyze_stock" for item in evidence):
            lines.extend([STOCK_METHOD, ""])

        lines.extend(render_sections(tasks))
        rounds = reply.get("research_state", {}).get("rounds", [])
        if rounds and not any(item["tool"] == "evaluate_allocation" for item in evidence):
            for gap in rounds[-1].get("unresolved", []):
                if limitation := qualitative(gap):
                    lines.append(f"- 仍有限制　{limitation}")
        return lines
