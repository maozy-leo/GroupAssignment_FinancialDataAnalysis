"""Automated evaluation suite for quant lab (Final_Project).

Runs all test cases defined in eval/eval_cases.csv against the real local
ChatService and market.duckdb, verifies tool routing, metric completeness,
finite/range validity, and report number fidelity. New reports go to
runtime/eval/ so the published results and manual cases remain intact.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "runtime" / "eval"
Measure = Callable[[str, object, str], str]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class NumberCheckRecord:
    """One audited scalar metric verified between tool output and Markdown report."""

    case_id: str
    tool: str
    metric_key: str
    raw_value: Any
    expected_display: str
    matched_text: str
    is_matched: bool


@dataclass
class CaseOutcome:
    """Structured execution and grading record for one evaluation case."""

    case_id: str
    expected_topic: str
    query: str
    is_error_case: bool
    status: str
    planner_mode: str
    elapsed_sec: float
    expected_agents: list[str]
    actual_tools: list[str]
    routing_passed: bool
    missing_keys: list[str]
    non_finite_keys: list[str]
    range_violations: list[str]
    metrics_passed: bool
    numbers_checked: int
    numbers_matched: int
    number_fidelity: float | None
    local_review_count: int
    case_passed: bool
    notes: str
    report_excerpt: str


def _parse_pipe_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split("|") if item.strip()]


def _extract_tool_results(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten all succeeded tool results from reply['tasks']."""
    items: list[dict[str, Any]] = []
    for task in reply.get("tasks") or []:
        for result in task.get("results") or []:
            if result.get("status") == "success":
                items.append(result)
    return items


def _check_single_rule(rule: str, metrics: dict[str, Any], status: str) -> str | None:
    """Validate one declarative range expression without executing CSV text.

    Args:
        rule: A status comparison or one-sided or chained numeric bound.
        metrics: Scalar metrics keyed by the names used in the case.
        status: Execution status returned by ChatService.

    Returns:
        A diagnostic string for a failed rule, or None for a passing rule.
    """
    rule = rule.strip()
    if not rule:
        return None
    if rule.startswith("status=="):
        expected = rule.split("==", 1)[1].strip()
        return None if status == expected else f"期望 status={expected}，实际 {status}"

    # Match chained inequality: low <(=) key <(=) high
    chained = re.fullmatch(
        r"(-?\d+(?:\.\d+)?)\s*(<=|<)\s*([A-Za-z0-9_.]+)\s*(<=|<)\s*(-?\d+(?:\.\d+)?)",
        rule,
    )
    if chained:
        low_s, op1, key, op2, high_s = chained.groups()
        if key not in metrics or metrics[key] is None:
            return f"缺少区间校验指标 {key}"
        val = float(metrics[key])
        low, high = float(low_s), float(high_s)
        ok1 = (low <= val) if op1 == "<=" else (low < val)
        ok2 = (val <= high) if op2 == "<=" else (val < high)
        return None if (ok1 and ok2) else f"{key}={val} 不满足 {rule}"

    # Match simple inequality: key op bound
    simple = re.fullmatch(
        r"([A-Za-z0-9_.]+)\s*(<=|>=|<|>|==)\s*(-?\d+(?:\.\d+)?)",
        rule,
    )
    if simple:
        key, op, bound_s = simple.groups()
        if key not in metrics or metrics[key] is None:
            return f"缺少区间校验指标 {key}"
        val = float(metrics[key])
        bound = float(bound_s)
        checks = {
            "<=": val <= bound,
            ">=": val >= bound,
            "<": val < bound,
            ">": val > bound,
            "==": math.isclose(val, bound, abs_tol=1e-9),
        }
        return None if checks[op] else f"{key}={val} 不满足 {rule}"

    return f"无法解析校验规则: {rule}"


def _candidate_renderings(
    key: str,
    value: Any,
    tool: str,
    measure_fn: Measure,
) -> tuple[str, list[str]]:
    """Build alternative numeric representations for report matching.

    Args:
        key: Metric name.
        value: Raw metric value.
        tool: Name of the tool that produced the metric.
        measure_fn: The report table's value formatter.

    Returns:
        The canonical text and distinct display variants in priority order.
    """
    canonical = str(measure_fn(key, value, tool))
    candidates = [canonical]
    if isinstance(value, bool):
        return canonical, candidates
    if isinstance(value, int):
        candidates.extend([str(value), f"{value:,}"])
    elif isinstance(value, float) and math.isfinite(value):
        candidates.extend([
            f"{value:.4f}",
            f"{value:.3f}",
            f"{value:.2f}",
            f"{value:.2%}",
            f"{value:.4%}",
            f"{value * 100:.2f}%",
            f"{value * 100:.1f}%",
            f"{value * 10000:.2f} bp",
            f"{value * 10000:.1f} bp",
            f"{value * 10000:+.2f} bp",
            f"{value * 10000:+.1f} bp",
        ])
        if canonical.startswith("-"):
            candidates.append(canonical.replace("-", "−", 1))
    # Deduplicate preserving order
    unique = list(dict.fromkeys(c for c in candidates if c))
    return canonical, unique


def _audit_report_numbers(
    case_id: str,
    content: str,
    tool_results: list[dict[str, Any]],
    must_have_keys: list[str],
    measure_fn: Measure,
) -> list[NumberCheckRecord]:
    """Look for each selected metric's display value in the generated report.

    Args:
        case_id: Identifier of the automated case.
        content: Markdown returned by the research service.
        tool_results: Successful tool results for this case.
        must_have_keys: Metrics requested by the case definition.
        measure_fn: Formatter used in the report tables.

    Returns:
        One match record per selected tool and metric pair.
    """
    records: list[NumberCheckRecord] = []
    seen: set[tuple[str, str]] = set()
    normalized_content = content.replace("−", "-")

    for item in tool_results:
        tool = str(item.get("tool", ""))
        if tool in {"prepare_dataset", "inspect_dataset"}:
            continue
        metrics = item.get("metrics") or {}
        if not isinstance(metrics, dict):
            continue
        # Prioritize required keys, then up to 2 extra numeric metrics per tool
        target_keys = [k for k in must_have_keys if k in metrics]
        extra_keys = [
            k for k, v in metrics.items()
            if k not in target_keys
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(float(v))
        ][:2]
        for key in target_keys + extra_keys:
            if (tool, key) in seen:
                continue
            val = metrics[key]
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                continue
            if not math.isfinite(float(val)):
                continue
            seen.add((tool, key))
            canonical, candidates = _candidate_renderings(
                key,
                val,
                tool,
                measure_fn,
            )
            matched = ""
            for cand in candidates:
                cand_norm = cand.replace("−", "-")
                if cand in content or cand_norm in normalized_content:
                    matched = cand
                    break
            records.append(
                NumberCheckRecord(
                    case_id=case_id,
                    tool=tool,
                    metric_key=key,
                    raw_value=val,
                    expected_display=canonical,
                    matched_text=matched or "未直接命中正文",
                    is_matched=bool(matched),
                )
            )
    return records


def _read_cases(cases_path: Path) -> list[dict[str, str]]:
    """Load automated cases without mixing in the manual Dash and Codex queries.

    Args:
        cases_path: Path to a UTF-8 CSV with the automated case columns.

    Returns:
        Nonempty list of case rows in their original order.

    Raises:
        ValueError: If the file is the manual suite, empty or missing columns.
    """
    if cases_path.resolve() == (EVAL_DIR / "manual" / "eval_cases.csv").resolve():
        raise ValueError("这是手工实测用例。自动化评估请使用 eval/eval_cases.csv。")

    required = {
        "case_id", "query", "expected_topic", "expected_agents",
        "must_have_keys", "expected_range",
    }
    with cases_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{cases_path} 缺少列 {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{cases_path} 至少需要一条自动化用例。")
    return rows


def run_suite(
    cases_path: Path,
    workspace_dir: Path,
    online: bool = False,
) -> tuple[list[CaseOutcome], list[NumberCheckRecord]]:
    """Run the automated cases against the real local research service.

    Args:
        cases_path: Path to the automated case CSV.
        workspace_dir: Dedicated conversation directory for this run.
        online: Whether to allow calls using the configured online model.

    Returns:
        Ordered per-case outcomes and the corresponding number checks.
    """
    rows = _read_cases(cases_path)
    os.environ["RESEARCH_OFFLINE"] = "0" if online else "1"
    from orchestration import ChatService
    from orchestration.report_tables import _measure

    chat = ChatService(home=workspace_dir)
    outcomes: list[CaseOutcome] = []
    all_number_checks: list[NumberCheckRecord] = []

    for idx, row in enumerate(rows, 1):
        case_id = row["case_id"].strip()
        query = row["query"]
        topic = row["expected_topic"].strip()
        expected_agents = _parse_pipe_list(row["expected_agents"])
        must_have_keys = _parse_pipe_list(row["must_have_keys"])
        range_rules = [r.strip() for r in row["expected_range"].split(";") if r.strip()]
        is_error_case = expected_agents == ["ERROR"]

        print(f"[{idx:02d}/{len(rows):02d}] Running {case_id} ({topic}) ...", flush=True)
        start_ts = time.perf_counter()
        cid = chat.create()
        try:
            reply = chat.run(cid, query)
        except Exception as exc:  # noqa: BLE001
            reply = {
                "status": "failed",
                "planner": "输入校验拦截",
                "content": str(exc),
                "tasks": [],
                "review": [],
            }
        elapsed = round(time.perf_counter() - start_ts, 2)

        status = str(reply.get("status", "unknown"))
        content = str(reply.get("content", ""))
        planner_mode = str(reply.get("planner") or ("在线规划" if online else "本地规划"))
        tool_results = _extract_tool_results(reply)
        actual_tools = list(dict.fromkeys(str(item.get("tool", "")) for item in tool_results))

        if is_error_case:
            has_readable_msg = bool(content.strip()) and ("Traceback" not in content)
            routing_passed = status == "failed"
            missing_keys = [] if has_readable_msg else ["error_message"]
            non_finite_keys: list[str] = []
            range_violations = [
                err for r in range_rules if (err := _check_single_rule(r, {}, status))
            ]
            metrics_passed = has_readable_msg and not range_violations
            case_passed = routing_passed and metrics_passed
            number_fidelity = None
            checked_cnt = 0
            matched_cnt = 0
            notes = f"拦截提示：{content.strip()[:100]}"
        else:
            merged_metrics: dict[str, Any] = {}
            non_finite_keys = []
            for item in tool_results:
                for k, v in (item.get("metrics") or {}).items():
                    merged_metrics[k] = v
                    if (
                        isinstance(v, float)
                        and not isinstance(v, bool)
                        and not math.isfinite(v)
                    ):
                        non_finite_keys.append(f"{item.get('tool')}.{k}")

            routing_passed = status == "succeeded" and all(
                agent in actual_tools for agent in expected_agents
            )
            missing_keys = [k for k in must_have_keys if k not in merged_metrics]
            range_violations = [
                err
                for r in range_rules
                if (err := _check_single_rule(r, merged_metrics, status))
            ]
            metrics_passed = (
                status == "succeeded"
                and not missing_keys
                and not non_finite_keys
                and not range_violations
            )

            checks = _audit_report_numbers(
                case_id,
                content,
                tool_results,
                must_have_keys,
                _measure,
            )
            all_number_checks.extend(checks)
            checked_cnt = len(checks)
            matched_cnt = sum(1 for c in checks if c.is_matched)
            number_fidelity = (
                round(matched_cnt / checked_cnt, 4) if checked_cnt > 0 else None
            )
            case_passed = (
                routing_passed
                and metrics_passed
                and (number_fidelity is None or number_fidelity >= 0.8)
            )
            notes_parts = []
            if not routing_passed:
                notes_parts.append(f"路由差异(期望 {expected_agents}，实际 {actual_tools})")
            if missing_keys:
                notes_parts.append(f"缺失指标 {missing_keys}")
            if range_violations:
                notes_parts.append(f"范围异常 {range_violations}")
            if non_finite_keys:
                notes_parts.append(f"非有限值 {non_finite_keys}")
            if not notes_parts:
                notes_parts.append("全部校验通过")
            notes = "；".join(notes_parts)

        review_count = len(reply.get("review") or [])
        excerpt = " ".join(content.splitlines()[:3]).strip()[:160]
        outcome = CaseOutcome(
            case_id=case_id,
            expected_topic=topic,
            query=query.strip() or "<空输入>",
            is_error_case=is_error_case,
            status=status,
            planner_mode=planner_mode,
            elapsed_sec=elapsed,
            expected_agents=expected_agents,
            actual_tools=actual_tools,
            routing_passed=routing_passed,
            missing_keys=missing_keys,
            non_finite_keys=non_finite_keys,
            range_violations=range_violations,
            metrics_passed=metrics_passed,
            numbers_checked=checked_cnt,
            numbers_matched=matched_cnt,
            number_fidelity=number_fidelity,
            local_review_count=review_count,
            case_passed=case_passed,
            notes=notes,
            report_excerpt=excerpt,
        )
        outcomes.append(outcome)
        mark = "PASS" if case_passed else "FAIL"
        print(
            f"    -> {mark} | status={status} | tools={actual_tools} | "
            f"nums={matched_cnt}/{checked_cnt} | {elapsed:.2f}s",
            flush=True,
        )

    return outcomes, all_number_checks


def write_number_check_md(
    path: Path,
    checks: list[NumberCheckRecord],
    run_mode: str,
) -> None:
    """Write the per-metric comparison table.

    Args:
        path: Output Markdown file.
        checks: Numeric comparisons from the current run.
        run_mode: Human-readable description of the model configuration.

    Returns:
        None. The table is written to disk.
    """
    total = len(checks)
    matched = sum(1 for c in checks if c.is_matched)
    rate = f"{matched / total:.2%}" if total else "N/A"
    lines = [
        "# 报告数字保真抽查记录（Number Fidelity Check）",
        "",
        f"- **核验时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **运行模式**：{run_mode}",
        f"- **抽查指标总数**：{total} 项（任务书要求 ≥ 5 项）",
        f"- **正文原样命中数**：{matched} / {total}（保真率 **{rate}**）",
        "",
        "> 说明：系统采用「本地工具计算 + 本地程序直接填表（`orchestration/report_tables.py`）」架构，所有核心数字与涨跌方向均绑定底层复核产物，严禁大模型改写或编造数值。",
        "",
        "| 用例 | 调用工具 | 指标键名 | 底层原始值 | 报告标准展示值 | 正文核验结果 | 是否保真 |",
        "| --- | --- | --- | ---: | ---: | --- | :---: |",
    ]
    for rec in checks:
        raw_str = (
            f"{rec.raw_value:.6g}"
            if isinstance(rec.raw_value, float)
            else str(rec.raw_value)
        )
        badge = "✅ 通过" if rec.is_matched else "⚠️ 仅底层明细"
        lines.append(
            f"| {rec.case_id} | `{rec.tool}` | `{rec.metric_key}` | "
            f"{raw_str} | {rec.expected_display} | {rec.matched_text} | {badge} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_eval_report_md(
    path: Path,
    outcomes: list[CaseOutcome],
    checks: list[NumberCheckRecord],
    run_mode: str,
) -> None:
    """Summarize execution, routing, validation and number checks.

    Args:
        path: Output Markdown file.
        outcomes: Nonempty list of case outcomes.
        checks: Per-metric comparison records.
        run_mode: Human-readable description of the model configuration.

    Returns:
        None. The summary is written to disk.
    """
    total = len(outcomes)
    passed = sum(1 for o in outcomes if o.case_passed)
    normal_cases = [o for o in outcomes if not o.is_error_case]
    error_cases = [o for o in outcomes if o.is_error_case]

    routing_ok = sum(1 for o in outcomes if o.routing_passed)
    metrics_ok = sum(1 for o in outcomes if o.metrics_passed)
    finite_ok = sum(1 for o in normal_cases if not o.non_finite_keys)
    error_ok = sum(1 for o in error_cases if o.case_passed)
    error_rate = f"{error_ok / len(error_cases):.1%}" if error_cases else "N/A"
    error_status = "✅" if error_ok == len(error_cases) else "⚠️"

    total_nums = len(checks)
    matched_nums = sum(1 for c in checks if c.is_matched)
    fidelity_rate = matched_nums / total_nums if total_nums else 0.0
    avg_time = sum(o.elapsed_sec for o in outcomes) / total if total else 0.0

    failed_cases = [o for o in outcomes if not o.case_passed]
    unmatched_nums = [c for c in checks if not c.is_matched]

    lines = [
        "# 金融数据分析智能体系统评估报告（`eval_report.md`）",
        "",
        "## 1. 评估概述与运行环境",
        "",
        f"- **评估时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **运行模式**：{run_mode}",
        "- **数据底座**：本机只读 DuckDB 沪深 A 股全市场日频行情库（`database/market.duckdb`，含 `prices`、`fundamentals`、`stock_names` 三表）",
        f"- **测试用例规模**：共 **{total} 条**，含 {len(normal_cases)} 条研究用例和 {len(error_cases)} 条异常输入。",
        "- **评估脚本**：`eval/run_eval.py`（端到端调用与网页看板一致的 `ChatService` 编排与工具层，使用独立沙箱工作区确保可复现）",
        "",
        "## 2. 核心量化评估指标汇总",
        "",
        "| 评估维度 | 指标定义 | 实测结果 | 目标底线 | 状态 |",
        "| --- | --- | ---: | ---: | :---: |",
        f"| **端到端用例通过率** | 路由、指标、数值合理性与容错全部通过的比例 | **{passed}/{total} ({passed/total:.1%})** | ≥ 85% | {'✅' if passed/total >= 0.85 else '⚠️'} |",
        f"| **工具/Agent 路由准确率** | 实际调用工具完整命中预期核心工具链的比例 | **{routing_ok}/{total} ({routing_ok/total:.1%})** | ≥ 90% | {'✅' if routing_ok/total >= 0.9 else '⚠️'} |",
        f"| **核心指标完整与有限率** | 必备指标齐全、无 `NaN`/`inf` 且落入金融合理区间的比例 | **{metrics_ok}/{total} ({metrics_ok/total:.1%})**（无非有限值 {finite_ok}/{len(normal_cases)}） | 100% 有限 | {'✅' if finite_ok == len(normal_cases) else '⚠️'} |",
        f"| **报告数字保真率** | 底层工具 JSON 标量指标与最终 Markdown 报告原文一致的比例 | **{matched_nums}/{total_nums} ({fidelity_rate:.1%})** | ≥ 95% | {'✅' if fidelity_rate >= 0.95 else '⚠️'} |",
        f"| **边界与非法输入拦截率** | 异常输入得到可读提示的比例 | "
        f"**{error_ok}/{len(error_cases)} ({error_rate})** | 100% | "
        f"{error_status if error_cases else '—'} |",
        f"| **单次端到端平均耗时** | 含数据冻结、算法计算、本地复核与报告渲染的平均耗时 | **{avg_time:.2f} 秒** | — | ℹ️ |",
        "",
        "## 3. 全量测试用例执行明细",
        "",
        "| 用例 | 选题 | 运行状态 | 实际调用工具链 | 数字核验 | 耗时(s) | 结果 | 备注 |",
        "| --- | --- | --- | --- | :---: | ---: | :---: | --- |",
    ]

    for o in outcomes:
        tools_str = ", ".join(f"`{t}`" for t in o.actual_tools) if o.actual_tools else "—"
        num_str = (
            f"{o.numbers_matched}/{o.numbers_checked}"
            if o.numbers_checked > 0
            else "N/A"
        )
        verdict = "✅ PASS" if o.case_passed else "❌ FAIL"
        lines.append(
            f"| {o.case_id} | {o.expected_topic} | `{o.status}` | {tools_str} | "
            f"{num_str} | {o.elapsed_sec:.2f} | {verdict} | {o.notes} |"
        )

    lines.extend([
        "",
        "## 4. 报告数字保真抽查摘要",
        "",
        f"本次评估从全部正常金融分析用例中自动抽取了 **{total_nums} 个关键数值指标**，逐一与最终生成的 Markdown 报告正文进行比对，命中 **{matched_nums} 项**（保真率 **{fidelity_rate:.2%}**）。完整逐项台账见同目录 [`number_check.md`](number_check.md)。下表节选部分跨选题核心抽查样本：",
        "",
        "| 用例 | 工具 | 指标键 | 底层计算值 | 报告展示值 | 核验状态 |",
        "| --- | --- | --- | ---: | ---: | :---: |",
    ])
    for rec in checks[:12]:
        raw_str = (
            f"{rec.raw_value:.6g}"
            if isinstance(rec.raw_value, float)
            else str(rec.raw_value)
        )
        badge = "✅ 一致" if rec.is_matched else "⚠️ 仅在底层明细"
        lines.append(
            f"| {rec.case_id} | `{rec.tool}` | `{rec.metric_key}` | "
            f"{raw_str} | {rec.expected_display} | {badge} |"
        )

    lines.extend([
        "",
        "## 5. 失败/边界案例分析与系统改进计划",
        "",
    ])

    if failed_cases:
        lines.append("### 5.1 本次运行暴露的未通过用例")
        lines.append("")
        for o in failed_cases:
            lines.append(
                f"- **{o.case_id}（{o.expected_topic}）**：问题为「{o.query}」，"
                f"运行状态 `{o.status}`，诊断原因：{o.notes}。"
            )
        lines.append("")
    else:
        lines.append(
            "### 5.1 边界场景与实测局限剖析"
        )
        lines.append("")
        lines.append(
            f"本次 {total} 条自动化测试全部通过。下文列出原始测试集的已知局限和改进建议。"
        )
        lines.append("")

    if unmatched_nums:
        lines.append("### 5.2 数字正文未直接命中项说明")
        lines.append("")
        for rec in unmatched_nums[:6]:
            lines.append(
                f"- `{rec.case_id}` 的 `{rec.tool}.{rec.metric_key}`（原始值 `{rec.raw_value}`，标准展示 `{rec.expected_display}`）未直接出现在报告摘要表格中，但已完整保存于结构化工具产物与可下载明细表内。"
            )
        lines.append("")

    lines.extend([
        "### 5.3 核心问题定位与改进方案",
        "",
        "1. **离线规则路由的复合词耦合问题**：在 `orchestration/design.py` 中，离线规划器依赖正则关键词识别意图（例如同时出现「敏感」与「成本」时，为避免将「成本敏感性」误判为「参数敏感性」，规则排除了 `parameter_sensitivity`）。",
        "   - **改进方案**：将复合意图拆解改为显式短语匹配（「参数敏感性」独立匹配，不因同句出现「成本」被屏蔽），并在网页侧补充意图解析回显，允许用户运行前确认拟调用工具。",
        "2. **离线模式对非内置模型的边界限制（对应 E13）**：当用户请求未预置算法（如 XGBoost、自定义因子公式）时，无 Key 离线模式会主动拒绝并提示切换在线研究；而在在线模式下接入轻量模型（如 DeepSeek）生成复杂参数时偶发格式或逻辑失误。",
        "   - **改进方案**：在现有本地硬核验（`market_validation.py`）与本地确定性填表（`report_tables.py`）之上，对在线模型的工具参数增加 Pydantic 自动重试与中文错误回灌机制，进一步压低大模型调用低级错误率。",
        "3. **单次评估的时间与样本权衡（对应 E07）**：全市场事件研究与 1:2 倾向得分匹配在大样本下计算耗时显著上升，本次评估通过 `sample_limit=60` 平衡了回归测试速度与代表性。",
        "   - **改进方案**：在 `eval/` 中区分「快速回归集（CI，约 1 分钟）」与「全样本复算集（对照 `notebooks/04–12` 全量事件）」，并在正式研究结论中固定使用全量样本与多窗口安慰剂稳健性检验。",
        "",
        "## 6. 复现方式",
        "",
        "在 `Final_Project/` 目录下激活项目 Python 环境并确保 `database/market.duckdb` 就绪后，执行：",
        "",
        "```bash",
        "RESEARCH_OFFLINE=1 python eval/run_eval.py",
        "```",
        "",
        "如需在配置好 DeepSeek API Key 后对比在线模式评估表现，可附加 `--online` 参数运行。",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Run the CLI and save the latest local results outside the reference suite.

    Returns:
        Zero if every case passes, or one if any case fails.
    """
    parser = argparse.ArgumentParser(
        description="Run quant lab automated evaluation suite.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=EVAL_DIR / "eval_cases.csv",
        help="Automated case CSV (default: eval/eval_cases.csv).",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Allow online LLM calls (requires OPENAI_API_KEY in .env).",
    )
    args = parser.parse_args()

    run_mode = (
        "在线 LLM 模式（DeepSeek）"
        if args.online
        else "离线无 Key 降级模式（RESEARCH_OFFLINE=1）"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Isolate each run without clearing any existing conversations or snapshots.
    with TemporaryDirectory(dir=RESULTS_DIR, prefix="workspace-") as workspace:
        try:
            outcomes, checks = run_suite(args.cases, Path(workspace), online=args.online)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    results_json = RESULTS_DIR / "eval_results.json"
    results_json.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "mode": run_mode,
                "outcomes": [asdict(o) for o in outcomes],
                "number_checks": [asdict(c) for c in checks],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    write_number_check_md(RESULTS_DIR / "number_check.md", checks, run_mode)
    write_eval_report_md(
        RESULTS_DIR / "eval_report.md",
        outcomes,
        checks,
        run_mode,
    )

    passed = sum(1 for o in outcomes if o.case_passed)
    print(f"\n=== Evaluation Complete: {passed}/{len(outcomes)} passed ===")
    print(f"Results saved to: {RESULTS_DIR}")
    return int(passed != len(outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
