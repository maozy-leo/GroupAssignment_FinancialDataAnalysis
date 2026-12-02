"""Render factual Markdown using the same verified metric table in both modes."""

import json
from collections.abc import Mapping
from numbers import Real

import pandas as pd

from ..contracts import TASK_LABELS
from .language import LanguageClient


def collect_facts(analysis: Mapping[str, dict]) -> dict[str, str]:
    """Format quantitative evidence at a fixed precision.

    Args:
        analysis: Analysis results indexed by stable tool name.

    Returns:
        Fact IDs mapped to values exactly as rendered in the report.
    """
    facts = {}
    for name, result in analysis.items():
        for metric, value in result["metrics"].items():
            if isinstance(value, Real) and not isinstance(value, bool):
                facts[f"{name}.{metric}"] = f"{value:.6g}"
    return facts


def research_findings(analysis: dict[str, dict], tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Derive candidate report findings from the same tables used for the charts.

    Args:
        analysis: Validated tool results.
        tables: Ledger-derived comparisons or forecast validation tables.

    Returns:
        Finding IDs referenced by the report planner.
    """
    findings = {name: item["conclusion"] for name, item in analysis.items()}
    if "comparison" in tables:
        rows = tables["comparison"].set_index("strategy_id")
        best = rows["cum_return"].idxmax()
        safest = rows["max_drawdown"].idxmax()
        findings["net_return"] = (
            f"本期扣费累计收益最高的是 {best}（{rows.at[best, 'cum_return']:.2%}）。"
        )
        findings["drawdown"] = (
            f"本期最大回撤最浅的是 {safest}（{rows.at[safest, 'max_drawdown']:.2%}）。"
        )
    if "coverage" in tables:
        rows = tables["coverage"].set_index("model")
        findings["interval_comparison"] = (
            "。".join(
                f"{name} 的实际覆盖率为 {row.coverage:.2%}，平均区间宽度为 {row.mean_width:.2%}"
                for name, row in rows.iterrows()
            )
            + "。"
        )
    return findings


def render_report(
    request: dict,
    data_info: dict,
    analysis: dict[str, dict],
    language: LanguageClient,
    tables: dict[str, pd.DataFrame] | None = None,
) -> tuple[str, str, str, dict[str, str]]:
    """Render five course sections and optionally add constrained LLM commentary.

    Args:
        request: Normalized research request.
        data_info: Snapshot provenance and coverage.
        analysis: Validated analysis results.
        language: Configured or offline language adapter.
        tables: Registered financial result tables used for comparative findings.

    Returns:
        Markdown, report mode, mode detail, and quantitative evidence.
    """
    facts = collect_facts(analysis)
    mode = "Fallback"
    detail = "使用确定性报告模板"
    findings = research_findings(analysis, tables or {})
    summary = " ".join(list(findings.values())[-2:])
    if language.client is not None:
        try:
            reply = language.json_reply(
                "为用户的研究问题编排报告摘要。仅从核验过的 findings 选择并排序二至三条结论，"
                "优先选择回答研究问题的样本外比较。选择一至三个相关事实。输出 JSON "
                '{"findings":["结论ID","结论ID"],"evidence":["事实ID"]}。',
                {"question": request["query"], "findings": findings, "facts": facts},
            )
            selected, refs = reply["findings"], reply["evidence"]
            if (
                not isinstance(selected, list)
                or not 1 <= len(selected) <= 3
                or any(k not in findings for k in selected)
            ):
                raise ValueError("未登记的结论引用")
            if (
                not isinstance(refs, list)
                or not 1 <= len(refs) <= 3
                or any(k not in facts for k in refs)
            ):
                raise ValueError("未登记的事实引用")
            summary = " ".join(findings[k] for k in dict.fromkeys(selected))
            summary += "\n\n依据 " + "、".join(f"`{k}` = {facts[k]}" for k in refs)
            mode, detail = "LLM", language.model
        except Exception as error:
            detail = f"LLM 调用或结果校验失败（{type(error).__name__}），已使用模板"
    risks = list(dict.fromkeys(r for a in analysis.values() for r in a["risk"]))
    risks.extend(
        [
            "历史估计受市场阶段影响。",
            "成交与费用口径会影响策略比较。",
            "样本覆盖与频率限制解释范围。",
        ]
    )
    lines = [
        "# " + TASK_LABELS[request["task"]],
        "",
        "## 摘要",
        "",
        summary,
        "",
        "## 数据说明",
        "",
        f"标的 {', '.join(request['instruments'])}。请求区间 {request['start']} 至 {request['end']}。",
        f"实际评估区间 {data_info['evaluation_start']} 至 {data_info['evaluation_end']}，"
        f"共同观测 {data_info['evaluation_rows']} 条。数据类型 {data_info['data_kind']}，"
        f"访问方式 {data_info['access_mode']}。来源 {', '.join(data_info['sources'])}。",
        "",
        "## 分析结果",
        "",
    ]
    for name, result in analysis.items():
        lines.extend(
            [f"### {name}", "", result["conclusion"], "", "| 指标 | 值 |", "| --- | ---: |"]
        )
        lines.extend(
            f"| {key} | {val} |" for key, val in facts.items() if key.startswith(name + ".")
        )
        lines.append("")
    lines.extend(
        [
            "## 风险提示",
            "",
            *[f"- {risk}" for risk in dict.fromkeys(risks)],
            "",
            "仅供课程研究，历史业绩不代表未来表现。",
            "",
            "## 可复现说明",
            "",
            f"快照 `{data_info['snapshot_id']}`，报告模式 {mode}。完整研究请求如下。",
            "",
            "```json",
            json.dumps(request, ensure_ascii=False, indent=2),
            "```",
        ]
    )
    return "\n".join(lines), mode, detail, facts
