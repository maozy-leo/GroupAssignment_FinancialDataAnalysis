"""Select observations and proposed follow-ups without generating numerical results."""

from __future__ import annotations

import re

from pydantic import Field

from research_tools.contracts import StrictModel

from .report_tables import LABELS, metric_text


MAX_SOURCES = 48
FOLLOWUP_INSTRUCTION = (
    "在 suggestions 给出一至两项尚未开展、能用现有数据完成的后续实验。"
    "每项从 sources 选整数 source 和该来源中实际存在的 metric 键名，由系统引用实测值。"
    "每项只提一个新问题。title 用 15 字以内短标题，reason 用 40 字以内说明疑问，"
    "不重述数值或断言比较方向。method 用 100 字以内写可直接发送的独立实验要求，"
    "criterion 用 50 字以内写比较方法和判断标准。不要抄写已有实验、指标表和证券代码清单。"
    "不重复已做的工作，不声称已经验证，不给交易建议，不含链接、Markdown。"
    "若用户限制只给结果、明确不要建议或没有可行的验证方法，则填空列表。"
)
NO_SUGGESTIONS = re.compile(
    r"(?:不要|无需|不用|不必|不需要|不提供).{0,6}建议"
    r"|(?:仅|只)(?:要|给|返回|输出)(?:我|出)?(?:数值|数字|结果|答案)"
)
UNSAFE_TEXT = re.compile(r"[\n\r<>\[\]\x60#]|https?://|www\.", re.I)


class MetricRef(StrictModel):
    """Reference one measurement, distinguishing calls with identical task IDs."""

    source: int
    metric: str


class Suggestion(MetricRef):
    """Describe a new test motivated by one existing result."""

    title: str = Field(max_length=60)
    reason: str = Field(max_length=200)
    method: str = Field(max_length=400)
    criterion: str = Field(max_length=200)


class ReportSelection(StrictModel):
    """Qualitative interpretation and ordered references for a numerical answer."""

    text: str = Field(max_length=1200)
    highlights: list[MetricRef] = Field(default_factory=list, max_length=8)
    suggestions: list[Suggestion] = Field(default_factory=list, max_length=2)


def qualitative(text: str) -> str:
    """Keep qualitative sentences, discarding unsupported quantities and links.

    Args:
        text: Model interpretation of reviewed evidence.

    Returns:
        Safe sentences, permitting the conventional name of the F1 score.
    """
    return "".join(
        part.strip() for part in re.split(r"(?<=[。！？])", text.strip())
        if not UNSAFE_TEXT.search(part) and not re.search(r"[\d%％]", part.replace("F1", ""))
    )


class ReportEvidence:
    """Bind report references to a single exchange or a selected set of studies."""

    def __init__(self, studies: dict[int | None, list[dict]]) -> None:
        self.sources: dict[int, tuple[int | None, dict]] = {}
        for number, items in studies.items():
            for item in items:
                if item["tool"] in {"prepare_dataset", "select_industry"} or not item["metrics"]:
                    continue
                if item["tool"] == "inspect_dataset" and len(items) > 1:
                    continue
                self.sources[len(self.sources) + 1] = (number, item)


    def catalog(self) -> list[dict]:
        """Expose per-call identifiers without disclosing artifacts or raw data.

        Returns:
            A bounded source list for the reporting model.
        """
        return [
            {
                "source": source,
                "study": number,
                "task": item["task_id"],
                "tool": item["tool"],
                "parameters": item.get("parameters", {}),
                "metrics": {k: v for k, v in item["metrics"].items() if v is not None},
            }
            for source, (number, item) in self.sources.items() if source <= MAX_SOURCES
        ]


    def _citation(self, ref: MetricRef) -> str:
        if ref.source not in self.sources or ref.source > MAX_SOURCES:
            return ""
        number, item = self.sources[ref.source]
        if item["metrics"].get(ref.metric) is None:
            return ""
        label = metric_text(item, ref.metric)
        if UNSAFE_TEXT.search(label):
            return ""
        prefix = f"研究 {number} · " if number else ""
        return f"{prefix}{label}（{item['task_id']}）"


    def headlines(self, question: str, choice: ReportSelection | None) -> list[str]:
        """Resolve the requested answers locally, never trusting model-supplied numbers.

        Args:
            question: User request for the displayed report.
            choice: Optional model selection.

        Returns:
            Verified observations, falling back to explicit metric names.
        """
        refs = choice.highlights if isinstance(choice, ReportSelection) else []
        titles = dict.fromkeys(value for ref in refs if (value := self._citation(ref)))
        if not titles:
            for source, (_, item) in self.sources.items():
                for key in item["metrics"]:
                    if key in question or LABELS.get(key, key) in question:
                        if value := self._citation(MetricRef(source=source, metric=key)):
                            titles[value] = None
        # Allow the three standard scores across all three forecast horizons.
        return list(titles)[:9]


    def cards(self, question: str, proposals: list[Suggestion]) -> list[dict[str, str]]:
        """Build editable, evidence-linked drafts without executing any suggestion.

        Args:
            question: Current user request, including any output restrictions.
            proposals: Prospective tests proposed alongside the interpretation.

        Returns:
            Valid, distinct cards for the conversation and Markdown report.
        """
        if NO_SUGGESTIONS.search(question):
            return []
        cards = {}
        for proposal in proposals:
            evidence = self._citation(proposal)
            if not evidence:
                continue
            fields = (proposal.title, proposal.reason, proposal.method, proposal.criterion)
            if any(not field.strip() or UNSAFE_TEXT.search(field) for field in fields):
                continue
            if re.search(r"[\d%％]", proposal.reason.replace("F1", "")) or "%" in proposal.title:
                continue
            number, _ = self.sources[proposal.source]
            origin = f"第 {number} 次研究" if number else "上次研究"
            method = proposal.method.strip().rstrip("。")
            cards.setdefault(proposal.title.strip(), {
                "title": proposal.title.strip(),
                "reason": proposal.reason.strip(),
                "prompt": f"基于{origin}，{method}。{proposal.criterion.strip()}",
                "evidence": evidence,
            })
        return list(cards.values())


def finish_report(lines: list[str], reply: dict, cards: list[dict[str, str]]) -> str:
    """Keep downloadable Markdown and editable follow-up cards in sync.

    Args:
        lines: Locally composed research report.
        reply: Exchange being published.
        cards: Validated follow-up suggestions for these sources.

    Returns:
        Full Markdown, including suggested methods and decision criteria.
    """
    reply.pop("suggestions", None)
    if cards:
        reply["suggestions"] = cards
        lines.extend(["", "### 后续研究建议", ""])
        for card in cards:
            lines.extend([
                f"**{card['title']}**　{card['reason']}",
                "",
                f"依据　{card['evidence']}",
                "",
                card["prompt"],
                "",
            ])
    return "\n".join(lines).rstrip()
