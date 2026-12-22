"""Research coordinator and public conversation API for the UI and CLI."""

from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from functools import partial
import logging
from pathlib import Path
import re

import pandas as pd
from pydantic import ValidationError

from workspace import DEFAULT_HOME, Workspace
from workspace.artifacts import ArtifactContext
from workspace.conversations import ConversationStore, stop_tasks

from .assessment import ReportAgent, ReviewerAgent, summaries
from .budget import Budget
from .cycle import ResearchCycle, check_execution, eligible
from .design import CHANGE_VALUE, Design, PlannerAgent
from .findings import ReportEvidence, ReportSelection, qualitative
from .inquiry import direct
from .model import Model
from .report_tables import render_sections
from .scheduler import Scheduler


RUNS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="conversation")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StudyInput:
    """Immutable design with a prior experiment from the same conversation only."""

    design: Design
    question: str
    prior: dict | None


NEW_EXPERIMENT = re.compile(
    rf"{CHANGE_VALUE}|调整|增加|加入|再做|设为|重新|再[跑测算]|改用|换用|仅把|只把"
)
ORDINAL = re.compile(r"第\s*([一二两三四五六七八九十]|\d+)\s*[次轮份]")


def _followup(question: str, has_prior: bool = True) -> bool:
    if NEW_EXPERIMENT.search(question):
        return False
    if re.search(r"上次|刚才|这次", question) or ORDINAL.search(question):
        return True
    if not has_prior or re.search(r"\d{6}|近.+年|\d{4}-|\d+/\d+|改|换|回测|比较", question):
        return False
    return bool(re.search(r"哪天|哪一天|何时|什么时候|为什么|解释|如何理解|多少|刚才|结论|依据", question))


def _references(question: str) -> list[int]:
    """Parse explicit study numbers in order, without counting follow-ups.

    Args:
        question: The current message in one conversation.

    Returns:
        Distinct one-based study numbers, or an empty list for implicit selection.
    """
    numbers = []
    for token in ORDINAL.findall(question):
        token = token.replace("两", "二")
        numbers.append(int(token) if token.isdigit() else "一二三四五六七八九十".index(token) + 1)
    return list(dict.fromkeys(numbers))


def _is_summary(question: str) -> bool:
    """Recognize a request to synthesize past evidence without executing new experiments."""
    intent = re.search(r"(?:最终|完整|综合|正式|汇总|总结|撰写|整理|生成|输出|写一份).{0,12}报告", question)
    history = re.search(r"本对话|上述|以上|此前|前面|刚才|这几|两[轮次]|所有结果|上面|前[两三四五]轮", question)
    if NEW_EXPERIMENT.search(question) and not re.search("不(?:要|用|再|必)?重新", question):
        return False
    if intent and (history or ORDINAL.search(question)):
        return True
    if re.search(r"\d{6}|\d{4}-\d{2}|回测.{0,12}策略|训练模型|定制", question):
        return False
    return bool(intent or (history and re.search("汇总|总结|综合|对比|比较", question)))


def _answer(
    question: str,
    prior: dict,
    workspace: Workspace,
    model: Model,
) -> str:
    """Answer a follow-up using the most recent reviewed evidence in this thread.

    Args:
        question: User's follow-up.
        prior: Previous successful research exchange.
        workspace: Shared physical storage, accessed with explicit grants.
        model: Optional qualitative interpretation.

    Returns:
        Evidence-based Markdown answer with no new computation on market data.
    """
    context = ArtifactContext(workspace, prior["artifacts"])
    lines = [f"根据本对话的研究 `{prior['run_id'][:8]}`", ""]
    if "回撤" in question and not re.search("为什么|原因|波动|如何|解释|差异|风险贡献", question):
        for task in prior["tasks"]:
            for result in task["results"]:
                if result["tool"] in {"transaction_cost_test", "stress_test", "parameter_sensitivity"}:
                    if not re.search("成本|压力|敏感|倍", question):
                        continue
                label = f"{task['industry']} · " if task.get("industry") else ""
                for ref in result["artifacts"]:
                    if ref["type"] in {"equity_curve", "comparison_equity"}:
                        table = context.read_table(ref["id"]).set_index("date")
                        title = label + result["summary"].split(" · ")[0]
                        if "样本外" in question and "segment" in table:
                            table = table.loc[table["segment"] == "OOS"]
                            title += " · 样本外"
                        elif "样本外" in question and result["tool"] != "evaluate_allocation":
                            continue
                        lines.extend(_drawdowns(table, title))
        if len(lines) > 2:
            return "\n".join(lines)

    evidence = summaries(prior["tasks"])
    sources = ReportEvidence({prior.get("study_number"): evidence})
    comparisons = []
    if any(item["tool"] == "transaction_cost_test" for item in evidence):
        comparisons = render_sections([
            {**task, "results": costs} for task in prior["tasks"]
            if (costs := [item for item in task["results"] if item["tool"] == "transaction_cost_test"])
        ])
    response = model.decide(
        "Research",
        "仅基于已有结果回答追问，信息不足时说明缺少什么。不要添加链接或图片。"
        "需要数值时在 highlights 选择 sources 内的 source 整数及 metric 键名。系统引用原始数值。"
        "若涉及成本，系统将另附本地核算表。text 只解释局限与口径，不复述数字或排序。"
        "本轮只回答追问，suggestions 留空。",
        {
            "question": question,
            "evidence": evidence,
            "review": prior["review"],
            "comparisons": comparisons,
            "sources": sources.catalog(),
        },
        ReportSelection,
    )
    observations = sources.headlines(question, response)
    explanation = qualitative(response.text) if response else ""
    if comparisons and re.search("成本|摩擦|滑点|佣金", question):
        lines.extend(comparisons)
        lines.extend(dict.fromkeys(note for item in evidence for note in item["warnings"]))
    elif observations:
        lines.extend(f"- {value}" for value in observations)
    elif not explanation:
        lines.append("以下是已核验的结果摘要。只有已计算的指标可供核对。")
        lines.append(prior["content"].partition("\n### 后续研究建议\n")[0])
    if explanation:
        lines.extend(["", explanation])
    return "\n".join(lines)


def _drawdowns(table: pd.DataFrame, title: str) -> list[str]:
    """Find the first minimum of each drawdown path relative to initial capital.

    Args:
        table: Dated daily ledger or comparison curves [sessions, fields].
        title: Industry and research label.

    Returns:
        Markdown bullets for the corresponding curves.
    """
    lines = []
    columns = ["equity"] if "equity" in table else list(table)
    for name in columns:
        curve = table[name]
        if name == "equity" and "strategy_return" in table:
            curve = (1 + table["strategy_return"]).cumprod()
        if curve.empty:
            continue
        drawdown = curve / curve.cummax().clip(lower=1) - 1
        day = drawdown.idxmin().date()
        label = title if name == "equity" else f"{title} · {name}"
        lines.append(
            f"- {label}，累计收益 **{curve.iloc[-1] - 1:.2%}**，"
            f"最大回撤为 **{drawdown.min():.2%}**，首次出现在 {day}。"
        )
    return lines


class ResearchAgent:
    """Own the goal and bounded reviewer feedback loop for a single exchange."""

    def __init__(
        self,
        workspace: Workspace,
        model: Model,
        store: ConversationStore,
    ) -> None:
        self.workspace = workspace
        self.model = model
        self.store = store
        self.planner = PlannerAgent(model)
        self.reporter = ReportAgent(model)


    def respond(self, conversation_id: str, reply: dict) -> str:
        """Resolve this conversation's memory and coordinate independent research rounds.

        Args:
            conversation_id: The only conversation available to this coordinator.
            reply: Reserved message and run ID.

        Returns:
            Reviewed Markdown report, clarification or follow-up answer.
        """
        messages = self.store.get(conversation_id)["messages"]
        question = messages[-2]["content"]
        studies = [
            eligible(item) for item in messages[:-2]
            if item.get("status") == "succeeded" and item.get("design")
        ]
        if len(messages) >= 4 and messages[-3].get("clarification"):
            question = f"{messages[-3]['clarification']}\n{question}"[-4000:]
        questions = {item["run_id"]: item["content"] for item in messages if item["role"] == "user"}
        direction = None
        if getattr(self.model, "enabled", False) is True:
            history = [
                {
                    "number": number,
                    "question": questions[item["run_id"]][:600],
                    "methods": list(dict.fromkeys(
                        task["goal"] for task in item["tasks"] if task["objective"] != "prepare"
                    ))[:6],
                }
                for number, item in enumerate(studies, 1)
            ]
            direction = direct(self.model, question, history[-12:])
            if direction.action in {"clarify", "stop"}:
                if direction.action == "clarify":
                    reply["clarification"] = question
                return direction.message
        references = list(dict.fromkeys(direction.references)) if direction else _references(question)
        # A request to explain one previous result is an evidence lookup.
        # Comparing several strategies within that result does not add studies.
        if (
            direction and direction.action in {"answer", "summary"}
            and _followup(question, bool(studies))
            and re.search("解释|为什么|如何理解", question)
            and not re.search("汇总|综合|总结|报告|前两次|多次|所有研究", question)
        ):
            explicit = _references(question)
            if len(explicit) == 1 or (not explicit and "上次" in question):
                references = explicit
                direction = direction.model_copy(update={"action": "answer"})
        if any(number < 1 or number > len(studies) for number in references):
            return f"本对话目前有 {len(studies)} 次已通过审查的研究，请核对序号。"
        latest = references[0] - 1 if references else -1
        reviewed = studies[latest] if studies else None
        if direction:
            is_summary = direction.action == "summary" or (
                direction.action == "answer" and len(references) > 1
            )
        else:
            is_summary = _is_summary(question) or (
                len(references) > 1 and not NEW_EXPERIMENT.search(question)
            )
        if is_summary:
            if not studies:
                return "本对话还没有可汇总的研究。请先给出研究问题和样本范围。"
            selected = references or list(range(1, len(studies) + 1))
            sources = {}
            for number in selected:
                study = studies[number - 1]
                sources[number] = {**study, "question": questions[study["run_id"]]}
            return self._final_report(
                conversation_id,
                reply,
                sources,
                question,
            )
        is_followup = (
            direction.action == "answer" if direction else _followup(question, bool(studies))
        )
        if is_followup:
            if not reviewed:
                return "本对话还没有可核对的研究。请先给出标的、区间和研究问题。"
            reply["based_on"] = reviewed["run_id"]
            return _answer(
                question,
                reviewed,
                self.workspace,
                self.model,
            )
        if question.strip(" ！。？!?.") in {"你好", "帮助", "你能做什么", "hi", "hello"}:
            return "请说明标的、区间和需要的结果。我可以计算指标、设计并执行实验、核对结果，或汇总本对话的研究报告。"

        reply["study_number"] = len(studies) + 1
        previous = reviewed["design"] if reviewed else {}
        if not references and re.search("重试|再试一次", question) and len(messages) >= 4:
            previous = messages[-3].get("design", previous)
        if direction and direction.proposal:
            cycle = ResearchCycle(
                self.workspace,
                self.model,
                self.store,
                conversation_id,
                reply,
                question,
            )
            return cycle.run(direction.proposal, previous, reviewed)
        try:
            design = self.planner.plan(question, previous)
        except ValueError as error:
            if "请提供股票池" in str(error) or "DID 需要" in str(error):
                reply.pop("study_number", None)
                reply["clarification"] = question
                return "请补充处理组、对照组和干预日期。" if "DID" in str(error) else (
                    "请补充要研究的证券代码或简称。"
                )
            raise
        reply.update(design=design.model_dump(), planner="本地规划")
        return self._offline_study(conversation_id, reply, StudyInput(design, question, reviewed))


    def _final_report(
        self,
        conversation_id: str,
        reply: dict,
        sources: dict[int, dict],
        question: str,
    ) -> str:
        """Verify the selected evidence before composing a combined report.

        Args:
            conversation_id: Current conversation with an active exchange.
            reply: In-progress response receiving source IDs and suggestions.
            sources: Only previously reviewed studies from this conversation.
            question: Current request for a synthesis.

        Returns:
            The same text displayed in the UI and saved as a downloadable file.
        """
        reply["source_runs"] = [study["run_id"] for study in sources.values()]
        reply["content"] = f"正在核对 {len(sources)} 次研究的证据并撰写报告…"
        self.store.save(conversation_id, reply)
        refs = [ref for study in sources.values() for ref in study["artifacts"]]
        context = ArtifactContext(self.workspace, refs, run_id=reply["run_id"])
        for digest in dict.fromkeys(ref["id"] for ref in refs):
            context.read_file(digest)
        reply["review"].append(f"已复核 {len(sources)} 次研究的文件完整性，仅使用本对话已通过审查的结果。")
        return self.reporter.combine(question, sources, reply)


    def _offline_study(self, conversation_id: str, reply: dict, study: StudyInput) -> str:
        """Check built-in results locally, including any requested cost supplement.

        Args:
            conversation_id: Current conversation.
            reply: Exchange receiving checkpoints and evidence.
            study: Validated plan and optional prior snapshot.

        Returns:
            Reviewed research report.
        """
        design, question, reviewed = study.design, study.question, study.prior
        checkpoint = partial(self.store.save, conversation_id, reply)
        cancelled = partial(self.store.cancelled, conversation_id)
        scheduler = Scheduler(
            self.workspace,
            self.model,
            checkpoint,
            cancelled,
        )
        if reviewed and not re.search("重新取数|刷新数据|最新数据", question):
            scheduler.pin(reviewed)
        number = 1
        while True:
            scheduler.run(
                design,
                question,
                reply,
                number,
            )
            check_execution(reply["tasks"])
            reply["content"] = "正在审查数据、计算与方法…"
            checkpoint()
            context = ArtifactContext(self.workspace, reply["artifacts"], run_id=reply["run_id"])
            if ReviewerAgent.inspect(reply, context):
                raise ValueError("离线模式无法独立复核自定义代码")
            if cancelled():
                raise CancelledError

            completed = {node["objective"] for node in reply["tasks"]}
            if (
                number == 1
                and "backtest" in completed
                and "costs" not in completed
                and re.search("摩擦|成本翻倍", question)
            ):
                reply["review"].append("需补充交易成本压力检验")
                scheduler.pin(reply)
                design = self.planner.compose(design.scope, ["costs"], question)
                number += 1
                continue
            return self.reporter.write(question, design.scope, reply)


class ChatService:
    """Persistent multi-turn research with one active run per independent thread."""

    def __init__(self, home: Path = DEFAULT_HOME, model: Model | None = None) -> None:
        self.workspace = Workspace(home)
        self.store = ConversationStore(self.workspace.database)
        self._injected_model = model
        self.agent = ResearchAgent(self.workspace, model or Model(), self.store)


    def create(self) -> str:
        """Create a new thread.

        Returns:
            Empty conversation ID.
        """
        return self.store.create()


    def get(self, conversation_id: str) -> dict:
        """Resume an existing thread.

        Args:
            conversation_id: Thread identifier.

        Returns:
            Conversation metadata and ordered messages.
        """
        return self.store.get(conversation_id)


    def history(self) -> list[dict]:
        """List resumable threads.

        Returns:
            Available conversation labels, newest first.
        """
        return self.store.history()


    def delete(
        self,
        conversation_id: str,
        *,
        expected_updated_at: str | None = None,
    ) -> int:
        """Delete one inactive conversation and its exclusively owned files.

        Args:
            conversation_id: Existing conversation identifier.
            expected_updated_at: Optional timestamp of the user's confirmed version.

        Returns:
            Number of physical files removed, excluding shared and absent files.
        """
        return self.store.delete(
            conversation_id,
            self.workspace.objects,
            expected_updated_at=expected_updated_at,
        )


    def cancel(self, conversation_id: str) -> None:
        """Request cancellation of a single exchange.

        Args:
            conversation_id: Active conversation to stop.

        Returns:
            None. Running calculations stop at their next checkpoint.
        """
        self.store.cancel(conversation_id)


    def artifact(self, conversation_id: str, artifact_id: str) -> tuple[bytes, str]:
        """Read one immutable artifact authorized by this conversation.

        Args:
            conversation_id: Owning conversation.
            artifact_id: Content digest, never a path.

        Returns:
            Verified file contents and format.
        """
        messages = self.get(conversation_id)["messages"]
        grants = [ref for message in messages for ref in message["artifacts"]]
        return ArtifactContext(self.workspace, grants).read_file(artifact_id)


    def submit(
        self,
        conversation_id: str,
        text: str,
        *,
        api_key: str = "",
        model_name: str = "",
    ) -> str:
        """Reserve a conversation and schedule a background exchange.

        Args:
            conversation_id: Existing conversation to continue.
            text: User's research question.
            api_key: Optional DeepSeek credential held only during this request.
            model_name: Optional DeepSeek model override for this request.

        Returns:
            Exchange run ID, immediately available for polling.
        """
        # The web service outlives edits to .env. Resolve both defaults at
        # submission time and keep the resulting model fixed for the whole run.
        model = self._injected_model
        if model is None or api_key or model_name:
            model = Model(api_key, model_name)
        reply = self.store.begin(conversation_id, text)
        RUNS.submit(
            self._respond,
            conversation_id,
            reply,
            model,
        )
        return reply["run_id"]


    def run(self, conversation_id: str, text: str) -> dict:
        """Run a synchronous exchange using the same scheduling and persistence.

        Args:
            conversation_id: Existing conversation.
            text: User's question.

        Returns:
            Final assistant message, including failures.
        """
        reply = self.store.begin(conversation_id, text)
        self._respond(conversation_id, reply, self.agent.model)
        return reply


    def _respond(
        self,
        conversation_id: str,
        reply: dict,
        model: Model,
    ) -> None:
        try:
            if getattr(model, "enabled", False) is True:
                model = copy(model)
                model.budget = Budget(model.limits, partial(self.store.cancelled, conversation_id))
            agent = self.agent
            if model is not agent.model:
                agent = ResearchAgent(self.workspace, model, self.store)
            content = agent.respond(conversation_id, reply)
            if self.store.cancelled(conversation_id):
                raise CancelledError
            if reply.get("design") or reply.get("source_runs"):
                context = ArtifactContext(self.workspace, reply["artifacts"], run_id=reply["run_id"])
                report = context.save_artifact("final_report", content.encode(), "md")
                reply["artifacts"].append(report)
            reply.update(status="succeeded", content=content)
        except CancelledError:
            reply.update(status="cancelled", content="本轮研究已取消，已完成的任务仍可复查。")
        except ValidationError as error:
            diagnostic = error.errors(include_input=False, include_url=False)[0]
            reason = diagnostic["msg"].removeprefix("Value error, ")
            reply.update(status="failed", content=f"研究参数未通过校验。{reason}")
            if state := reply.get("research_state"):
                state["stop_reason"] = reply["content"]
        except (ValueError, FileNotFoundError) as error:
            reply.update(status="failed", content=f"研究未完成。{error}")
        except Exception:
            LOGGER.exception("Research exchange failed, run %s", reply["run_id"])
            reply.update(status="failed", content="研究进程异常，已保留运行记录。")
        finally:
            state = reply.get("research_state")
            if reply["status"] != "succeeded":
                reply.pop("suggestions", None)
                reply.pop("study_number", None)
                if state:
                    state["stop_reason"] = state["stop_reason"] or reply["content"]
            stop_tasks(reply, reply["status"])
            self.store.save(conversation_id, reply)
