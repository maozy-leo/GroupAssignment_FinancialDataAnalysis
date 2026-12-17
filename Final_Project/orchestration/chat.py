"""Research coordinator and public conversation API for the UI and CLI."""

from __future__ import annotations

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import logging
from pathlib import Path
import re

import pandas as pd

from workspace import DEFAULT_HOME, Workspace
from workspace.artifacts import ArtifactContext
from workspace.conversations import ConversationStore, stop_tasks

from .assessment import Commentary, ReportAgent, ReviewerAgent, summaries
from .coding import nominate
from .design import Design, PlannerAgent
from .model import Model
from .scheduler import Scheduler


RUNS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="conversation")
MAX_ROUNDS = 2
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StudyInput:
    """Immutable design with a prior experiment from the same conversation only."""

    design: Design
    question: str
    prior: dict | None


def _followup(question: str) -> bool:
    if re.search("调整|增加|加入|再做|设为|重新|改为|改成|换成", question):
        return False
    if re.search("上次|刚才|这次|刚刚|第.+次", question) and not re.search("更换|改|重新|再跑", question):
        return True
    if re.search(r"\d{6}|近.+年|\d{4}-|\d+/\d+|改|换|重新|回测|增加|比较|加入|调整|再做", question):
        return False
    return bool(re.search(r"哪天|哪一天|何时|什么时候|为什么|解释|如何理解|多少|上次|刚才|结论|依据", question))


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
    if "回撤" in question:
        for task in prior["tasks"]:
            for result in task["results"]:
                label = f"{task['industry']} · " if task.get("industry") else ""
                for ref in result["artifacts"]:
                    if ref["type"] in {"equity_curve", "comparison_equity"}:
                        table = context.read_table(ref["id"]).set_index("date")
                        title = label + result["summary"].split(" · ")[0]
                        lines.extend(_drawdowns(table, title))
        if len(lines) > 2:
            return "\n".join(lines)

    response = model.decide(
        "Research",
        "仅基于已有结果回答追问，信息不足时说明缺少什么。不要添加链接或图片。",
        {"question": question, "evidence": summaries(prior["tasks"]), "review": prior["review"]},
        Commentary,
    )
    if response:
        lines.append(response.text)
    else:
        lines.append("以下是已核验的结果摘要。只有已计算的指标可供核对。")
        lines.append(prior["content"])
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
        drawdown = curve / curve.cummax().clip(lower=1) - 1
        day = drawdown.idxmin().date()
        label = title if name == "equity" else f"{title} · {name}"
        lines.append(f"- {label}，最大回撤为 **{drawdown.min():.2%}**，首次出现在 {day}。")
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
        self.reviewer = ReviewerAgent(model)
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
            item for item in messages[:-2]
            if item.get("status") == "succeeded" and item.get("design")
        ]
        reviewed = studies[-1] if studies else None
        if reference := re.search(r"第([一二两三四五六七八九]|\d+)次(?:研究|实验|回测)?", question):
            number = reference[1].replace("两", "二")
            index = int(number) if number.isdigit() else "一二三四五六七八九".index(number) + 1
            if not 1 <= index <= len(studies):
                return f"本对话目前有 {len(studies)} 次已通过审查的研究，请核对序号。"
            reviewed = studies[index - 1]
        if _followup(question):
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
            return "可以研究行情、策略、因子、组合风险和事件。试试 **回测贵州茅台近三年的双均线策略**。"

        previous = next((
            item["design"] for item in reversed(messages[:-2])
            if item.get("design") and item.get("status") != "cancelled"
        ), {})
        if len(messages) >= 4 and messages[-3].get("clarification"):
            question = f"{messages[-3]['clarification']}\n{question}"[-4000:]
        if reference and reviewed:
            previous = reviewed["design"]
        try:
            design, source = self.planner.plan(question, previous)
        except ValueError as error:
            if "请提供股票池" in str(error) or "DID 需要" in str(error):
                reply["clarification"] = question
                return "请补充处理组、对照组和干预日期。" if "DID" in str(error) else (
                    "请补充要研究的证券代码或简称，例如 **600519.SH、000858.SZ**。"
                )
            raise
        reply.update(design=design.model_dump(), planner=source)
        return self._study(conversation_id, reply, StudyInput(design, question, reviewed))


    def _study(self, conversation_id: str, reply: dict, study: StudyInput) -> str:
        """Schedule a research plan and allow independent review before reporting.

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
        for number in range(1, MAX_ROUNDS + 1):
            scheduler.run(
                design,
                question,
                reply,
                number,
            )
            failures = [node for node in reply["tasks"] if node["status"] == "FAILED"]
            if failures:
                task = failures[0]
                error = task["results"][-1]["error"] if task["results"] else {}
                detail = error.get("message", task.get("error", "缺少计算结果"))
                raise ValueError(f"{task['goal']}。{detail}")
            reply["content"] = "正在审查数据、计算与方法…"
            checkpoint()
            context = ArtifactContext(self.workspace, reply["artifacts"])
            decision = self.reviewer.review(question, reply, context)
            reply["review"].append(decision.note)
            if cancelled():
                raise CancelledError
            if decision.supplement and number < MAX_ROUNDS:
                scheduler.pin(reply)
                design = self.planner.compose(design.scope, [decision.supplement], question)
                continue
            if not decision.approved or decision.supplement:
                raise ValueError(f"审查尚未通过。{decision.note}")
            for task in reply["tasks"]:
                for item in task["results"]:
                    if item["tool"] == "execute_python":
                        ref = nominate(item, context, reply["review"])
                        reply["artifacts"].append(ref)
                        item["artifacts"].append(ref)
                        item["summary"] = "自定义算法已通过测试与研究审查，候选工具待人工审核"
            return self.reporter.write(question, design.scope, reply)
        raise ValueError("已达到本次补充实验上限")


class ChatService:
    """Persistent multi-turn research with one active run per independent thread."""

    def __init__(self, home: Path = DEFAULT_HOME, model: Model | None = None) -> None:
        self.workspace = Workspace(home)
        self.store = ConversationStore(self.workspace.database)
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


    def submit(self, conversation_id: str, text: str) -> str:
        """Reserve a conversation and schedule a background exchange.

        Args:
            conversation_id: Existing conversation to continue.
            text: User's research question.

        Returns:
            Exchange run ID, immediately available for polling.
        """
        reply = self.store.begin(conversation_id, text)
        RUNS.submit(self._respond, conversation_id, reply)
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
        self._respond(conversation_id, reply)
        return reply


    def _respond(self, conversation_id: str, reply: dict) -> None:
        try:
            content = self.agent.respond(conversation_id, reply)
            if self.store.cancelled(conversation_id):
                raise CancelledError
            reply.update(status="succeeded", content=content)
        except CancelledError:
            reply.update(status="cancelled", content="本轮研究已取消，已完成的任务仍可复查。")
        except (ValueError, FileNotFoundError) as error:
            reply.update(status="failed", content=f"研究未完成。{error}")
        except Exception:
            LOGGER.exception("Research exchange failed, run %s", reply["run_id"])
            reply.update(status="failed", content="研究进程异常，已保留运行记录。")
        finally:
            stop_tasks(reply, reply["status"])
            self.store.save(conversation_id, reply)
