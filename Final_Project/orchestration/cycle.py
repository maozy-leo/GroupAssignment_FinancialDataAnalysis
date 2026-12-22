"""Persistent, evidence-driven research lifecycle for an online exchange."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from functools import partial
import re

from pydantic import ValidationError

from workspace import Workspace
from workspace.artifacts import ArtifactContext
from workspace.conversations import ConversationStore

from .assessment import ReportAgent, summaries
from .budget import Budget, BudgetExceeded
from .coding import nominate
from .design import Design, PlannerAgent, Task
from .inquiry import Proposal, Verdict, challenge, redirect
from .model import Model
from .scheduler import Scheduler


def eligible(reply: dict) -> dict:
    """Filter failed attempts out of reports, memories, checks and nominations.

    Args:
        reply: Complete research checkpoint, including excluded attempts.

    Returns:
        Shallow view retaining shared audit and artifact lists.
    """
    tasks = [task for task in reply["tasks"] if not task.get("excluded")]
    active = {**reply, "tasks": tasks}
    if tasks and tasks[0].get("round", 1) != 1 and reply.get("design"):
        # Use the repaired method for parameter-only reruns. Preserve the
        # original design in the persisted audit history.
        replacements = [
            {key: value for key, value in node.items() if key in Task.model_fields}
            for node in tasks if node["round"] == tasks[0]["round"]
        ]
        active["design"] = {**reply["design"], "tasks": replacements}
    return active


def publish(reply: dict, context: ArtifactContext) -> None:
    """Nominate approved code without changing the registered tool catalog.

    Args:
        reply: Reviewed exchange with eligible results.
        context: Application-owned artifact publisher.

    Returns:
        None. Appends nomination references to the exchange.
    """
    for task in reply["tasks"]:
        for item in task["results"]:
            if item["tool"] == "execute_python":
                ref = nominate(item, context, reply["review"])
                reply["artifacts"].append(ref)
                item["artifacts"].append(ref)
                item["summary"] = "自定义算法已通过测试与研究审查，候选工具待人工审核"


def check_execution(tasks: list[dict]) -> None:
    """Propagate failed DAG branches before checking numerical evidence.

    Args:
        tasks: All the tasks in the current attempt.

    Returns:
        None if every branch completed.
    """
    for task in tasks:
        if task["status"] == "FAILED":
            error = task["results"][-1].get("error") if task["results"] else None
            detail = (error or {}).get("message", task.get("error", "缺少计算结果"))
            raise ValueError(f"{task['goal']}。{detail}")


class ResearchCycle:
    """Keep all mutable research state, credentials and budgets exchange-local."""

    def __init__(
        self,
        workspace: Workspace,
        model: Model,
        store: ConversationStore,
        conversation_id: str,
        reply: dict,
        question: str,
    ) -> None:
        self.workspace = workspace
        self.model = model
        self.reply = reply
        self.question = question
        self.save: Callable[[], None] = partial(store.save, conversation_id, reply)
        if model.budget is None:
            raise ValueError("在线研究未绑定本次预算")
        self.budget: Budget = model.budget
        self.state = {
            "goal": question,
            "rounds": [],
            "limits": asdict(self.budget.limits),
            "usage": self.budget.usage(),
            "stop_reason": "",
        }
        reply["research_state"] = self.state
        self.planner = PlannerAgent(model)
        self.prior_evidence: list[dict] = []
        self.scheduler = Scheduler(
            workspace,
            model,
            self.checkpoint,
            self.budget.cancelled,
        )


    def checkpoint(self, message: str = "") -> None:
        if message:
            self.reply["content"] = message
        self.state["usage"] = self.budget.usage()
        self.save()


    def _context(self, *, include_evidence: bool = True) -> dict:
        """Assemble the decision context without prior scripts or file grants.

        Args:
            include_evidence: Omit summaries when the reviewer will verify them first.

        Returns:
            A bounded record of hypotheses, methods, observations and gaps.
        """
        return {
            **self.state,
            "usage": self.budget.usage(),
            "design": self.reply.get("design", {}),
            "prior_evidence": self.prior_evidence,
            **({"evidence": summaries(self.reply["tasks"])} if include_evidence else {}),
        }


    def _plan(self, proposal: Proposal, previous: dict) -> Design:
        """Freeze the current calculation or experiment before starting the task graph.

        Args:
            proposal: Research direction for this round.
            previous: Selected previous study in this conversation.

        Returns:
            Graph with validated dependencies and a recorded tool route.
        """
        rounds = self.state["rounds"]
        if proposal.mode != self.state["mode"]:
            raise ValueError("后续计划改变了原始任务类型")
        entry = {
            **proposal.model_dump(exclude={"mode", "requirements"}),
            "number": len(rounds) + 1,
            "decision": "",
            "review": "",
            "unresolved": [],
            "evidence": [],
            "fulfilled": [],
        }
        rounds.append(entry)
        self.checkpoint(
            "正在核对计算口径和所需数据…"
            if self.state["mode"] == "calculation"
            else f"正在设计第 {len(rounds)} 轮实验与验证标准…"
        )
        design = self.planner.adapt(self.question, previous, self._context())
        self.budget.admit(tasks=len(design.tasks))
        self.reply.setdefault("design", design.model_dump())
        self.reply["planner"] = "模型规划"
        if design.scope.model_dump() != self.reply["design"]["scope"]:
            raise ValueError("补充实验改变了冻结的研究范围")
        return design


    def _evaluate(self, design: Design) -> Verdict:
        """Quarantine an entire defective round before requesting a replacement.

        Args:
            design: A validated method graph.

        Returns:
            Independent decision or a local veto that the reviewer cannot override.
        """
        number = len(self.state["rounds"])
        start = len(self.reply["tasks"])
        self.scheduler.run(
            design,
            self.question,
            self.reply,
            number,
        )
        tasks = self.reply["tasks"][start:]
        self.checkpoint("正在独立复核计算结果和交付要求…")
        context = self._artifacts()
        checked = eligible(self.reply)
        checked["review"] = []
        try:
            check_execution(tasks)
            self.budget.admit()
            verdict = challenge(
                self.model,
                checked,
                context,
                self._context(include_evidence=False),
            )
        except BudgetExceeded:
            raise
        except ValueError as error:
            detail = str(error)[:650] or "无法独立核验"
            verdict = Verdict(
                decision="repair",
                review=detail,
                evidence=[],
                fulfilled=[],
                unresolved=[detail],
                next_experiment="按错误诊断修正实现并重做本轮全部实验，不得改变原始判定条件。",
            )
        if verdict.decision in {"repair", "stop"}:
            for task in tasks:
                task["excluded"] = True
        else:
            self.reply["review"] = checked["review"]
        return verdict


    def _artifacts(self) -> ArtifactContext:
        return ArtifactContext(self.workspace, self.reply["artifacts"], run_id=self.reply["run_id"])


    def run(self, initial: Proposal, previous: dict, prior: dict | None) -> str:
        """Iterate until evidence is accepted, progress stalls or a budget is spent.

        Args:
            initial: Requested deliverables and the initial method.
            previous: Prior design for inheritance.
            prior: Prior approved exchange, if any.

        Returns:
            An evidence-linked report only after an explicit independent approval.
        """
        self.state.update(mode=initial.mode, requirements=initial.requirements)
        if prior:
            if not re.search("重新取数|刷新数据|最新数据", self.question):
                self.scheduler.pin(prior)
            self.state["prior_run"] = prior["run_id"]
            self.prior_evidence = [
                {**item, "task_id": f"prior.{item['task_id']}"}
                for item in summaries(prior["tasks"])
                if item["tool"] not in {"inspect_dataset", "select_industry", "prepare_dataset"}
            ][:24]
        rounds = self.state["rounds"]
        try:
            while True:
                self.budget.admit(rounds=1)
                proposal = initial if not rounds else redirect(self.model, self._context())
                design = self._plan(proposal, previous)
                verdict = self._evaluate(design)
                rounds[-1].update(verdict.model_dump())
                self.checkpoint("正在根据复核意见判断证据是否充分…")
                self.budget.admit()
                if verdict.decision == "accept":
                    checked = eligible(self.reply)
                    checked["review"].append(verdict.review)
                    checked["prior_evidence"] = self.prior_evidence
                    content = ReportAgent(self.model).write(self.question, design.scope, checked)
                    publish(checked, self._artifacts())
                    if cards := checked.get("suggestions"):
                        self.reply["suggestions"] = cards
                    self.state["stop_reason"] = "独立审查通过，证据足以回答当前问题"
                    return content
                if verdict.decision == "stop":
                    raise ValueError(verdict.review)
                if len(rounds) > 1 and all(r["decision"] == "repair" for r in rounds[-2:]):
                    raise ValueError(f"修复后仍未通过审查。{verdict.review}")
                self.scheduler.pin(eligible(self.reply))
        except ValidationError:
            raise
        except ValueError as error:
            self.state["stop_reason"] = str(error)
            gaps = rounds[-1]["unresolved"] if rounds else []
            if gaps and not any(gap in str(error) for gap in gaps):
                raise ValueError(f"{error}。尚未解决：{'；'.join(gaps)}") from error
            raise
        finally:
            self.state["usage"] = self.budget.usage()
