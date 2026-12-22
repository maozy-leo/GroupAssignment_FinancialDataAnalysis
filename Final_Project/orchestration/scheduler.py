"""Bounded DAG scheduler with a single writer and per-task artifact capabilities."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait

from research_tools import ToolResult
from workspace import Workspace
from workspace.artifacts import ArtifactContext

from .budget import BudgetExceeded
from .design import Design, Task
from .market_plans import MARKET_METHODS
from .model import Model
from .operators import Assignment, DataAgent, ToolAgent
from .report_tables import method_label


class Scheduler:
    """Advance independent branches concurrently. Only the coordinator checkpoints."""

    def __init__(
        self,
        workspace: Workspace,
        model: Model,
        checkpoint: Callable[[], None],
        cancelled: Callable[[], bool],
    ) -> None:
        self.workspace = workspace
        self.data = DataAgent()
        self.tools = ToolAgent(model)
        self.checkpoint = checkpoint
        self.cancelled = cancelled
        self.snapshots: dict[str | None, dict] = {}


    def pin(self, reply: dict) -> None:
        """Offer compatible snapshots for a subsequent experiment in this thread.

        Args:
            reply: Earlier verified checkpoint or a round awaiting extra experiments.

        Returns:
            None. Input configuration is checked again by DataAgent before use.
        """
        for task in reply["tasks"]:
            for result in task["results"]:
                if result["tool"] in {"select_industry", "prepare_dataset"} and result["status"] == "success":
                    pinned = self.snapshots.setdefault(task.get("industry"), {})
                    pinned[result["tool"]] = result


    @staticmethod
    def _ready(nodes: dict[str, dict]) -> None:
        for node in nodes.values():
            if node["status"] != "PENDING":
                continue
            states = {nodes[parent]["status"] for parent in node["parents"]}
            if states.intersection({"FAILED", "BLOCKED", "CANCELLED"}):
                node["status"] = "BLOCKED"
            elif states <= {"SUCCEEDED"}:
                node["status"] = "READY"


    @staticmethod
    def _grants(node: dict, nodes: dict[str, dict]) -> list[dict]:
        """Collect only transitive parents, never siblings or another conversation.

        Args:
            node: Ready DAG node.
            nodes: Nodes in this round.

        Returns:
            Immutable artifact references allowed for this task.
        """
        pending = set(node["parents"])
        visited = set()
        grants = []
        while pending:
            key = pending.pop()
            visited.add(key)
            for result in nodes[key]["results"]:
                grants.extend(result["artifacts"])
            pending.update(set(nodes[key]["parents"]) - visited)
        return grants


    def _finish(self, future: Future, node: dict, reply: dict) -> None:
        try:
            results: list[ToolResult] = future.result()
            node["results"] = [item.model_dump(mode="json") for item in results]
            if any(item.tool == "execute_python" for item in results):
                node["agent"] = "Code"
            known = {ref["id"] for ref in reply["artifacts"]}
            for item in results:
                for reference in item.artifacts:
                    if reference.id not in known:
                        label = f"{node['industry']} · " if node.get("industry") else ""
                        if item.tool in {"transaction_cost_test", "stress_test"}:
                            label += item.summary.split(" · ")[0] + " · "
                        if item.tool == "train_predictor":
                            label += f"{item.provenance['parameters']['horizon']} 日 · "
                        if item.tool in MARKET_METHODS:
                            label += method_label(item.tool, item.provenance["parameters"]) + " · "
                        if event := item.provenance.get("event_label"):
                            label += f"{event} · "
                        reply["artifacts"].append({
                            **reference.model_dump(),
                            "caption": label,
                            "task_id": item.task_id,
                        })
                        known.add(reference.id)
            node["status"] = "SUCCEEDED" if results and not results[-1].error else "FAILED"
        except (BudgetExceeded, CancelledError):
            raise
        except Exception as error:
            node["status"] = "FAILED"
            node["error"] = str(error) if isinstance(error, ValueError) else type(error).__name__


    def run(
        self,
        design: Design,
        question: str,
        reply: dict,
        round_number: int,
    ) -> None:
        """Execute a validated graph and retain every attempted node in its round.

        Args:
            design: Acyclic methodological plan.
            question: Current conversation question.
            reply: Mutable assistant checkpoint, owned by the coordinator.
            round_number: One-based review cycle.

        Returns:
            None. Every transition is published before downstream scheduling.
        """
        tasks: dict[str, Task] = {task.id: task for task in design.tasks}
        nodes = {
            key: {
                **task.model_dump(),
                "round": round_number,
                "agent": task.agent,
                "status": "PENDING",
                "results": [],
            }
            for key, task in tasks.items()
        }
        reply["tasks"].extend(nodes.values())
        reply["content"] = f"正在执行第 {round_number} 轮研究…"
        self.checkpoint()
        running: dict[Future, dict] = {}
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="study") as pool:
            while True:
                if self.cancelled():
                    for future in running:
                        future.cancel()
                    raise CancelledError
                if budget := getattr(self.tools.model, "budget", None):
                    budget.admit()
                self._ready(nodes)
                self.checkpoint()
                for key, node in nodes.items():
                    if node["status"] != "READY" or len(running) >= 3:
                        continue
                    job = Assignment(
                        run_id=reply["run_id"],
                        task_id=f"r{round_number}.{key}",
                        task=tasks[key],
                        question=question,
                        design=design,
                        context=ArtifactContext(
                            self.workspace,
                            self._grants(node, nodes),
                            run_id=reply["run_id"],
                        ),
                        snapshot=(
                            self.snapshots.get(node.get("industry")) if node["agent"] == "Data" else None
                        ),
                    )
                    agent = self.data if node["agent"] == "Data" else self.tools
                    node["status"] = "RUNNING"
                    running[pool.submit(agent.run, job)] = node
                self.checkpoint()
                if not running:
                    if any(node["status"] == "PENDING" for node in nodes.values()):
                        continue
                    return
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    self._finish(future, running.pop(future), reply)
                self.checkpoint()
