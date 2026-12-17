"""Research runs with explicit dependencies, immutable artifacts and local review."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd

from financial_core.data import DATABASE
from research_tools import REGISTRY, Invocation, Plan, Tables, compile_plan
from research_tools.catalog import warmup_days
from research_tools.protocol import OPERATIONS, Request
from workspace import DEFAULT_HOME, Workspace

from .evidence import answer_from_tables
from .planner import normalize, propose
from .review import report, review


POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="research")
TERMINAL = {"succeeded", "failed", "blocked", "cancelled"}
LABELS = {
    "baseline": "持有基准",
    "compare": "双均线对比",
    "backtest": "策略回测",
    "predict": "时序预测",
    "st_enter": "ST 戴帽",
    "st_exit": "ST 摘帽",
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _implementation() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for module in ("financial_core", "execution", "research_tools", "orchestration"):
        for file in sorted((root / module).glob("*.py")):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
    return digest.hexdigest()


def _data_revision() -> str:
    stat = DATABASE.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns}"


def _metrics(tables: Tables) -> dict:
    if "metrics" not in tables:
        return {}
    values = tables["metrics"].iloc[0].to_dict()
    return {key: None if pd.isna(value) else value for key, value in values.items()}


def _task_key(call: Invocation, record: dict) -> str:
    """Fingerprint exact dependencies for selective reuse in child experiments.

    Args:
        call: Resolved invocation with the full study settings.
        record: Run record with committed parent artifacts and runtime versions.

    Returns:
        SHA-256 digest of the effective configuration, ignoring presentation choices.
    """
    node = call.node
    params = call.plan.model_dump(exclude={"plan_mode"})
    if node.tool == "signal.formula":
        params = {"formula": call.plan.formula}
    elif node.variant:
        params.update(variants=[node.variant.model_dump()], mode="backtest")
    signature = {
        "tool": node.tool,
        "version": REGISTRY[node.tool].version,
        "params": params,
        "inputs": {key: record["tasks"][key]["artifacts"] for key in node.parents},
        "implementation": record["implementation"],
        "environment": record["environment"],
    }
    raw = json.dumps(signature, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class ResearchService:
    """Run local financial studies from the same interface in Dash, tests and the CLI."""

    def __init__(self, home: Path = DEFAULT_HOME) -> None:
        self.workspace = Workspace(home)
        self._cancellations: dict[str, threading.Event] = {}
        self._lock = threading.Lock()


    @staticmethod
    def catalog() -> dict:
        """Discover the agent-facing request schema and the internal tool graph.

        Returns:
            JSON-compatible schema, callable operations by mode and available nodes.
        """
        return {
            "request_schema": Request.model_json_schema(),
            "operations": [
                {"tool": name, "mode": mode, "requires_formula": False}
                for mode, name in OPERATIONS.items()
            ] + [
                {
                    "tool": "strategy.signal_backtest",
                    "mode": "backtest",
                    "requires_formula": True,
                }
            ],
            "nodes": REGISTRY.catalog(),
        }


    def execute(self, payload: str | dict) -> dict:
        """Run a versioned tool request without invoking a language model.

        Args:
            payload: UTF-8 JSON text or a decoded request object.

        Returns:
            Experiment record with status, summaries and artifact references.

        Raises:
            ValueError: The request does not conform to the tool protocol.
        """
        if isinstance(payload, str):
            request = Request.model_validate_json(payload)
        else:
            request = Request.model_validate(payload)
        return self.run(
            "",
            request.params.model_dump(),
            request.parent_run_id,
        )


    def plan(self, query: str, params: dict) -> dict:
        """Translate a question into editable, validated parameters.

        Args:
            query: Nonempty natural-language research request.
            params: Current settings to retain when unspecified.

        Returns:
            A serializable plan, including its planning source.
        """
        return propose(query, params).model_dump()


    def get(self, run_id: str) -> dict:
        """Read the last checkpoint for a run ID, including logs and metrics."""
        return self.workspace.get(run_id)


    def history(self, limit: int = 20) -> list[dict]:
        """List at most limit recent runs, newest first."""
        return self.workspace.history(limit)


    def answer(self, run_id: str, question: str) -> str:
        """Look up an answer without generating a new experiment.

        Args:
            run_id: Completed experiment.
            question: A supported question about the saved data.

        Returns:
            Evidence-backed summary with the relevant task and table names.
        """
        return answer_from_tables(self.get(run_id), question, self.workspace.read)


    def table(
        self,
        run_id: str,
        task_id: str,
        name: str,
    ) -> pd.DataFrame:
        """Read an artifact through a stored reference rather than a path.

        Args:
            run_id: Existing experiment.
            task_id: Completed node of that experiment.
            name: Declared table name.

        Returns:
            A checksum-verified DataFrame [observations, fields].
        """
        record = self.get(run_id)
        try:
            reference = record["tasks"][task_id]["artifacts"][name]
        except KeyError as error:
            raise ValueError(f"该实验没有产物 {task_id}/{name}") from error
        return self.workspace.read(reference)


    def _create(
        self,
        query: str,
        params: dict,
        parent: str | None,
    ) -> dict:
        """Validate a new run and register its immutable execution inputs.

        Args:
            query: Display title or automatic planning request when params is empty.
            params: Explicit configuration takes precedence over free text.
            parent: Optional existing completed run ID.

        Returns:
            Initial JSON-compatible run state.
        """
        if parent and self.get(parent)["status"] != "succeeded":
            raise ValueError("只能从已完成的实验派生，请重新选择或清空历史记录")
        if not isinstance(query, str) or len(query) > 2000:
            raise ValueError("研究问题应为不超过 2000 字的文本")
        plan = normalize(params) if params else propose(query, {})
        compile_plan(plan)
        symbol = "" if plan.mode.startswith("st_") else plan.symbol
        record = {
            "run_id": uuid4().hex,
            "parent_run_id": parent,
            "created_at": _now(),
            "owner": os.getpid(),
            "query": query.strip() or f"{symbol} {LABELS[plan.mode]}".strip(),
            "plan_mode": plan.plan_mode,
            "params": plan.model_dump(),
            "status": "queued",
            "log": ["已校验研究参数和任务依赖"],
            "tasks": {},
            "review": [],
            "snapshot": {},
            "error": "",
            "report": "",
            "implementation": _implementation(),
            "environment": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "duckdb": duckdb.__version__,
            },
        }
        self.workspace.save(record)
        return record


    def submit(
        self,
        query: str,
        params: dict,
        parent_run_id: str | None = None,
    ) -> str:
        """Queue an experiment and return immediately after initial validation.

        Args:
            query: User's question or a blank title when using a form.
            params: Form values. An empty object requests language planning.
            parent_run_id: Successful experiment whose snapshot may be reused.

        Returns:
            Persistent run ID suitable for polling and cancellation.
        """
        record = self._create(
            query,
            params,
            parent_run_id,
        )
        run_id = record["run_id"]
        with self._lock:
            self._cancellations[run_id] = threading.Event()
        POOL.submit(self._execute, record)
        return run_id


    def run(
        self,
        query: str,
        params: dict,
        parent_run_id: str | None = None,
    ) -> dict:
        """Run the same workflow synchronously for scripts and tests.

        Args:
            query: Question or a display title.
            params: Explicit plan settings or an empty object for planning.
            parent_run_id: Optional record from which to fork.

        Returns:
            Final run with status, results, report and review.
        """
        record = self._create(
            query,
            params,
            parent_run_id,
        )
        self._execute(record)
        return record


    def cancel(self, run_id: str) -> None:
        """Request cooperative cancellation of an active task at the next checkpoint."""
        with self._lock:
            if run_id in self._cancellations:
                self._cancellations[run_id].set()


    def _load(self, task: dict) -> Tables:
        return {name: self.workspace.read(ref) for name, ref in task["artifacts"].items()}


    def _can_reuse(
        self,
        call: Invocation,
        parent: dict,
        key: str,
    ) -> bool:
        """Determine whether a parent node is reusable, independently of its label.

        Args:
            call: Requested computation and current plan.
            parent: Completed parent or an empty mapping.
            key: Dependency fingerprint, including all input artifact checksums.

        Returns:
            True for an identical deterministic task or compatible pinned slice.
        """
        previous = parent.get("tasks", {}).get(call.node.task_id)
        if not previous:
            return False
        if call.node.tool == "data.prepare":
            prior = parent["params"]
            plan = call.plan
            previous_range = (prior["symbol"], prior["start"], prior["end"])
            if (plan.symbol, plan.start, plan.end) != previous_range:
                return False
            return warmup_days(plan) == warmup_days(Plan.model_validate(prior))
        return previous["key"] == key and bool(call.node.parents)


    def _step(
        self,
        call: Invocation,
        record: dict,
        parent: dict,
    ) -> Tables:
        """Compute or restore a node and publish only complete, validated outputs.

        Args:
            call: Invocation with resolved dependencies.
            record: Current run metadata to update.
            parent: Optional prior study with pinned inputs.

        Returns:
            Tables for subsequent nodes.
        """
        node = call.node
        key = _task_key(call, record)
        started = monotonic()
        reused = self._can_reuse(
            call,
            parent,
            key,
        )
        if reused:
            previous = parent["tasks"][node.task_id]
            tables = self._load(previous)
            manifest = previous["artifacts"]
            if not node.parents:
                record["snapshot"] = parent["snapshot"]
        else:
            if not node.parents:
                revision = _data_revision()
            tables = REGISTRY.invoke(call)
            if not node.parents:
                if revision != _data_revision():
                    raise ValueError("取数期间行情库发生变化，请等待同步完成后重试")
                record["snapshot"] = {
                    "source": "database/market.duckdb",
                    "revision": revision,
                }
            manifest = self.workspace.publish(tables)

        if not node.parents:
            source = "prices" if "prices" in tables else "observations"
            dates = tables[source]["date"]
            record["snapshot"].update({
                "sha256": manifest[source]["sha256"],
                "rows": len(dates),
                "start": str(dates.min().date()),
                "end": str(dates.max().date()),
            })
        record["tasks"][node.task_id] = {
            "tool": node.tool,
            "version": REGISTRY[node.tool].version,
            "inputs": list(node.parents),
            "key": key,
            "reused": reused,
            "tables": list(tables),
            "artifacts": manifest,
            "metrics": _metrics(tables),
            "seconds": round(monotonic() - started, 4),
        }
        action = "复用" if reused else "完成"
        record["log"].append(f"{action} {node.task_id} · {node.tool}")
        self.workspace.save(record)
        return tables


    def _execute(self, record: dict) -> None:
        """Execute a complete graph and persist failures without stale reports.

        Args:
            record: Previously validated queued run.

        Returns:
            None. Every termination path checkpoints its status.
        """
        run_id = record["run_id"]
        cancel = self._cancellations.get(run_id, threading.Event())
        try:
            plan = Plan.model_validate(record["params"])
            parent = self.get(record["parent_run_id"]) if record["parent_run_id"] else {}
            record["status"] = "running"
            results: dict[str, Tables] = {}
            for node in compile_plan(plan):
                if cancel.is_set():
                    raise CancelledError
                record["log"].append(f"执行 {node.tool}")
                self.workspace.save(record)
                inputs = {name: results[name] for name in node.parents}
                call = Invocation(plan, node, inputs)
                results[node.task_id] = self._step(
                    call,
                    record,
                    parent,
                )

            if cancel.is_set():
                raise CancelledError
            record["review"] = review(plan, results)
            record["report"] = report(record)
            record["log"].append("已完成独立核验并生成报告")
            record["status"] = "succeeded"
        except CancelledError:
            record["status"] = "cancelled"
            record["log"].append("用户取消研究，已完成的任务仍可复查")
        except Exception as error:
            record["status"] = "blocked" if isinstance(error, ValueError) else "failed"
            record["error"] = str(error)
            record["log"].append(f"研究停止 · {error}")
        finally:
            record["finished_at"] = _now()
            with self._lock:
                self._cancellations.pop(run_id, None)
            self.workspace.save(record)
