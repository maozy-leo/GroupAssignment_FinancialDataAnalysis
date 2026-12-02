"""Persistent local research workflow used by the dashboard, CLI and notebook."""

import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .agents.language import LanguageClient
from .agents.report import render_report
from .contracts import INDEX, MARKET, SIMULATED, ResearchError, validate_request, validate_result


PROJECT = Path(__file__).resolve().parent
DEFAULT_RUNS = PROJECT / "runs"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )


class ResearchService:
    """Own run submission, database transitions, read-only artifacts and review."""

    def __init__(self, directory: Path = DEFAULT_RUNS) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "runs.sqlite3"
        with closing(self._connect()) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, request_id TEXT UNIQUE, "
                "digest TEXT NOT NULL, created TEXT NOT NULL, state TEXT NOT NULL)"
            )
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="research")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=20, isolation_level=None)

    def submit_run(
        self,
        request: dict,
        request_id: str,
        use_llm: bool = False,
        parser_mode: str = "Fallback",
    ) -> str:
        """Validate and enqueue exactly one study for a given submission ID.

        Args:
            request: Structured research parameters.
            request_id: Caller-generated idempotency key.
            use_llm: Enable optional DeepSeek report.
            parser_mode: Provenance of the structured input.

        Returns:
            Stable run identifier.
        """
        request = validate_request(request)
        if not isinstance(request_id, str) or not 0 < len(request_id) <= 128:
            raise ResearchError("INVALID_REQUEST", "提交标识长度须在 1 至 128 之间。")
        digest = hashlib.sha256(_json([request, use_llm, parser_mode]).encode()).hexdigest()
        run_id = uuid.uuid4().hex
        state = {
            **request,
            "request": request,
            "run_id": run_id,
            "status": "queued",
            "node": "提交",
            "parser_mode": parser_mode,
            "report_mode": "",
            "analysis": {},
            "artifacts": {},
            "data_info": {},
            "report": "",
            "report_version": "",
            "facts": {},
            "error": None,
            "worker_pid": os.getpid(),
            "log": [{"time": _timestamp(), "node": "请求校验", "status": "ok"}],
        }
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            match = db.execute(
                "SELECT id, digest FROM runs WHERE request_id = ?", (request_id,)
            ).fetchone()
            if match:
                if match[1] != digest:
                    raise ResearchError("REQUEST_CONFLICT", "同一提交标识对应了不同参数。")
                return match[0]
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
                (run_id, request_id, digest, _timestamp(), _json(state)),
            )
            db.commit()
        self.worker.submit(self._execute, state, use_llm)
        return run_id

    def _persist(self, state: dict) -> None:
        with closing(self._connect()) as db:
            db.execute("UPDATE runs SET state = ? WHERE id = ?", (_json(state), state["run_id"]))

    def _node(
        self,
        state: dict,
        name: str,
        status: str = "ok",
    ) -> None:
        stamp = _timestamp()
        previous = state["log"][-1]
        duration = datetime.fromisoformat(stamp) - datetime.fromisoformat(previous["time"])
        previous["duration_ms"] = max(0, round(duration.total_seconds() * 1000))
        state["node"] = name
        state["log"].append({"time": stamp, "node": name, "status": status})
        self._persist(state)

    def _load_inputs(self, state: dict) -> tuple[dict, pd.DataFrame, pd.Series | None]:
        """Resolve the effective data snapshot, benchmark and evaluation interval.

        Args:
            state: Run state receiving data coverage and provenance.

        Returns:
            Effective request, warmup-inclusive close matrix [dates, assets],
            and optional benchmark indexed by date.
        """
        from .data import MarketRepository

        request = state["request"]
        repository = MarketRepository()
        args = (request["frequency"], request["end"], request["snapshot_id"])
        try:
            prices = repository.prices(request["instruments"], *args)
        except ResearchError as error:
            allow_fallback = (
                request["allow_simulated_fallback"]
                and request["snapshot_id"] == MARKET
                and error.code == "INSUFFICIENT_DATA"
                and request["instruments"] == [INDEX]
            )
            if not allow_fallback:
                raise
            request = {**request, "snapshot_id": SIMULATED}
            args = (request["frequency"], request["end"], SIMULATED)
            prices = repository.prices(request["instruments"], *args)
            self._node(state, "已按请求切换至独立模拟快照")
        state["effective_request"] = request
        info = repository.status(request["instruments"], *args)
        evaluated = prices.loc[request["start"] : request["end"]]
        if len(evaluated) < 3:
            raise ResearchError("INSUFFICIENT_DATA", "所选评估区间内共同价格不足三条。")
        state["data_info"] = {
            **info,
            "evaluation_start": str(evaluated.index[0].date()),
            "evaluation_end": str(evaluated.index[-1].date()),
            "evaluation_rows": len(evaluated),
        }
        benchmark = None
        if request["task"] in {"portfolio_comparison", "strategy_backtest"}:
            benchmark = repository.prices([INDEX], *args)[INDEX]
            benchmark_info = repository.status([INDEX], *args)
            state["data_info"]["benchmark"] = benchmark_info["instruments"]
            state["data_info"]["sources"] = sorted(set(info["sources"] + benchmark_info["sources"]))
        return request, prices, benchmark

    def _execute(self, state: dict, use_llm: bool) -> None:
        """Run the financial pipeline and publish an immutable draft or structured error.

        Args:
            state: Owned run state.
            use_llm: Requested report-generation mode.

        Returns:
            None. Each transition is persisted.
        """
        try:
            from .agents.registry import execute_research

            state["status"] = "running"
            self._node(state, "读取快照")
            request, prices, benchmark = self._load_inputs(state)
            self._node(state, "金融分析")
            results, tables = execute_research(prices, benchmark, request)
            for result in results:
                validate_result(result)
            state["analysis"] = {result["agent"]: result for result in results}
            if len(state["analysis"]) != len(results):
                raise ResearchError("TOOL_FAILED", "分析名称重复。")
            self._write_tables(state, tables)
            self._node(state, "生成报告")
            report, mode, detail, facts = render_report(
                request,
                state["data_info"],
                state["analysis"],
                LanguageClient(use_llm),
                tables,
            )
            state.update(
                report=report,
                report_mode=mode,
                report_detail=detail,
                facts=facts,
                report_version=hashlib.sha256(report.encode()).hexdigest()[:16],
                status="awaiting_confirmation",
            )
            self._node(state, "待人工确认")
        except Exception as error:
            if isinstance(error, ResearchError):
                code = error.code
            elif isinstance(error, (ValueError, KeyError, FileNotFoundError)):
                code = "INVALID_DATA_OR_PARAMETERS"
            else:
                code = "TOOL_FAILED"
            state.update(
                status="failed", error={"code": code, "message": str(error), "retryable": False}
            )
            self._node(state, state["node"], "failed")

    def _write_tables(self, state: dict, tables: dict[str, pd.DataFrame]) -> None:
        folder = self.directory / state["run_id"]
        folder.mkdir(exist_ok=True)
        for name, frame in tables.items():
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("表格标识不符合协议。")
            target = folder / f"{name}.csv"
            frame.to_csv(target.with_suffix(".tmp"), index=False)
            target.with_suffix(".tmp").replace(target)
            state["artifacts"][name] = {
                "file": target.name,
                "rows": len(frame),
                "columns": list(frame.columns),
            }

    def get_run(self, run_id: str) -> dict:
        """Read the persisted state and detect an interrupted worker.

        Args:
            run_id: Identifier returned by submit_run.

        Returns:
            Current state with request, artifact manifest, analyses, draft and log.
        """
        with closing(self._connect()) as db:
            row = db.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise ResearchError("NOT_FOUND", "找不到该运行。")
        state = json.loads(row[0])
        if state["status"] in {"queued", "running"}:
            try:
                os.kill(state["worker_pid"], 0)
            except ProcessLookupError:
                state.update(
                    status="failed",
                    error={
                        "code": "INTERRUPTED",
                        "message": "进程已结束，可重新提交。",
                        "retryable": True,
                    },
                )
                self._node(state, "进程中断", "failed")
        return state

    def history(self, limit: int = 20) -> list[tuple[str, str]]:
        """Load recent research choices for the dashboard.

        Args:
            limit: Maximum number of runs to return.

        Returns:
            Run identifiers and readable labels, newest first.
        """
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, state FROM runs ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [(key, f"{key[:7]} · {json.loads(raw)['query'][:36]}") for key, raw in rows]

    def read_artifact(self, run_id: str, artifact_id: str) -> pd.DataFrame:
        """Read a table produced by an individual research run.

        Args:
            run_id: Identifier of the originating run.
            artifact_id: Key from that run's artifact manifest.

        Returns:
            DataFrame with rows and columns described by the manifest.
        """
        state = self.get_run(run_id)
        artifact = state["artifacts"].get(artifact_id)
        if artifact is None:
            raise ResearchError("NOT_FOUND", f"找不到结果表 {artifact_id}。")
        return pd.read_csv(self.directory / run_id / artifact["file"])

    def confirm_run(
        self,
        run_id: str,
        report_version: str,
        decision: str,
    ) -> dict:
        """Atomically approve or return the specified report version.

        Args:
            run_id: Identifier of the originating run.
            report_version: Digest of the draft displayed to the reviewer.
            decision: Either confirmed or returned.

        Returns:
            Persisted run state containing the review decision and audit entry.
        """
        if decision not in {"confirmed", "returned"}:
            raise ResearchError("INVALID_REQUEST", "未知确认动作。")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise ResearchError("NOT_FOUND", "找不到该运行。")
            state = json.loads(row[0])
            if not report_version or state["report_version"] != report_version:
                raise ResearchError("VERSION_CONFLICT", "报告版本不匹配。")
            if state["status"] == decision:
                return state
            if state["status"] != "awaiting_confirmation":
                raise ResearchError("STATE_CONFLICT", "该报告已结束审核。")
            state["status"] = decision
            state["log"].append({"time": _timestamp(), "node": "人工确认", "status": decision})
            db.execute("UPDATE runs SET state = ? WHERE id = ?", (_json(state), run_id))
            db.commit()
        return state

    def wait(self, run_id: str, timeout: float = 300) -> dict:
        """Wait for a running analysis to complete or fail.

        Args:
            run_id: Identifier of the submitted run.
            timeout: Maximum wait in seconds.

        Returns:
            State including results or a structured error.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.get_run(run_id)
            if state["status"] not in {"queued", "running"}:
                return state
            time.sleep(0.1)
        raise TimeoutError(f"等待运行 {run_id} 超时。")

    def close(self) -> None:
        """Finish in-flight work and release the local worker."""
        self.worker.shutdown()
