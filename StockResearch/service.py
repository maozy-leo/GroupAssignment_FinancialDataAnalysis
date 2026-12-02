"""Coordinate independent market vintages, agent proposals and replayable research runs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from . import agent, engine
from .examples import example_plan
from .market import StockMarket
from .research_schema import ordered_nodes


ROOT = Path(__file__).resolve().parent
DEFAULT_HOME = ROOT / "runtime"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        default=str,
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _window(start: str, end: str) -> None:
    try:
        left, right = date.fromisoformat(start), date.fromisoformat(end)
    except (TypeError, ValueError) as error:
        raise ValueError("研究日期应为 YYYY-MM-DD。") from error
    if left.isoformat() != start or right.isoformat() != end or left >= right:
        raise ValueError("结束日期须晚于开始日期，日期格式为 YYYY-MM-DD。")


def _code_signature() -> str:
    """Fingerprint the financial implementation so later changes are visible in history."""
    digest = hashlib.sha256()
    for name in (
        "allocation",
        "engine",
        "execution",
        "expressions",
        "market",
        "research_schema",
        "signals",
        "strategies",
        "supervised",
    ):
        source = ROOT / f"{name}.py"
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _libraries() -> dict[str, str]:
    return {name: version(name) for name in ("numpy", "pandas", "scipy", "duckdb", "scikit-learn")}


class ResearchService:
    """Share one local research workspace between the Agent, pages and CLI."""

    def __init__(self, directory: Path | str | None = None) -> None:
        self.directory = Path(directory or os.getenv("STOCK_RESEARCH_HOME", "") or DEFAULT_HOME)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.market = StockMarket(self.directory / "market.duckdb")
        self.database = self.directory / "experiments.sqlite3"
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS experiments(
                    run_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, record TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS proposals(
                    digest TEXT NOT NULL, created_at TEXT NOT NULL, record TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS proposals_digest ON proposals(digest, created_at);
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, isolation_level=None, timeout=25)

    def universe(self) -> list[dict]:
        """Return stock codes and display names for market selection."""
        return self.market.universe()

    def snapshots(self) -> list[dict]:
        """Return independently fetched vintages, most recent first."""
        return self.market.snapshots()

    def snapshot(self, snapshot_id: str) -> dict:
        """Read per-symbol source coverage, adjustments and audit information."""
        return self.market.describe(snapshot_id)

    def prices(self, snapshot_id: str) -> pd.DataFrame:
        """Read adjusted close observations [dates, symbols] for this immutable vintage."""
        return self.market.prices(snapshot_id)

    def refresh(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> str:
        """Fetch real observations from the supplier and publish a new market vintage.

        Args:
            symbols: Listed SH/SZ stock identifiers.
            start: First requested market date.
            end: Last requested market date.

        Returns:
            Published vintage ID. Provider failures surface to the caller.
        """
        return self.market.refresh(symbols, start, end)

    def catalog(self) -> list[dict]:
        """Describe registered quantitative operators and their typed ports."""
        return engine.tool_catalog()

    def example(self, symbol_count: int = 8) -> dict:
        """Return an editable graph with an independent equal-weight comparator."""
        return example_plan(symbol_count=symbol_count)

    def history(self, limit: int = 40) -> list[dict]:
        """List recent experiments, including recorded failures, newest first."""
        if not 1 <= limit <= 1000:
            raise ValueError("运行记录条数须在 1 至 1000 之间。")
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT record FROM experiments ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._check_worker(row[0]) for row in rows]

    def get_run(self, run_id: str) -> dict:
        """Return a persisted run manifest including node dependencies and result names."""
        with closing(self._connect()) as db:
            row = db.execute("SELECT record FROM experiments WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"找不到实验 {run_id!r}。")
        return self._check_worker(row[0])

    def _check_worker(self, record: str) -> dict:
        """Mark an abandoned local run failed only if its stored state still matches."""
        state = json.loads(record)
        if state["status"] != "running" or not state.get("worker_pid"):
            return state
        try:
            os.kill(state["worker_pid"], 0)
        except ProcessLookupError:
            state.update(status="failed", error="本地计算进程已退出。", finished_at=_now())
            with closing(self._connect()) as db:
                db.execute(
                    "UPDATE experiments SET record=? WHERE run_id=? AND record=?",
                    (_json(state), state["run_id"], record),
                )
                latest = db.execute(
                    "SELECT record FROM experiments WHERE run_id=?", (state["run_id"],)
                ).fetchone()
                return json.loads(latest[0])
        except PermissionError:
            pass
        return state

    def fork(self, run_id: str) -> dict:
        """Prepare an editable child study with its parent's data vintage and dates."""
        parent = self.get_run(run_id)
        return {key: parent[key] for key in ("plan", "snapshot_id", "start", "end")} | {
            "parent_run_id": run_id
        }

    def holdout(
        self,
        parent_run_id: str,
        start: str,
        end: str,
    ) -> str:
        """Reevaluate a frozen research graph on a strictly later period of the same vintage.

        Args:
            parent_run_id: Completed experiment whose graph and market snapshot are fixed.
            start: First requested holdout date, later than the parent's requested end.
            end: Last requested holdout date covered by the original snapshot.

        Returns:
            Child run ID. Model fitting and signal calculations can use past observations.
        """
        _window(start, end)
        parent = self.get_run(parent_run_id)
        if parent["status"] != "completed" or start <= parent["end"]:
            raise ValueError("样本外检验需要已完成的父实验，起点必须晚于父实验结束日。")
        if parent["code_sha256"] != _code_signature() or parent["libraries"] != _libraries():
            raise ValueError("计算实现或依赖已更新，请先以当前版本重跑父研究，再锁定样本外检验。")
        coverage = self.snapshot(parent["snapshot_id"])
        if end > coverage["requested_end"]:
            raise ValueError("样本外结束日期超出父实验固定行情版本的覆盖范围。")
        return self.run(
            parent["plan"],
            parent["snapshot_id"],
            start,
            end,
            parent_run_id=parent_run_id,
            _holdout=True,
        )

    def _plan_key(
        self,
        plan: dict,
        snapshot_id: str,
        dates: tuple[str, str],
    ) -> str:
        return _digest([plan, snapshot_id, *dates])

    def suggest(
        self,
        prompt: str,
        snapshot_id: str,
        start: str,
        end: str,
        current_plan: dict | None = None,
        parent_run_id: str | None = None,
    ) -> dict:
        """Ask DeepSeek to compose a validated graph or revise a prior experiment.

        Args:
            prompt: User's question or requested change.
            snapshot_id: Immutable stock market snapshot identifier.
            start: First evaluation date.
            end: Last evaluation date.
            current_plan: Optional graph already edited by the researcher.
            parent_run_id: Prior study whose observed metrics the agent can inspect.

        Returns:
            Editable graph. The planning trace is persisted before returning.
        """
        _window(start, end)
        coverage = self.snapshot(snapshot_id)
        context = {"start": start, "end": end, "snapshot": coverage, "current_plan": current_plan}
        reader = None
        if parent_run_id:
            parent = self.get_run(parent_run_id)
            context["parent"] = {
                key: parent.get(key)
                for key in ("run_id", "plan", "metrics", "artifacts", "snapshot_id", "start", "end")
            }

            def reader(node_id: str, table: str, rows: int) -> dict:
                """Read only published rows from the specific parent in scope."""
                metadata = parent["tables"].get(node_id, {}).get(table)
                if metadata is None:
                    raise ValueError("父实验中找不到此节点结果表。")
                offset = max(0, metadata["rows"] - rows)
                page, total = self.table_page(
                    parent["run_id"],
                    node_id,
                    table,
                    rows,
                    offset,
                )
                return {
                    "total": total,
                    "rows": json.loads(page.to_json(orient="records", date_format="iso")),
                }

        proposal = agent.propose(
            prompt,
            context,
            self.catalog(),
            engine.validate_plan,
            read_artifact=reader,
        )
        record = {
            "prompt": prompt,
            "trace": proposal.trace,
            "model": proposal.model,
            "parent_run_id": parent_run_id,
            "plan": proposal.plan,
        }
        with closing(self._connect()) as db:
            db.execute(
                "INSERT INTO proposals VALUES(?,?,?)",
                (self._plan_key(proposal.plan, snapshot_id, (start, end)), _now(), _json(record)),
            )
        return proposal.plan

    def _proposal(
        self,
        plan: dict,
        snapshot_id: str,
        dates: tuple[str, str],
    ) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT record FROM proposals WHERE digest=? ORDER BY rowid DESC LIMIT 1",
                (self._plan_key(plan, snapshot_id, dates),),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def run(
        self,
        plan: dict,
        snapshot_id: str,
        start: str,
        end: str,
        parent_run_id: str | None = None,
        *,
        _holdout: bool = False,
    ) -> str:
        """Execute a composed research graph and publish its result tables atomically.

        Args:
            plan: Typed research graph, from the agent or graph editor.
            snapshot_id: Pinned independent stock data vintage.
            start: First evaluation date; earlier observations may be used for warmup.
            end: Last evaluation date.
            parent_run_id: Optional experiment from which this variation originates.

        Returns:
            Unique persistent run identifier.

        Raises:
            ValueError: Invalid graph, unavailable inputs, or a failed financial operation.
        """
        _window(start, end)
        resolved_nodes = ordered_nodes(plan)
        info = self.snapshot(snapshot_id)
        if start < info["requested_start"] or end > info["requested_end"]:
            raise ValueError("研究区间超出所选快照的请求范围，请选择已覆盖的日期或刷新行情。")
        if parent_run_id:
            self.get_run(parent_run_id)
        run_id = uuid.uuid4().hex
        plan = deepcopy(plan)
        proposal = self._proposal(plan, snapshot_id, (start, end))
        state = {
            "run_id": run_id,
            "name": plan["name"],
            "plan": plan,
            "status": "running",
            "snapshot_id": snapshot_id,
            "start": start,
            "end": end,
            "created_at": _now(),
            "parent_run_id": parent_run_id or (proposal or {}).get("parent_run_id"),
            "proposal": proposal,
            "symbols": info["symbols"],
            "source": info.get("source"),
            "source_digest": info.get("content_sha256"),
            "code_sha256": _code_signature(),
            "libraries": _libraries(),
            "resolved_nodes": resolved_nodes,
            "plan_sha256": _digest(plan),
            "artifacts": {},
            "tables": {},
            "metrics": {},
            "log": [],
            "worker_pid": os.getpid(),
            "study_type": "holdout" if _holdout else "research",
        }
        with closing(self._connect()) as db:
            db.execute(
                "INSERT INTO experiments VALUES(?,?,?)", (run_id, state["created_at"], _json(state))
            )
        try:
            prices = self.prices(snapshot_id).sort_index().loc[:end]
            sample = prices.loc[start:end].dropna(how="all")
            if len(sample) < 2:
                raise ValueError("股票快照在所选评估区间内至少需要两个交易日。")
            state["effective_start"] = str(sample.index.min().date())
            state["effective_end"] = str(sample.index.max().date())
            state["observations"] = len(sample)
            state["log"].append(
                {"time": _now(), "event": "读取真实行情", "observations": len(prices)}
            )

            def record_node(node_id: str) -> None:
                state["log"].append({"time": _now(), "event": "执行节点", "node": node_id})
                with closing(self._connect()) as db:
                    db.execute(
                        "UPDATE experiments SET record=? WHERE run_id=?", (_json(state), run_id)
                    )

            frames = engine.execute_plan(
                {"name": plan["name"], "nodes": resolved_nodes},
                prices,
                start,
                end,
                bars=self.market.bars(snapshot_id),
                on_node=record_node,
            )
            self._publish(state, frames)
            state["status"] = "completed"
        except Exception as error:
            state.update(status="failed", error=str(error))
            raise ValueError(f"实验 {run_id[:8]} 执行失败：{error}") from error
        finally:
            state["finished_at"] = _now()
            with closing(self._connect()) as db:
                db.execute("UPDATE experiments SET record=? WHERE run_id=?", (_json(state), run_id))
        return run_id

    def _publish(self, state: dict, frames: dict[str, dict[str, pd.DataFrame]]) -> None:
        """Persist typed tables and their upstream lineage under one immutable run ID."""
        folder = self.directory / "experiments" / state["run_id"]
        folder.mkdir(parents=True)
        staging = folder / "building.duckdb"
        specs = {node["id"]: node for node in state["plan"]["nodes"]}
        manifest: dict[str, dict] = {}
        with duckdb.connect(str(staging)) as db:
            for position, (node, tables) in enumerate(frames.items()):
                manifest[node] = {}
                for index, (name, frame) in enumerate(tables.items()):
                    physical = f"artifact_{position}_{index}"
                    db.register("incoming", frame)
                    db.execute(f"CREATE TABLE {physical} AS SELECT * FROM incoming")
                    db.unregister("incoming")
                    manifest[node][name] = {
                        "physical": physical,
                        "rows": len(frame),
                        "columns": list(frame),
                    }
                    if name == "metrics":
                        state["metrics"][node] = json.loads(frame.to_json(orient="records"))
                state["log"].append(
                    {
                        "event": "保存节点产物",
                        "node": node,
                        "inputs": specs[node]["inputs"],
                        "time": _now(),
                    }
                )
        staging.replace(folder / "results.duckdb")
        state["tables"] = manifest
        state["artifacts"] = {node: list(tables) for node, tables in manifest.items()}

    def table(
        self,
        run_id: str,
        node_id: str,
        table_name: str,
    ) -> pd.DataFrame:
        """Retrieve a typed result of a specific graph node.

        Args:
            run_id: Experiment ID.
            node_id: ID within the experiment graph.
            table_name: Published result table such as nav, signals or weights.

        Returns:
            Table with the original date and numeric types.
        """
        path, table = self._table_source(run_id, node_id, table_name)
        with duckdb.connect(str(path), read_only=True) as db:
            return db.execute(f"SELECT * FROM {table['physical']} ORDER BY rowid").df()

    def _table_source(
        self,
        run_id: str,
        node_id: str,
        table_name: str,
    ) -> tuple[Path, dict]:
        state = self.get_run(run_id)
        table = state["tables"].get(node_id, {}).get(table_name)
        if state["status"] != "completed" or not table:
            raise ValueError("当前实验没有这一节点产物。")
        return self.directory / "experiments" / run_id / "results.duckdb", table

    def table_page(
        self,
        run_id: str,
        node_id: str,
        table_name: str,
        limit: int,
        offset: int,
    ) -> tuple[pd.DataFrame, int]:
        """Read a bounded page in stable storage order without loading the whole artifact.

        Args:
            run_id: Completed experiment identifier.
            node_id: Node in that experiment.
            table_name: Logical table name advertised by the manifest.
            limit: Maximum number of rows, from 1 to 1,000.
            offset: Number of initial rows to skip.

        Returns:
            Page and full row count as published in the immutable manifest.
        """
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("limit 应介于 1 和 1000 之间，offset 应非负。")
        path, table = self._table_source(run_id, node_id, table_name)
        with duckdb.connect(str(path), read_only=True) as db:
            page = db.execute(
                f"SELECT * FROM {table['physical']} ORDER BY rowid LIMIT ? OFFSET ?",
                (limit, offset),
            ).df()
        return page, table["rows"]

    def compare_runs(self, left_id: str, right_id: str) -> pd.DataFrame:
        """Compare strategy outcomes from two runs evaluated on the identical market vintage and dates."""
        left, right = self.get_run(left_id), self.get_run(right_id)
        if any(left[k] != right[k] for k in ("snapshot_id", "start", "end")):
            raise ValueError("跨实验比较需要相同的快照与研究区间。")
        if any(run["status"] != "completed" for run in (left, right)):
            raise ValueError("请选择两个已完成实验。")
        if any(left[k] != right[k] for k in ("code_sha256", "libraries")):
            raise ValueError("跨实验比较需要一致的计算实现和依赖版本，请重跑旧版本研究。")
        records = []
        for run in (left, right):
            ledgers = {node["id"] for node in run["plan"]["nodes"] if node["tool"] == "backtest"}
            for node, metrics in run["metrics"].items():
                if node not in ledgers:
                    continue
                records.extend(
                    {"run_id": run["run_id"], "name": run["name"], "node_id": node, **row}
                    for row in metrics
                )
        if not records:
            raise ValueError("所选实验没有可比的回测账本。")
        return pd.DataFrame(records)

    def sweep(
        self,
        plan: dict,
        snapshot_id: str,
        start: str,
        end: str,
        node_id: str,
        parameter: str,
        values: list[Any],
        parent_run_id: str | None = None,
    ) -> list[str]:
        """Run a one-parameter sensitivity study using the same sample and assumptions.

        Args:
            plan: Base research graph.
            snapshot_id: Common data version for every run.
            start: First evaluation date.
            end: Last evaluation date.
            node_id: Node whose parameter will vary.
            parameter: A parameter registered by the selected tool.
            values: Two to twelve alternative values.
            parent_run_id: Parent experiment for the submitted variations.

        Returns:
            Experiment IDs in input order.
        """
        if not isinstance(values, list) or not 2 <= len(values) <= 12:
            raise ValueError("参数敏感性比较支持 2 至 12 个取值。")
        variants = []
        for value in values:
            variant = deepcopy(plan)
            node = next((n for n in variant["nodes"] if n["id"] == node_id), None)
            if node is None:
                raise ValueError("找不到指定的研究节点。")
            node.setdefault("params", {})[parameter] = value
            variant["name"] = f"{plan['name'][:44]} · {parameter}={value}"
            engine.validate_plan(variant)
            variants.append(variant)
        return [
            self.run(
                plan=variant,
                snapshot_id=snapshot_id,
                start=start,
                end=end,
                parent_run_id=parent_run_id,
            )
            for variant in variants
        ]
