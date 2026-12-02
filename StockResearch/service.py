"""Coordinate independent market vintages, agent proposals and replayable research runs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, timezone
from functools import cached_property
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pandas as pd

from .workspace import planner as agent
from .workspace.market_evidence import MarketEvidence
from .research import engine
from .research.examples import example_plan
from .research.factor_inputs import bind_factors
from .storage.factors import FactorStore
from .storage.market import StockMarket
from .research.research_schema import ordered_nodes
from .studio import ResearchStudio


if TYPE_CHECKING:
    from .datahub import DataHub
    from .workspace.jobs import WorkspaceJobs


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
        "portfolio/allocation",
        "portfolio/views",
        "models/distribution",
        "research/engine",
        "backtesting/execution",
        "models/expressions",
        "research/factor_inputs",
        "models/factor_optimizer",
        "storage/factor_sources",
        "storage/factors",
        "storage/market",
        "research/research_schema",
        "models/signals",
        "portfolio/strategies",
        "models/supervised",
        "models/autoregression",
        "factor_library/store",
        "factor_library/definitions",
        "datahub/factors",
    ):
        source = ROOT / f"{name}.py"
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _libraries() -> dict[str, str]:
    return {name: version(name) for name in ("numpy", "pandas", "scipy", "duckdb", "scikit-learn", "statsmodels")}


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

    @cached_property
    def jobs(self) -> WorkspaceJobs:
        """Open the durable background task journal for this workspace."""
        from .workspace.jobs import WorkspaceJobs

        return WorkspaceJobs(self.directory)

    @cached_property
    def hub(self) -> DataHub:
        """Open the local history and latest-session data interface."""
        from .datahub import DataHub

        return DataHub(self.directory)

    @cached_property
    def factors(self) -> FactorStore:
        """Open a factor store bound to this workspace's stock market."""
        return FactorStore(self.market)

    def factor_catalog(self) -> list[dict]:
        """Return selectable factor keys, source, acquisition method and units."""
        return self.factors.catalog()

    def factor_snapshots(self, snapshot_id: str | None = None) -> list[dict]:
        """List immutable factor vintages, optionally limited to one market version."""
        return self.factors.snapshots(snapshot_id)

    def acquire_factors(
        self,
        snapshot_id: str,
        provider: str,
        names: list[str],
    ) -> dict:
        """Fetch or calculate specific factors and publish them atomically.

        Args:
            snapshot_id: Market vintage defining universe and observation dates.
            provider: Provider identifier from the factor catalog.
            names: Provider-local names or fully qualified factor keys.

        Returns:
            Published factor snapshot manifest including coverage and provenance.
        """
        if (
            not names
            or not isinstance(names, list)
            or not all(isinstance(key, str) for key in names)
        ):
            raise ValueError("请选择至少一个有效的因子名称。")
        keys = [name if "." in name else f"{provider}.{name}" for name in names]
        if any(key.split(".")[0] != provider for key in keys):
            raise ValueError("请求的因子与供应方不一致。")
        vintage = self.factors.materialize(snapshot_id, keys)
        return self.factors.describe(vintage)

    def factor_values(self, factor_snapshot_id: str, factor_key: str) -> pd.DataFrame:
        """Read the selected vintage as a [trading dates, stock symbols] panel."""
        market_id = self.factors.describe(factor_snapshot_id)["market_snapshot_id"]
        return self.factors.panel(factor_snapshot_id, factor_key, market_id)

    def universe(self) -> list[dict]:
        """Return stock codes and display names for market selection."""
        stocks = {row["symbol"]: row["name"] for row in self.market.universe()}
        path = self.directory / "warehouse" / "universe.json"
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            stocks.update({row["symbol"]: row["name"] for row in manifest["listings"]})
        if (self.directory / "datahub" / "daily.duckdb").is_file():
            stocks.update(self.hub.archived_stock_names())
        return [{"symbol": code, "name": name} for code, name in sorted(stocks.items())]

    def warehouse_status(self) -> dict:
        """Return committed full-market ingestion progress for this workspace."""
        from .storage.warehouse import MarketWarehouse

        folder = self.directory / "warehouse"
        if not (folder / "market.duckdb").is_file():
            return {
                "total": 0,
                "complete": 0,
                "failed": 0,
                "pending": 0,
                "bars": 0,
                "factor_rows": 0,
                "database_bytes": 0,
                "start": None,
                "end": None,
                "errors": {},
            }
        return MarketWarehouse(folder).status()

    def warehouse_subset(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> str:
        """Publish a research snapshot backed by committed warehouse partitions.

        Args:
            symbols: Unique Shanghai and Shenzhen stock codes.
            start: First requested calendar date, inclusive.
            end: Last requested calendar date, inclusive.

        Returns:
            Price snapshot ID. Factor requests reuse the same partition provenance.
        """
        return self.hub.publish_subset(
            self.market,
            symbols,
            start,
            end,
        )

    def research_snapshot(
        self,
        symbols: list[str],
        start: str,
        end: str,
    ) -> str:
        """Resolve research inputs using completed local histories or a live source.

        Args:
            symbols: Requested Shanghai and Shenzhen stock codes.
            start: Lower bound, including the research warm-up period.
            end: Upper bound of the observations.

        Returns:
            An immutable market snapshot ID for the research graph.
        """
        from .datahub import LocalCoverageError

        if (self.directory / "warehouse" / "market.duckdb").is_file() or (
            self.directory / "datahub" / "daily.duckdb"
        ).is_file():
            try:
                return self.warehouse_subset(symbols, start, end)
            except LocalCoverageError:
                pass
        return self.refresh(symbols, start, end)

    def snapshots(self) -> list[dict]:
        """Return independently fetched vintages, most recent first."""
        return self.market.snapshots()

    def snapshot(self, snapshot_id: str) -> dict:
        """Read per-symbol source coverage, adjustments and audit information."""
        return self.market.describe(snapshot_id)

    def prices(self, snapshot_id: str, symbols: list[str] | None = None) -> pd.DataFrame:
        """Read adjusted closes from an immutable research snapshot.

        Args:
            snapshot_id: Market snapshot defining dates and securities.
            symbols: Optional subset of its stock codes.

        Returns:
            Adjusted close matrix [exchange dates, selected stocks].
        """
        return self.market.prices(snapshot_id, symbols)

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
            _factor_bindings=parent.get("factor_bindings", {}),
        )

    def _plan_key(
        self,
        plan: dict,
        snapshot_id: str,
        dates: tuple[str, str],
    ) -> str:
        return _digest([plan, snapshot_id, *dates])

    @cached_property
    def studio(self) -> ResearchStudio:
        """Return the workbench's persistent dialogue coordinator."""
        return ResearchStudio(self)

    def new_session(self, title: str | None = None, run_id: str | None = None) -> dict:
        """Start a conversation or continue from a recorded experiment."""
        return self.studio.new(title, run_id)

    def sessions(self, limit: int = 60) -> list[dict]:
        """List recent research conversations."""
        return self.studio.history(limit)

    def session(self, session_id: str) -> dict:
        """Load messages, scope, current plan, and published revisions."""
        return self.studio.get(session_id)

    def respond(
        self,
        session_id: str,
        prompt: str,
        snapshot_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        factor_pins: dict[str, str] | None = None,
        selected_skills: list[str] | None = None,
    ) -> dict:
        """Ask the online Agent for a new plan, a revision or an evidence-backed answer."""
        return self.studio.respond(
            session_id,
            prompt,
            snapshot_id,
            start,
            end,
            factor_pins=factor_pins,
            selected_skills=selected_skills,
        )

    def execute_session(self, session_id: str) -> dict:
        """Execute the current revision and return the conversation with its published run."""
        return self.studio.execute(session_id)

    def validate(self, plan: dict) -> None:
        """Validate registered tool parameters, graph connections and provider factor keys."""
        nodes = ordered_nodes(plan)
        required = {
            f"{n['params']['provider']}.{n['params']['name']}"
            for n in nodes
            if n["tool"] == "factor"
        }
        if required:
            unknown = required - {item["factor_key"] for item in self.factor_catalog()}
            if unknown:
                raise ValueError(f"当前因子目录找不到 {', '.join(sorted(unknown))}。")

    def _discovery_members(self, day: str) -> tuple[pd.DataFrame, str | None]:
        """Join the dated A-share roster to its most recent eligible industry vintage."""
        members = self.hub.symbols(day)
        sectors = self.hub.sector_history(day, day)
        vintage = None if sectors.empty else sectors["as_of"].max().date().isoformat()
        known = sectors.loc[sectors["industry"].fillna("").ne(""), ["symbol", "industry", "date"]]
        joined = members.merge(
            known.rename(columns={"date": "industry_source_date"}),
            on="symbol",
            how="left",
            validate="one_to_one",
        )
        joined["industry_source_date"] = pd.to_datetime(joined.industry_source_date).dt.strftime(
            "%Y-%m-%d"
        )
        return joined, vintage

    def inspect_local_market(self, as_of: str | None = None) -> dict:
        """Summarize actually observed sessions, dated classification and history progress.

        Args:
            as_of: Optional last eligible calendar day in YYYY-MM-DD format.

        Returns:
            Market coverage on the last observed session, observed price date range, industry
            counts among that session's members, and current historical partition progress.
        """
        detail = self.hub.day(as_of)
        day = detail["date"]
        status = self.warehouse_status()
        progress = {
            key: status[key] for key in ("start", "end", "total", "complete", "pending", "failed")
        }
        result = {
            **detail,
            "historical_partition_progress_today": progress,
            "observed_start": None,
            "observed_end": day,
            "industry_vintage": None,
            "industries": {},
        }
        if not day:
            return result
        daily_dates = [d for d in self.hub.side.dates() if d <= day]
        if self.hub.history:
            with self.hub.history._connection() as db:
                first_day = db.execute(
                    "SELECT min(date)::VARCHAR FROM bars WHERE date<=?", [day]
                ).fetchone()[0]
            if first_day:
                daily_dates.append(first_day)
        members, vintage = self._discovery_members(day)
        return {
            **result,
            "observed_start": min(daily_dates, default=None),
            "industry_vintage": vintage,
            "industries": members.industry.value_counts().sort_index().to_dict(),
        }

    def search_local_stocks(
        self,
        as_of: str | None = None,
        query: str = "",
        industry: str = "",
        limit: int = 40,
        offset: int = 0,
        historical_partitions_only: bool = False,
    ) -> dict:
        """Search a verified session roster with as-of classifications and explicit page totals.

        Args:
            as_of: Optional last eligible trading or calendar date.
            query: Case-insensitive literal substring of a stock code or company name.
            industry: Literal substring of the dated provider classification, e.g. J66.
            limit: Maximum page size between 1 and 100.
            offset: Offset in stable stock-code order after filtering.
            historical_partitions_only: Limit to stocks whose historical warehouse job has
                completed today. This flag describes local availability rather than past eligibility.

        Returns:
            Page items, matching total, next offset, and separate counts for the full daily
            roster, actual quotes, classified members and completed historical partitions.
        """
        if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or offset < 0:
            raise ValueError("limit 需为 1..100 的整数，offset 需为非负整数。")
        if not isinstance(query, str) or not isinstance(industry, str):
            raise ValueError("query 和 industry 应为文本。")
        if not isinstance(historical_partitions_only, bool):
            raise ValueError("historical_partitions_only 应为布尔值。")
        detail = self.hub.day(as_of)
        day = detail["date"]
        result = {
            **detail,
            "matched_total": 0,
            "returned": 0,
            "offset": offset,
            "next_offset": None,
            "industry_vintage": None,
            "historical_partition_count": 0,
            "items": [],
        }
        if not day:
            return result
        members, vintage = self._discovery_members(day)
        historical = set()
        if self.hub.history:
            with self.hub.history._connection() as db:
                historical = {
                    r[0]
                    for r in db.execute(
                        "SELECT symbol FROM jobs WHERE status='complete'"
                    ).fetchall()
                }
        members["historical_partition_complete"] = members.symbol.isin(historical)
        history_count = int(members.historical_partition_complete.sum())
        if detail["complete"]:
            members["quote_observed"] = True
        else:
            actual = self.hub.factors(
                None,
                day,
                day,
                ["baostock.pb_mrq"],
            )
            members["quote_observed"] = members.symbol.isin(actual.symbol)
        needle = query.strip().casefold()
        matched = members.loc[
            (
                members.symbol.str.casefold().str.contains(needle, regex=False)
                | members.name.fillna("").str.casefold().str.contains(needle, regex=False)
            )
            & members.industry.fillna("")
            .str.casefold()
            .str.contains(industry.strip().casefold(), regex=False)
        ]
        if historical_partitions_only:
            matched = matched.loc[matched.historical_partition_complete]
        page = matched.sort_values("symbol").iloc[offset : offset + limit]
        return {
            **result,
            "industry_vintage": vintage,
            "historical_partition_count": history_count,
            "matched_total": len(matched),
            "returned": len(page),
            "next_offset": offset + len(page) if offset + len(page) < len(matched) else None,
            "items": json.loads(page.to_json(orient="records")),
        }

    def _research_context(
        self,
        snapshot_id: str | None,
        start: str,
        end: str,
        plan: dict | None,
        parent_run_id: str | None,
    ) -> tuple[dict, Callable | None]:
        """Scope planner data and table queries to the selected market and prior experiment."""
        _window(start, end)
        evidence = MarketEvidence(self.directory, end)
        context = {
            "start": start,
            "end": end,
            "snapshot": self.snapshot(snapshot_id) if snapshot_id else {},
            "current_plan": plan,
            "factor_catalog": self.factor_catalog(),
            "inspect_local_market": self.inspect_local_market,
            "search_local_stocks": self.search_local_stocks,
            "read_local_capital": evidence.read_local_capital,
            "read_archived_news": evidence.read_archived_news,
        }
        if not parent_run_id:
            return context, None
        parent = self.get_run(parent_run_id)
        context["parent"] = {
            key: parent.get(key)
            for key in ("run_id", "plan", "metrics", "artifacts", "snapshot_id", "start", "end")
        }
        context["parent"]["columns"] = {
            node: {key: table["columns"] for key, table in tables.items()}
            for node, tables in parent["tables"].items()
        }

        def query(
            node_id: str,
            table: str,
            rows: int,
            *,
            order_by: str | None = None,
            descending: bool = False,
            start: str | None = None,
            end: str | None = None,
        ) -> dict:
            if not isinstance(rows, int) or not 1 <= rows <= 12:
                raise ValueError("证据查询可读取 1 至 12 行。")
            path, spec = self._table_source(parent_run_id, node_id, table)
            if order_by and order_by not in spec["columns"]:
                raise ValueError(f"未知列 {order_by}，请查阅父实验字段。")
            clauses = []
            parameters = []
            for operator, bound in ((">=", start), ("<=", end)):
                if bound:
                    if "date" not in spec["columns"]:
                        raise ValueError("这张结果表没有 date 字段。")
                    clauses.append(f' "date" {operator} ?')
                    parameters.append(date.fromisoformat(bound))
            condition = " WHERE " + " AND ".join(clauses) if clauses else ""
            order = (
                "rowid DESC"
                if not order_by
                else '"'
                + order_by.replace('"', '""')
                + '"'
                + (" DESC" if descending else " ASC")
                + " NULLS LAST, rowid"
            )
            with duckdb.connect(str(path), read_only=True) as db:
                total = db.execute(
                    f"SELECT COUNT(*) FROM {spec['physical']}{condition}", parameters
                ).fetchone()[0]
                frame = db.execute(
                    f"SELECT * FROM {spec['physical']}{condition} ORDER BY {order} LIMIT ?",
                    [*parameters, rows],
                ).df()
            if not order_by:
                frame = frame.iloc[::-1]
            return {
                "total": total,
                "rows": json.loads(frame.to_json(orient="records", date_format="iso")),
            }

        context["query_artifact"] = query
        return context, query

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
        context, reader = self._research_context(
            snapshot_id,
            start,
            end,
            current_plan,
            parent_run_id,
        )
        proposal = agent.propose(
            prompt,
            context,
            self.catalog(),
            self.validate,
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
        _factor_bindings: dict | None = None,
        _run_id: str | None = None,
        _origin: dict | None = None,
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
        parent = self.get_run(parent_run_id) if parent_run_id else None
        run_id = _run_id or uuid.uuid4().hex
        plan = deepcopy(plan)
        proposal = (
            _origin if _origin is not None else self._proposal(plan, snapshot_id, (start, end))
        )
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
            "factor_bindings": {},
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

            factors = [node for node in resolved_nodes if node["tool"] == "factor"]
            panels = {}
            if factors:
                record_node("读取因子快照")
                if parent and parent["snapshot_id"] == snapshot_id and _factor_bindings is None:
                    inherited = {
                        item["factor_key"]: item["factor_snapshot_id"]
                        for item in parent.get("factor_bindings", {}).values()
                    }
                    factors = deepcopy(factors)
                    for node in factors:
                        params = node["params"]
                        key = f"{params['provider']}.{params['name']}"
                        if key in inherited:
                            params.setdefault("factor_snapshot_id", inherited[key])
                panels, state["factor_bindings"] = bind_factors(
                    self.factors,
                    snapshot_id,
                    factors,
                    _factor_bindings,
                )
            frames = engine.execute_plan(
                {"name": plan["name"], "nodes": resolved_nodes},
                prices,
                start,
                end,
                bars=self.market.bars(snapshot_id),
                on_node=record_node,
                factor_panels=panels,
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
