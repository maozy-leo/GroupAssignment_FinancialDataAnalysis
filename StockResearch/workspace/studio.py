"""Persistent research conversations connecting online planning, real inputs and execution."""

from __future__ import annotations

import json
import os
import uuid
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Iterator
from zoneinfo import ZoneInfo

from . import planner as agent
from ..market import DEFAULT_SYMBOLS, _normalized_symbols
from .semantics import check_preferences, rebalance_rules, selection_rules

if TYPE_CHECKING:
    from ..service import ResearchService


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="milliseconds")


def _message(role: str, content: str, kind: str, **metadata: object) -> dict:
    return {"role": role, "content": content, "kind": kind, "created_at": _now(), **metadata}


def _scope(
    symbols: list[str],
    start: str,
    end: str,
    warmup_start: str | None = None,
) -> dict:
    """Validate a proposed evaluation window independently of market availability."""
    try:
        first, last = date.fromisoformat(start), date.fromisoformat(end)
        warmup = date.fromisoformat(warmup_start) if warmup_start else first - timedelta(days=400)
    except (ValueError, TypeError) as error:
        raise ValueError("研究日期需要使用 YYYY-MM-DD。") from error
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date()
    if not warmup <= first < last <= today:
        raise ValueError("请检查预热日期、研究起止日期及上海当地最新日期。")
    return {
        "symbols": _normalized_symbols(symbols),
        "start": first.isoformat(),
        "end": last.isoformat(),
        "warmup_start": warmup.isoformat(),
    }


def _result_text(run: dict) -> str:
    """Summarize observed outcomes, retaining separate strategy and diagnostic units."""
    lines = [
        f"已完成《{run['name']}》，实际覆盖 {run['effective_start']} 至 {run['effective_end']}，共 {run['observations']} 个交易日。"
    ]
    for node in run["plan"]["nodes"]:
        key = node["id"]
        metrics = run.get("metrics", {}).get(key, [])
        if not metrics:
            continue
        values = metrics[0]
        if node["tool"] == "backtest":
            lines.append(
                f"{key} 的累计收益为 {values['total_return']:.2%}，最大回撤为 {values['max_drawdown']:.2%}。"
            )
        elif node["tool"] == "evaluate" and values.get("mean_rank_ic") is not None:
            lines.append(f"{key} 的平均 Rank IC 为 {values['mean_rank_ic']:.3f}。")
    if len(lines) == 1:
        lines.append(
            f"已保存 {sum(map(len, run['artifacts'].values()))} 张结果表，可查看逐日股票明细。"
        )
    return "\n".join(lines)


class ResearchStudio:
    """Coordinate sessions and serialize mutations to each research conversation."""

    def __init__(self, service: ResearchService) -> None:
        self.service = service
        self.locks = service.directory / "session_locks"
        self.locks.mkdir(exist_ok=True)
        with closing(service._connect()) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, updated TEXT NOT NULL, record TEXT NOT NULL)"
            )

    def _save(self, state: dict) -> None:
        state["updated_at"] = _now()
        state["revision"] += 1
        with closing(self.service._connect()) as db:
            db.execute(
                "INSERT INTO sessions VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET updated=excluded.updated, record=excluded.record",
                (
                    state["session_id"],
                    state["updated_at"],
                    json.dumps(state, ensure_ascii=False, allow_nan=False),
                ),
            )

    def _read(self, session_id: str) -> dict:
        with closing(self.service._connect()) as db:
            row = db.execute("SELECT record FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise ValueError("找不到此研究会话。")
        return json.loads(row[0])

    @contextmanager
    def _exclusive(self, session_id: str) -> Iterator[None]:
        """Hold a per-session OS lease; process termination frees the lease for recovery."""
        import fcntl

        if len(session_id) != 32 or not all(char in "0123456789abcdef" for char in session_id):
            raise ValueError("研究会话 ID 无效。")
        with (self.locks / session_id).open("ab") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(lease, fcntl.LOCK_UN)

    def new(self, title: str | None = None, run_id: str | None = None) -> dict:
        """Create a conversation, optionally continuing from a published experiment.

        Args:
            title: Optional researcher-supplied title.
            run_id: Completed experiment whose inputs and evidence should seed the dialogue.

        Returns:
            The persisted full session, ready for the first question.
        """
        if title is not None and (not isinstance(title, str) or not 0 < len(title.strip()) <= 160):
            raise ValueError("会话名称应为 1 至 160 个字符。")
        run = self.service.get_run(run_id) if run_id else None
        if run and run["status"] != "completed":
            raise ValueError("只能继续已完成的实验。")
        snapshots = [] if self.service.hub.history else self.service.snapshots()
        snap = (
            self.service.snapshot(run["snapshot_id"])
            if run
            else (snapshots[0] if snapshots else None)
        )
        end = (
            date.fromisoformat(snap["end"])
            if snap
            else datetime.now(ZoneInfo("Asia/Shanghai")).date()
        )
        start = end - timedelta(days=730)
        if snap:
            start = max(start, date.fromisoformat(snap["start"]))
        now = _now()
        state = {
            "session_id": uuid.uuid4().hex,
            "title": (title or (run or {}).get("name") or "新研究").strip(),
            "created_at": now,
            "status": "draft",
            "snapshot_id": snap["snapshot_id"] if snap else None,
            "start": run["start"] if run else start.isoformat(),
            "end": run["end"] if run else end.isoformat(),
            "market_request": None,
            "revision": 0,
            "plan_revision": 0,
            "executed_revision": None,
            "plan": None,
            "brief": {},
            "skills": [],
            "run_id": None,
            "messages": [],
            "runs": [],
            "pending": None,
            "last_error": None,
            "origin": None,
        }
        if run:
            state.update(
                plan=run["plan"],
                plan_revision=1,
                brief={"objective": run["name"], "assumptions": [], "steps": []},
            )
            self._finish_run(state, run)
        self._save(state)
        return state

    def get(self, session_id: str) -> dict:
        """Read a conversation and reconcile a worker interrupted during its last operation."""
        state = self._read(session_id)
        if state["pending"]:
            try:
                with self._exclusive(session_id):
                    state = self._read(session_id)
                    self._recover(state)
            except BlockingIOError:
                return state
        return state

    def history(self, limit: int = 60) -> list[dict]:
        """List the most recently active conversations and their latest run IDs."""
        if not 1 <= limit <= 1000:
            raise ValueError("会话记录条数应为 1 至 1000。")
        with closing(self.service._connect()) as db:
            ids = db.execute(
                "SELECT id FROM sessions ORDER BY updated DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        summaries = []
        for (key,) in ids:
            state = self.get(key)
            summaries.append(
                {
                    k: state[k]
                    for k in (
                        "session_id",
                        "title",
                        "status",
                        "run_id",
                        "updated_at",
                        "plan_revision",
                    )
                }
                | {"message_count": len(state["messages"]), "run_count": len(state["runs"])}
            )
        return summaries

    def _finish_run(self, state: dict, run: dict) -> None:
        state["run_id"] = run["run_id"]
        state["executed_revision"] = state["plan_revision"]
        summary = {key: run[key] for key in ("run_id", "name", "start", "end", "created_at")}
        state["runs"].append(summary | {"revision": state["plan_revision"]})
        state["messages"].append(
            _message(
                "assistant",
                _result_text(run),
                "result",
                run_id=run["run_id"],
            )
        )
        state["status"] = "completed"

    def _fail(self, state: dict, reason: str) -> None:
        state["pending"] = None
        state["last_error"] = reason
        state["status"] = self._idle_status(state)
        state["messages"].append(_message("assistant", reason, "error"))
        self._save(state)

    @staticmethod
    def _idle_status(state: dict) -> str:
        if state["run_id"] and state["plan_revision"] == state["executed_revision"]:
            return "completed"
        return "planned" if state["plan"] else "draft"

    def _recover(self, state: dict) -> None:
        pending = state["pending"]
        if not pending:
            return
        if pending.get("run_id"):
            try:
                run = self.service.get_run(pending["run_id"])
            except ValueError:
                run = None
            if run and run["status"] == "completed":
                self._finish_run(state, run)
                state["pending"] = None
                self._save(state)
                return
        self._fail(state, "上一次处理被中断。会话和之前的结果已保存，可以重新提交。")

    @contextmanager
    def _operation(self, session_id: str, operation: str) -> Iterator[dict]:
        try:
            with self._exclusive(session_id):
                state = self._read(session_id)
                self._recover(state)
                state["last_error"] = None
                state["pending"] = {"operation": operation, "pid": os.getpid()}
                if operation == "execute":
                    state["pending"]["run_id"] = uuid.uuid4().hex
                state["status"] = "busy"
                self._save(state)
                try:
                    yield state
                except Exception as error:
                    self._fail(state, str(error))
                    raise
                state["pending"] = None
                state["status"] = self._idle_status(state)
                self._save(state)
        except BlockingIOError as error:
            raise ValueError("此研究会话正在处理上一项操作。") from error

    def _match_market(self, scope: dict, snapshots: list[dict]) -> str | None:
        for snapshot in snapshots:
            if (
                set(scope["symbols"]) == set(snapshot["symbols"])
                and snapshot["requested_start"] <= scope["warmup_start"]
                and scope["end"] <= snapshot["requested_end"]
            ):
                return snapshot["snapshot_id"]
        return None

    def _pinned_market(self, active_id: str | None, pins: dict[str, str] | None) -> str | None:
        """Ensure explicit factor versions all belong to the selected stock universe."""
        for key, vintage in (pins or {}).items():
            if not isinstance(key, str) or not isinstance(vintage, str):
                raise ValueError("因子锁定需提供因子名与快照 ID。")
            manifest = self.service.factors.describe(vintage)
            if key not in manifest["factor_keys"] or (
                active_id and active_id != manifest["market_snapshot_id"]
            ):
                raise ValueError("所选因子快照与股票池或因子名称不一致。")
            active_id = manifest["market_snapshot_id"]
        return active_id

    def _plan_scope(
        self,
        market: dict,
        request: dict,
        dates: tuple[str, str],
        pins: dict[str, str] | None,
    ) -> tuple[dict, str | None]:
        """Resolve dates and prefer the user's selected vintage whenever it covers the plan."""
        first, last = dates
        scope = _scope(
            request.get("symbols", market.get("symbols") or DEFAULT_SYMBOLS),
            request.get("start", first),
            request.get("end", last),
            request.get("warmup_start")
            or (
                market.get("requested_start")
                if not request and market.get("requested_start", "") <= first
                else None
            ),
        )
        compatible = (
            set(scope["symbols"]) == set(market.get("symbols", []))
            and market["requested_start"]
            <= scope["start"]
            < scope["end"]
            <= market["requested_end"]
        )
        if pins and not compatible:
            raise ValueError("当前选定的因子快照无法覆盖新方案所需的股票或评估日期。")
        if compatible and (pins or market["requested_start"] <= scope["warmup_start"]):
            scope["warmup_start"] = max(scope["warmup_start"], market["requested_start"])
            return scope, market["snapshot_id"]
        return scope, self._match_market(scope, self.service.snapshots())

    def _record_plan(
        self,
        state: dict,
        turn: agent.ResearchTurn,
        prompt: str,
        scope: dict,
        snapshot_id: str | None,
        factor_pins: dict[str, str] | None,
    ) -> None:
        """Bind explicitly chosen factor vintages and record the executable plan revision."""
        for node in turn.plan["nodes"]:
            if node["tool"] == "factor" and factor_pins:
                params = node["params"]
                key = f"{params['provider']}.{params['name']}"
                if key in factor_pins:
                    params["factor_snapshot_id"] = factor_pins[key]
        check_preferences(turn.plan, turn.brief.get("factor_preferences", []))
        brief = {
            **turn.brief,
            "ranking_rules": [rule["text"] for rule in selection_rules(turn.plan)]
            + rebalance_rules(turn.plan),
        }
        state.update(
            plan=turn.plan,
            brief=brief,
            skills=turn.skills,
            snapshot_id=snapshot_id,
            start=scope["start"],
            end=scope["end"],
            market_request=scope,
            plan_revision=state["plan_revision"] + 1,
        )
        if state["title"] == "新研究":
            state["title"] = turn.plan["name"][:160]
        state["origin"] = {
            "model": turn.model,
            "trace": turn.trace,
            "skills": turn.skills,
            "brief": brief,
            "prompt": prompt,
            "session_id": state["session_id"],
            "selected_skills": list(state.get("selected_skills", [])),
            "revision": state["plan_revision"],
            "parent_run_id": state["run_id"],
            "plan": turn.plan,
        }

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
        """Preserve dialogue, inspect prior observations, and prepare a validated plan or answer.

        Args:
            session_id: Persisted conversation.
            prompt: User question, revision, or request for an explanation.
            snapshot_id: Optional UI-selected market vintage.
            start: Optional evaluation start.
            end: Optional evaluation end.
            factor_pins: Factor keys mapped to explicitly selected snapshot IDs for this proposal.
            selected_skills: Required skill identifiers. An empty list enables automatic selection.

        Returns:
            Updated conversation with a plain-language brief or an evidence-backed reply.
        """
        if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 8000:
            raise ValueError("请输入 1 至 8000 字的研究问题。")
        with self._operation(session_id, "respond") as state:
            active_id = self._pinned_market(snapshot_id or state["snapshot_id"], factor_pins)
            market = self.service.snapshot(active_id) if active_id else {}
            first, last = start or state["start"], end or state["end"]
            _scope(market.get("symbols") or DEFAULT_SYMBOLS, first, last)
            history = [
                {"role": m["role"], "content": m["content"]} for m in state["messages"][-24:]
            ]
            snapshots = self.service.snapshots()
            context, reader = self.service._research_context(
                active_id,
                first,
                last,
                state["plan"],
                state["run_id"],
            )
            from ..skills import load_skill

            chosen = (
                state.get("selected_skills", []) if selected_skills is None else selected_skills
            )
            if not isinstance(chosen, list) or not all(isinstance(key, str) for key in chosen):
                raise ValueError("指定技能须为技能名称列表。")
            for key in chosen:
                load_skill(key)
            state["selected_skills"] = list(dict.fromkeys(chosen))
            context.update(
                selected_skills=state["selected_skills"],
                history=history,
                snapshots=[
                    {k: s[k] for k in ("snapshot_id", "symbols", "start", "end")}
                    for s in snapshots[:12]
                ],
                market_request=state.get("market_request"),
                default_symbols=DEFAULT_SYMBOLS,
            )
            state["messages"].append(_message("user", prompt.strip(), "question"))
            self._save(state)

            def validate_request(plan: dict) -> None:
                self.service.validate(plan)
                required = set(factor_pins or {})
                included = {
                    f"{n['params']['provider']}.{n['params']['name']}"
                    for n in plan["nodes"]
                    if n["tool"] == "factor"
                }
                if required - included:
                    raise ValueError(
                        f"本次用户指定因子快照，请使用 factor 节点：{', '.join(sorted(required - included))}。"
                    )

            turn = agent.converse(
                prompt.strip(),
                context,
                self.service.catalog(),
                validate_request,
                read_artifact=reader,
            )
            if turn.kind == "plan":
                request = turn.market_request or {}
                if not request and active_id == state["snapshot_id"]:
                    request = state.get("market_request") or {}
                scope, selected_id = self._plan_scope(
                    market,
                    request,
                    (first, last),
                    factor_pins,
                )
                self._record_plan(
                    state,
                    turn,
                    prompt,
                    scope,
                    selected_id,
                    factor_pins,
                )
            state["messages"].append(
                _message(
                    "assistant",
                    turn.message,
                    turn.kind,
                    skills=turn.skills,
                    evidence=turn.evidence,
                    trace=turn.trace,
                    model=turn.model,
                    plan_revision=state["plan_revision"],
                )
            )
        return state

    def execute(self, session_id: str) -> dict:
        """Read the requested real inputs and execute the latest unexecuted plan revision.

        Args:
            session_id: Conversation containing an approved plan.

        Returns:
            Session with a run manifest, result summary and lineage to any earlier run.
        """
        with self._operation(session_id, "execute") as state:
            if not state["plan"]:
                raise ValueError("请先描述研究问题并生成研究方案。")
            if state["run_id"] and state["executed_revision"] == state["plan_revision"]:
                return state
            scope = state.get("market_request")
            if not state["snapshot_id"] and scope:
                state["snapshot_id"] = self.service.research_snapshot(
                    scope["symbols"], scope["warmup_start"], scope["end"]
                )
                published = self.service.snapshot(state["snapshot_id"])
                state["end"] = min(state["end"], published["end"])
                self._save(state)
            run_id = self.service.run(
                state["plan"],
                state["snapshot_id"],
                state["start"],
                state["end"],
                state["run_id"],
                _run_id=state["pending"]["run_id"],
                _origin=state["origin"],
            )
            self._finish_run(state, self.service.get_run(run_id))
        return state
