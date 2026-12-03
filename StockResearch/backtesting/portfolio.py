"""Daily portfolio construction, timing and cost-matched benchmark replay."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from .lab import backtest_scope, warmup_start

if TYPE_CHECKING:
    from ..service import ResearchService


def portfolio_plan(allocation: dict, execution: dict, signals: dict) -> dict:
    """Compose portfolio construction and optional signals using the research engine.

    Args:
        allocation: Parameters of the allocate node, including method and risk constraints.
        execution: Backtest costs and trading constraints shared by both ledgers.
        signals: Optional alpha and timing expressions over daily close and volume.

    Returns:
        A replayable graph comparing net portfolio NAV with an equal-weight benchmark.
    """
    allocation = {"frequency": "daily", **allocation}
    nodes = []
    inputs = {"prices": "market"}
    for role, formula in signals.items():
        nodes.append(
            {
                "id": role,
                "tool": "expression",
                "inputs": {"prices": "market"},
                "params": {"formula": formula},
            }
        )
    if "alpha" in signals:
        inputs["alpha"] = "alpha"
    nodes.append({"id": "portfolio", "tool": "allocate", "inputs": inputs, "params": allocation})
    weights = "portfolio"
    if "timing" in signals:
        weights = "timed"
        nodes.append(
            {
                "id": weights,
                "tool": "timing_overlay",
                "inputs": {"weights": "portfolio", "gate": "timing"},
                "params": {},
            }
        )
    nodes.append(
        {
            "id": "equal",
            "tool": "allocate",
            "inputs": {"prices": "market"},
            "params": {
                "method": "equal",
                "max_weight": 1,
                "lookback": allocation.get("lookback", 60),
                "frequency": allocation["frequency"],
            },
        }
    )
    for identifier, source in (("strategy", weights), ("benchmark", "equal")):
        nodes.append(
            {
                "id": identifier,
                "tool": "backtest",
                "inputs": {"prices": "market", "weights": source},
                "params": execution.copy(),
            }
        )
    nodes.append(
        {
            "id": "comparison",
            "tool": "compare",
            "inputs": {"left": "strategy", "right": "benchmark"},
            "params": {},
        }
    )
    return {"name": "日频组合与择时", "nodes": nodes}


def validate_portfolio(service: ResearchService, request: dict) -> dict:
    """Resolve the portfolio scope and validate every component before queuing work.

    Args:
        service: Local market and experiment workspace.
        request: Window, symbols or snapshot, allocation, execution and signals objects.

    Returns:
        Normalized request accepted by the background worker.
    """
    keys = {
        "start",
        "end",
        "symbols",
        "snapshot_id",
        "allocation",
        "execution",
        "signals",
        "warmup_start",
    }
    if not isinstance(request, dict) or set(request) - keys:
        raise ValueError("组合回测请求应为已登记字段组成的对象。")
    symbols, snapshot, start, end = backtest_scope(service, request)
    settings = {key: request.get(key, {}) for key in ("allocation", "execution", "signals")}
    if not all(isinstance(value, dict) for value in settings.values()):
        raise ValueError("allocation、execution 和 signals 均须为对象。")
    if set(settings["signals"]) - {"alpha", "timing"}:
        raise ValueError("signals 仅支持 alpha 与 timing。")
    service.validate(portfolio_plan(**settings))
    warmup = request.get("warmup_start")
    if warmup is not None:
        if (
            snapshot
            or not isinstance(warmup, str)
            or date.fromisoformat(warmup).isoformat() != warmup
            or warmup > start
        ):
            raise ValueError("本地股票池的 warmup_start 须为不晚于起点的 ISO 日期。")
    return {
        "start": start,
        "end": end,
        "snapshot_id": snapshot,
        "symbols": [] if snapshot else symbols,
        "warmup_start": warmup,
        **settings,
    }


def run_portfolio_backtest(service: ResearchService, request: dict) -> dict:
    """Execute a validated portfolio request and persist both ordinary research ledgers.

    Args:
        service: Workspace for snapshot selection, execution and artifact storage.
        request: Parameters accepted by validate_portfolio.

    Returns:
        Immutable market snapshot ID and completed experiment ID.
    """
    params = validate_portfolio(service, request)
    start, end = params["start"], params["end"]
    snapshot = params["snapshot_id"]
    if not snapshot:
        first = params["warmup_start"]
        if not first:
            first = warmup_start(service, start)
            history_start = service.warehouse_status().get("start") or first
            sessions = service.hub.sessions(history_start, start)
            # One previous close for returns and one for the first opening decision.
            needed = params["allocation"].get("lookback", 60) + 2
            if sessions:
                first = min(first, sessions[-min(len(sessions), needed)])
        snapshot = service.warehouse_subset(params["symbols"], first, end)
    plan = portfolio_plan(params["allocation"], params["execution"], params["signals"])
    run = service.run(
        plan,
        snapshot,
        start,
        end,
        _origin={"source": "portfolio_backtest", "request": params},
    )
    return {"snapshot_id": snapshot, "run_id": run}
