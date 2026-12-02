"""Convert completed research signals to reusable, causally dated stock observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from .definitions import Definition, nightly_time
from .store import FactorLibrary

if TYPE_CHECKING:
    from ..service import ResearchService


def import_signals(
    library: FactorLibrary,
    service: ResearchService,
    run_id: str,
    node_id: str,
    definition: Definition,
) -> dict:
    """Publish a completed signal artifact with its exact research and data lineage.

    Args:
        library: Destination registry.
        service: Workspace owning the experiment and stored market vintage.
        run_id: Completed experiment ID.
        node_id: Node with an observed 'signals' table. Labels and forward returns are ineligible.
        definition: Versioned research.* description including a formula and availability policy.

    Returns:
        Immutable published factor revision, including explicit NULLs for absent signal values.
    """
    state = service.get_run(run_id)
    if state["status"] != "completed" or "signals" not in state.get("artifacts", {}).get(
        node_id, []
    ):
        raise ValueError("只能登记已完成实验中产生 signals 的节点。")
    node = next(n for n in state["plan"]["nodes"] if n["id"] == node_id)
    values = service.table(run_id, node_id, "signals")[["date", "symbol", "value"]].copy()
    values["date"] = pd.to_datetime(values.date).dt.normalize()
    bars = service.market.bars(state["snapshot_id"])[["date", "symbol"]].copy()
    bars["date"] = pd.to_datetime(bars.date).dt.normalize()
    grid = bars.loc[bars.date.between(state["start"], state["end"])]
    merged = grid.merge(
        values,
        on=["date", "symbol"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if merged["_merge"].eq("right_only").any():
        raise ValueError("节点观测超出研究行情的股票或交易日。")
    merged["available_at"] = nightly_time(merged.date)
    lineage = {
        "source": "Quant Lab research signal",
        "run_id": run_id,
        "node_id": node_id,
        "table": "signals",
        "market_snapshot_id": state["snapshot_id"],
        "market_sha256": state.get("source_digest"),
        "plan_sha256": state.get("plan_sha256"),
        "code_sha256": state.get("code_sha256"),
        "node": node,
        "input_factors": state.get("factor_bindings", {}),
        "libraries": state.get("libraries", {}),
        "availability_basis": "研究引擎按交易日结束计算，决策截止上海时间 23:59。",
    }
    return library.publish(definition, merged, lineage)
