"""Bind logical graph inputs to immutable per-stock factor observations."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .factors import FactorStore


def bind_factors(
    store: FactorStore,
    market_id: str,
    nodes: list[dict],
    locked: dict | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Resolve available vintages, materialize missing factors, and verify market identity.

    Args:
        store: Factor library connected to the market warehouse.
        market_id: Immutable source market snapshot.
        nodes: Validated factor nodes, including optional explicitly chosen vintages.
        locked: Previously resolved node bindings for an exact experiment replay.

    Returns:
        Per-node input panels [dates, stocks] and a persistable lineage record.
    """
    keys = {item["factor_key"] for item in store.catalog()}
    vintages = store.snapshots(market_id)
    by_key: dict[str, str] = {}
    for item in vintages:
        for key in item["factor_keys"]:
            by_key.setdefault(key, item["factor_snapshot_id"])

    bindings: dict[str, dict] = {}
    needed: dict[str, set[str]] = defaultdict(set)
    for node in nodes:
        params = node["params"]
        name = node["id"]
        key = f"{params['provider']}.{params['name']}"
        if key not in keys:
            raise ValueError(f"未知因子 {key}，请使用当前目录中的名称。")
        old = (locked or {}).get(name, {})
        if locked is not None and (
            old.get("factor_key") != key or old.get("market_snapshot_id") != market_id
        ):
            raise ValueError(f"无法用原实验的因子版本重放节点 {name}。")
        vintage = (
            old.get("factor_snapshot_id") or params.get("factor_snapshot_id") or by_key.get(key)
        )
        bindings[name] = {
            "factor_key": key,
            "factor_snapshot_id": vintage,
            "market_snapshot_id": market_id,
        }
        if not vintage:
            needed[params["provider"]].add(key)

    for requested in needed.values():
        vintage = store.materialize(market_id, sorted(requested))
        for item in bindings.values():
            if not item["factor_snapshot_id"] and item["factor_key"] in requested:
                item["factor_snapshot_id"] = vintage
    panels = {
        name: store.panel(item["factor_snapshot_id"], item["factor_key"], market_id)
        for name, item in bindings.items()
    }
    return panels, bindings
