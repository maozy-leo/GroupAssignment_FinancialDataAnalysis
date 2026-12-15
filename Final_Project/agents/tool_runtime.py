#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime helpers for the Final_Project data tools.

- DB path discovery: MARKET_DB > Final_Project/database/market.duckdb > workspace/market.duckdb
- Short-lived read-only DuckDB connections
- JSON-safe serialization (NaN/inf -> null, dates -> YYYY-MM-DD, numpy -> native)
- Large-result CSV cache under Final_Project/agents/cache/
- @tool compatibility layer and TOOL_REGISTRY

Only writes under Final_Project/agents/cache/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator

import duckdb
import numpy as np
import pandas as pd

AGENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = AGENTS_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
CACHE_DIR = AGENTS_DIR / "cache"
PROJECT_DB = PROJECT_ROOT / "database" / "market.duckdb"
WORKSPACE_DB = WORKSPACE_ROOT / "market.duckdb"

# Public catalog: name -> underlying Python function (even if langchain wraps it).
TOOL_REGISTRY: dict[str, Callable[..., str]] = {}


# ---------------------------------------------------------------------------
# DB discovery / connections
# ---------------------------------------------------------------------------
def resolve_db_path() -> Path:
    """Return the first existing DB path in the documented priority order.

    Priority: environment variable MARKET_DB, then
    Final_Project/database/market.duckdb, then <workspace>/market.duckdb.
    """
    env = os.environ.get("MARKET_DB")
    if env:
        # Explicit override: use it or fail loudly (do not silently ignore a bad override).
        p = Path(env).expanduser()
        if not p.exists():
            raise FileNotFoundError(
                f"环境变量 MARKET_DB 指向的数据库不存在：{p}。请修正 MARKET_DB 或取消该环境变量。"
            )
        return p
    for p in (PROJECT_DB, WORKSPACE_DB):
        if p.exists():
            return p
    raise FileNotFoundError(
        "找不到 market.duckdb：已依次检查 MARKET_DB、"
        f"{PROJECT_DB}、{WORKSPACE_DB}。请设置环境变量 MARKET_DB 或确认数据库文件存在。"
    )


def get_connection(db_path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Open a new read-only DuckDB connection."""
    path = Path(db_path) if db_path is not None else resolve_db_path()
    if not path.exists():
        raise FileNotFoundError(f"找不到数据库：{path}")
    return duckdb.connect(str(path), read_only=True)


@contextmanager
def connection_scope(db_path: Path | str | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Short-lived, read-only connection context manager."""
    con = get_connection(db_path)
    try:
        yield con
    finally:
        try:
            con.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# JSON safety
# ---------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    """Recursively convert objects to JSON-safe Python values.

    NaN/NaT/inf -> None; dates/timestamps -> "YYYY-MM-DD"; numpy -> native.
    """
    if obj is None:
        return None
    if obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Decimal):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, pd.Timestamp):
        return None if pd.isna(obj) else obj.strftime("%Y-%m-%d")
    if isinstance(obj, (datetime, date)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, np.datetime64):
        ts = pd.Timestamp(obj)
        return None if pd.isna(ts) else ts.strftime("%Y-%m-%d")
    if isinstance(obj, np.ndarray):
        return [json_safe(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, str):
        return obj
    # Fallback: strings for other scalar objects (e.g. UUID); pandas NA-like values.
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def to_json(obj: Any) -> str:
    """Serialize to a JSON string with allow_nan=False (no NaN/Infinity tokens)."""
    return json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False)


def error_json(message: Any) -> str:
    """Standard failure payload: {"error": "..."}."""
    return to_json({"error": str(message)})


def df_records(df: pd.DataFrame, n: int | None = None) -> list[dict]:
    """Convert a DataFrame (optionally head(n)) to JSON-safe row dicts."""
    if df is None or len(df) == 0:
        return []
    part = df if n is None else df.head(n)
    return json_safe(part.to_dict(orient="records"))


# ---------------------------------------------------------------------------
# Cache for large outputs
# ---------------------------------------------------------------------------
def _params_hash(params: dict) -> str:
    payload = json.dumps(json_safe(params), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]


def save_cache(df: pd.DataFrame, tool: str, params: dict) -> str:
    """Write a full result to agents/cache/<tool>_<hash8>.csv; return relative path."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    filename = f"{tool}_{_params_hash(params)}.csv"
    path = CACHE_DIR / filename
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# @tool compatibility layer
# ---------------------------------------------------------------------------
try:  # optional dependency
    from langchain_core.tools import tool as _lc_tool  # type: ignore
except Exception:  # pragma: no cover - env currently has no langchain_core
    _lc_tool = None


def tool(fn: Callable[..., str]) -> Callable[..., str]:
    """Register a data tool; use langchain_core.tools.tool when available.

    The original function is always recorded in TOOL_REGISTRY, so self-check and
    workflows can call it without langchain installed.
    """
    TOOL_REGISTRY[fn.__name__] = fn
    if _lc_tool is not None:
        try:
            return _lc_tool(fn)
        except Exception:
            return fn
    return fn


def call_tool(name: str, **kwargs) -> str:
    """Call a registered data tool by name."""
    if name not in TOOL_REGISTRY:
        raise KeyError(f"未知工具：{name}")
    return TOOL_REGISTRY[name](**kwargs)
