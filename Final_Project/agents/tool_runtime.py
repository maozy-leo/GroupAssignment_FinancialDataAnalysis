"""Compatibility helpers for local data tools and disposable CSV previews."""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Iterator

import duckdb
import numpy as np
import pandas as pd

from financial_core.data import DATABASE, market_connection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "runtime" / "cache"

# Public catalog: name -> underlying Python function (even if langchain wraps it).
TOOL_REGISTRY: dict[str, Callable[..., str]] = {}


# ---------------------------------------------------------------------------
# Read-only connections
# ---------------------------------------------------------------------------
def resolve_db_path() -> Path:
    """Return the fixed project database path or fail when absent."""
    if not DATABASE.is_file():
        raise FileNotFoundError("缺少 Final_Project/database/market.duckdb。")
    return DATABASE


def get_connection(db_path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Open the fixed market source, rejecting external database overrides.

    Args:
        db_path: Legacy path parameter, accepted only for the project database.

    Returns:
        A short-lived, read-only DuckDB connection.
    """
    if db_path is not None and Path(db_path).resolve() != DATABASE:
        raise ValueError("db_path 只允许项目内 database/market.duckdb。")
    return market_connection()


def diagnostic_connection() -> duckdb.DuckDBPyConnection:
    """Make an isolated SQL session for the optional local diagnostic tool.

    Returns:
        A connection with only the project database attached read-only.
        File, network, extension loading and Python replacement scans are off.
    """
    connection = duckdb.connect(":memory:")
    try:
        path = str(resolve_db_path()).replace("'", "''")
        connection.execute(f"ATTACH '{path}' AS market (READ_ONLY)")
        connection.execute("USE market")
        connection.execute("SET python_enable_replacements = false")
        connection.execute("SET autoinstall_known_extensions = false")
        connection.execute("SET autoload_known_extensions = false")
        connection.execute("SET enable_external_access = false")
        connection.execute("SET lock_configuration = true")
        return connection
    except Exception:
        connection.close()
        raise


@contextmanager
def connection_scope(db_path: Path | str | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a local read-only connection and close it on exit."""
    with get_connection(db_path) as connection:
        yield connection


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
    """Write a disposable CSV only for a truncated legacy tool response.

    Args:
        df: Complete table with one row per result.
        tool: Registered tool name.
        params: Arguments included in the preview filename fingerprint.

    Returns:
        The CSV path relative to the project root.
    """
    if not tool.isidentifier():
        raise ValueError("tool 应为合法的工具标识符。")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    filename = f"{tool}_{_params_hash(params)}.csv"
    path = CACHE_DIR / filename
    out.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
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
