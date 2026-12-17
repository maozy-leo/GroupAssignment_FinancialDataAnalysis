#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data tools (@tool) for the Final_Project E research workspace.

Implements the 17 tools specified in agents/TOOLS.md.  All tools are read-only,
return JSON strings, and never call the network.  Large results are truncated
and the full rows are written to Final_Project/agents/cache/*.csv.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

try:  # package import
    from .tool_runtime import (
        CACHE_DIR,
        PROJECT_ROOT,
        TOOL_REGISTRY,
        connection_scope,
        df_records,
        error_json,
        json_safe,
        get_connection,
        resolve_db_path,
        save_cache,
        to_json,
        tool,
    )
except ImportError:  # run as a plain script from the agents directory
    from tool_runtime import (  # type: ignore
        CACHE_DIR,
        PROJECT_ROOT,
        TOOL_REGISTRY,
        connection_scope,
        df_records,
        error_json,
        get_connection,
        json_safe,
        resolve_db_path,
        save_cache,
        to_json,
        tool,
    )


SYMBOL_RE = re.compile(r"^\d{6}\.(SH|SZ|BJ)$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

PRICE_FIELDS = [
    "date", "symbol", "open", "high", "low", "close",
    "adj_open", "adj_high", "adj_low", "adj_close", "adj_factor",
    "volume", "amount", "tradable", "is_st",
]
FUND_FIELDS = [
    "date", "symbol", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm",
    "total_market_cap", "circulating_a_market_cap", "industry",
]
DEFAULT_PRICE_FIELDS = [
    "date", "symbol", "open", "high", "low", "close", "adj_close",
    "adj_factor", "volume", "amount", "tradable", "is_st",
]
DEFAULT_FUND_FIELDS = list(FUND_FIELDS)
DEFAULT_PANEL_FIELDS = [
    "date", "symbol", "industry", "close", "adj_close", "volume", "amount",
    "tradable", "is_st", "total_market_cap", "pe_ttm", "pb_mrq",
]
EVENT_FEATURES = ["log_mktcap", "pe_ttm", "pb_mrq", "ret_60", "vol_60", "turnover_20"]
EVENT_TYPES = [
    "st_enter", "st_exit", "suspend_start", "suspend_resume",
    "limit_up", "limit_down", "one_price_limit", "extreme_move", "volume_spike",
]
QUALITY_CHECKS = [
    "duplicate_keys", "calendar_gaps", "high_lt_low", "nonpositive_prices",
    "zero_volume", "extreme_returns", "suspension_runs",
    "adj_factor_consistency", "fundamental_missing",
]
HARD_QUERY_CAP = 200_000
ASOF_FUND_FIELDS = [
    "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "total_market_cap",
    "circulating_a_market_cap", "industry",
]
ASOF_PRICE_FIELDS = [
    "open", "high", "low", "close", "adj_close", "adj_factor",
    "volume", "amount", "tradable", "is_st",
]


# ===========================================================================
# Validation helpers
# ===========================================================================
def _err(exc: Any) -> str:
    """Return {"error": "..."} for a readable failure."""
    return error_json(str(exc))


def _symbols_arg(value: Any, *, max_n: int = 50, required: bool = True,
                 argname: str = "symbols") -> list[str] | None:
    if value is None:
        if required:
            raise ValueError(f"{argname} 不能为空；需要 6 位数字加 .SH/.SZ/.BJ 后缀")
        return None
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        raise ValueError(f"{argname} 需要代码字符串或代码列表，例如 [\"600000.SH\"]")
    if len(raw) == 0:
        if required:
            raise ValueError(f"{argname} 不能为空")
        return None
    cleaned: list[str] = []
    for s in raw:
        if not isinstance(s, str):
            raise ValueError(f"{argname} 中的代码必须是字符串")
        s = s.strip()
        if not SYMBOL_RE.match(s):
            raise ValueError(
                f"symbol 格式非法：{s!r}；需要 6 位数字加 .SH/.SZ/.BJ 后缀（例如 600000.SH）"
            )
        cleaned.append(s)
    uniq = sorted(set(cleaned))
    if len(uniq) > max_n:
        raise ValueError(f"{argname} 最多支持 {max_n} 个代码，当前 {len(uniq)} 个")
    return uniq


def _exchange_arg(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("exchange 只能是 SH、SZ 或 BJ")
    ex = value.strip().upper().lstrip(".")
    if ex not in ("SH", "SZ", "BJ"):
        raise ValueError("exchange 只能是 SH、SZ 或 BJ")
    return ex


def _date_arg(value: Any, name: str = "date") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} 需要 YYYY-MM-DD 字符串，收到 {type(value).__name__}")
    s = value.strip()
    if not DATE_RE.match(s):
        raise ValueError(f"{name} 需要 YYYY-MM-DD 格式，收到 {value!r}")
    try:
        date.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"{name} 不是有效日期：{value!r}") from exc
    return s


def _range_args(start: Any, end: Any, *, required: bool = False) -> tuple[str | None, str | None]:
    s = _date_arg(start, "start")
    e = _date_arg(end, "end")
    if required and (s is None or e is None):
        raise ValueError("start 和 end 都必须提供（YYYY-MM-DD）")
    if s is not None and e is not None and s > e:
        raise ValueError(f"start 不能晚于 end：start={s}, end={e}")
    return s, e


def _max_rows_arg(value: Any, default: int, *, maximum: int = 2000) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"max_rows 必须是 1 到 {maximum} 的整数")
    v = int(value)
    if v < 1 or v > maximum:
        raise ValueError(f"max_rows 必须在 1 到 {maximum} 之间，收到 {value}")
    return v


def _int_arg(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} 必须是 {minimum} 到 {maximum} 的整数")
    v = int(value)
    if v < minimum or v > maximum:
        raise ValueError(f"{name} 必须在 {minimum} 到 {maximum} 之间，收到 {value}")
    return v


def _float_arg(value: Any, name: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} 必须是 {minimum} 到 {maximum} 之间的数值")
    v = float(value)
    if not math.isfinite(v) or v < minimum or v > maximum:
        raise ValueError(f"{name} 必须在 {minimum} 到 {maximum} 之间，收到 {value}")
    return v


def _fields_arg(fields: Any, allowed: list[str], default: list[str],
                always: tuple[str, ...] = ("date", "symbol")) -> list[str]:
    if fields is None:
        cols = list(default)
    elif isinstance(fields, str):
        cols = [x.strip() for x in fields.split(",") if x.strip()]
        if not cols:
            raise ValueError("fields 不能为空")
    elif isinstance(fields, (list, tuple)):
        cols = list(fields)
    else:
        raise ValueError("fields 需要字段名列表或逗号分隔字符串")
    if len(cols) == 0:
        raise ValueError("fields 不能为空")
    for c in cols:
        if not isinstance(c, str) or c not in allowed:
            raise ValueError(f"未知字段：{c!r}；可用字段：{allowed}")
    seen: list[str] = []
    for c in cols:
        if c not in seen:
            seen.append(c)
    out = [c for c in always if c not in seen] + seen
    return out


def _limit_pct_note(board: str, is_st: bool, day: date, override: float | None) -> tuple[float | None, str]:
    if override is not None:
        return float(override), "override_limit_pct"
    if board in ("main_sh", "main_sz"):
        return (0.05 if is_st else 0.10), ("main_st_5pct" if is_st else "main_10pct")
    if board == "chinext":
        if day < date(2020, 8, 24):
            return (0.05 if is_st else 0.10), (
                "chinext_pre_reform_st_5pct" if is_st else "chinext_pre_reform_10pct"
            )
        return 0.20, ("chinext_st_20pct" if is_st else "chinext_20pct")
    if board == "star":
        return 0.20, ("star_st_20pct" if is_st else "star_20pct")
    if board == "bse":
        return 0.30, "bse_30pct"
    return None, "unknown_board"


def _board_of(symbol: str) -> str:
    p = symbol[:3]
    if symbol.endswith(".SH"):
        if p in ("688", "689"):
            return "star"
        if p in ("600", "601", "603", "605"):
            return "main_sh"
    elif symbol.endswith(".SZ"):
        if p in ("300", "301", "302"):
            return "chinext"
        if p in ("000", "001", "002", "003"):
            return "main_sz"
    elif symbol.endswith(".BJ"):
        return "bse"
    return "unknown"


def _round_half_up(x: float, nd: int = 2) -> float:
    q = Decimal("1").scaleb(-nd)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def _sql_in_clause(symbols: list[str] | None, column: str = "symbol") -> tuple[str, list[str]]:
    if symbols is None:
        return "", []
    return f" AND {column} IN ({', '.join(['?'] * len(symbols))})", list(symbols)


def _data_range(con: duckdb.DuckDBPyConnection) -> tuple[date, date]:
    row = con.execute("SELECT MIN(date), MAX(date) FROM prices").fetchone()
    if row is None or row[0] is None:
        raise ValueError("prices 表为空，无法确定日期范围")
    return row[0], row[1]


def _effective_range(con: duckdb.DuckDBPyConnection, start: str | None,
                     end: str | None) -> tuple[str, str]:
    dmin, dmax = _data_range(con)
    s = start or dmin.isoformat()
    e = end or dmax.isoformat()
    if s > e:
        raise ValueError(f"start 不能晚于 end：start={s}, end={e}")
    return s, e


def _pack_rows(tool_name: str, df: pd.DataFrame, params: dict, *,
               max_rows: int, note: str = "", extra: dict | None = None) -> str:
    total = int(len(df))
    truncated = total > max_rows
    saved_to = None
    out_df = df
    if truncated:
        saved_to = save_cache(df, tool_name, params)
        out_df = df.head(max_rows)
    payload: dict[str, Any] = {
        "tool": tool_name,
        "data_state": "真实",
        "is_simulated": False,
        "params": params,
        "rows": df_records(out_df),
        "n_rows": int(len(out_df)),
        "n_rows_total": total,
        "truncated": bool(truncated),
        "saved_to": saved_to,
    }
    if extra:
        payload.update(extra)
    if note:
        payload["note"] = note
    return to_json(payload)


# ===========================================================================
# Reusable internal data helpers (pure-ish; callers may supply a read-only con)
# ===========================================================================
def _load_prices_df(con: duckdb.DuckDBPyConnection, symbols: list[str],
                    start: str | None = None, end: str | None = None,
                    fields: list[str] | None = None) -> pd.DataFrame:
    cols = _fields_arg(fields, PRICE_FIELDS, DEFAULT_PRICE_FIELDS)
    s, e = _effective_range(con, start, end)
    ph = ", ".join(["?"] * len(symbols))
    sql = (
        f"SELECT {', '.join(cols)} FROM prices "
        f"WHERE symbol IN ({ph}) AND date >= ? AND date <= ? "
        "ORDER BY symbol, date"
    )
    return con.execute(sql, [*symbols, date.fromisoformat(s), date.fromisoformat(e)]).df()


def _load_fundamentals_df(con: duckdb.DuckDBPyConnection, symbols: list[str],
                          start: str | None = None, end: str | None = None,
                          fields: list[str] | None = None) -> pd.DataFrame:
    cols = _fields_arg(fields, FUND_FIELDS, DEFAULT_FUND_FIELDS)
    s, e = _effective_range(con, start, end)
    ph = ", ".join(["?"] * len(symbols))
    sql = (
        f"SELECT {', '.join(cols)} FROM fundamentals "
        f"WHERE symbol IN ({ph}) AND date >= ? AND date <= ? "
        "ORDER BY symbol, date"
    )
    return con.execute(sql, [*symbols, date.fromisoformat(s), date.fromisoformat(e)]).df()


def _load_panel_df(con: duckdb.DuckDBPyConnection, start: str, end: str,
                   symbols: list[str] | None = None, industry: str | None = None,
                   fields: list[str] | None = None) -> pd.DataFrame:
    cols = _fields_arg(fields, sorted(set(PRICE_FIELDS + FUND_FIELDS)), DEFAULT_PANEL_FIELDS)
    s, e = _effective_range(con, start, end)
    select_exprs = []
    for c in cols:
        if c in ("date", "symbol"):
            select_exprs.append(f"p.{c}")
        elif c == "industry":
            select_exprs.append("f.industry")
        elif c in PRICE_FIELDS:
            select_exprs.append(f"p.{c}")
        elif c in FUND_FIELDS:
            select_exprs.append(f"f.{c}")
        else:  # defensive
            raise ValueError(f"未知字段：{c}")
    sql = (
        f"SELECT {', '.join(select_exprs)} FROM prices p "
        "LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date "
        "WHERE p.date >= ? AND p.date <= ?"
    )
    params: list[Any] = [date.fromisoformat(s), date.fromisoformat(e)]
    cls, sym_params = _sql_in_clause(symbols, "p.symbol")
    sql += cls
    params += sym_params
    if industry is not None:
        sql += " AND f.industry = ?"
        params.append(industry)
    sql += " ORDER BY p.date, p.symbol"
    return con.execute(sql, params).df()


def _returns_df(con: duckdb.DuckDBPyConnection, symbols: list[str],
                start: str | None = None, end: str | None = None,
                return_type: str = "simple") -> pd.DataFrame:
    if return_type not in ("simple", "log"):
        raise ValueError("return_type 只能是 simple 或 log")
    s, e = _effective_range(con, start, end)
    ph = ", ".join(["?"] * len(symbols))
    expr = (
        "adj_close / prev_adj_close - 1"
        if return_type == "simple"
        else "LN(adj_close / prev_adj_close)"
    )
    sql = f"""
        WITH x AS (
            SELECT symbol, date, adj_close, tradable, is_st,
                   LAG(adj_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_adj_close
            FROM prices
            WHERE symbol IN ({ph})
        )
        SELECT date, symbol, adj_close, prev_adj_close,
               CASE
                   WHEN prev_adj_close IS NULL THEN NULL
                   WHEN tradable IS FALSE THEN 0.0
                   WHEN prev_adj_close > 0 AND adj_close IS NOT NULL AND adj_close > 0
                       THEN {expr}
                   ELSE NULL
               END AS ret,
               tradable, is_st
        FROM x
        WHERE date >= ? AND date <= ?
        ORDER BY symbol, date
    """
    return con.execute(
        sql, [*symbols, date.fromisoformat(s), date.fromisoformat(e)]
    ).df()


def _st_events_all_df(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """All ST false->true transitions with n_pre/n_post/tradable/industry."""
    sql = """
        WITH base AS (
            SELECT p.symbol, p.date, p.is_st, p.tradable,
                   LAG(p.is_st) OVER (PARTITION BY p.symbol ORDER BY p.date) AS prev_st,
                   ROW_NUMBER() OVER (PARTITION BY p.symbol ORDER BY p.date) AS rn,
                   COUNT(*) OVER (PARTITION BY p.symbol) AS n_obs
            FROM prices p
        ),
        events AS (
            SELECT symbol, date AS event_date, tradable, rn - 1 AS n_pre,
                   n_obs - rn AS n_post
            FROM base
            WHERE is_st IS TRUE AND prev_st IS FALSE AND rn > 1
        )
        SELECT e.symbol, e.event_date, e.tradable, e.n_pre, e.n_post,
               f.industry
        FROM events e
        LEFT JOIN fundamentals f ON f.symbol = e.symbol AND f.date = e.event_date
        ORDER BY e.event_date, e.symbol
    """
    return con.execute(sql).df()


def _events_df(con: duckdb.DuckDBPyConnection, min_pre: int = 250,
               min_post: int = 60, require_tradable: bool = True) -> pd.DataFrame:
    """Apply the t1 filters and return final events with EV ids."""
    raw = _st_events_all_df(con)
    ev = raw[raw["n_pre"] >= min_pre]
    ev = ev[ev["n_post"] >= min_post]
    if require_tradable:
        ev = ev[ev["tradable"] == True]  # noqa: E712
    ev = ev.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True).copy()
    ev.insert(0, "event_id", [f"EV{i:04d}" for i in range(1, len(ev) + 1)])
    ev["year"] = pd.to_datetime(ev["event_date"]).dt.year.astype(int)
    ev["event_date"] = pd.to_datetime(ev["event_date"]).dt.strftime("%Y-%m-%d")
    return ev[["event_id", "symbol", "event_date", "year", "industry", "n_pre", "n_post", "tradable"]]


# ===========================================================================
# 2.1 Metadata tools
# ===========================================================================
@tool
def get_data_status() -> str:
    """查看数据库表、行数、日期范围、股票/行业覆盖与缺失概况。

    Args:
        无。
    Returns:
        JSON 字符串：tool/data_state/tables/date_range/n_trading_dates/n_symbols/
        n_industries/industry_missing_pct/boards/has_stock_names/n_stock_names/
        n_stock_names_missing/n_symbols_with_stock_name/stock_name_coverage_pct/
        st/note；失败返回 {"error": "可读原因"}。
    """
    try:
        with connection_scope() as con:
            tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
            if "prices" not in tables or "fundamentals" not in tables:
                raise ValueError("数据库缺少 prices 或 fundamentals 表")
            n_price, dmin, dmax, n_dates, n_symbols = con.execute(
                "SELECT COUNT(*), MIN(date), MAX(date), COUNT(DISTINCT date), "
                "COUNT(DISTINCT symbol) FROM prices"
            ).fetchone()
            n_fund, n_ind, n_ind_null = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT industry), "
                "COUNT(*) FILTER (WHERE industry IS NULL) FROM fundamentals"
            ).fetchone()
            n_st_rows = con.execute("SELECT COUNT(*) FROM prices WHERE is_st IS TRUE").fetchone()[0]
            n_st_symbols = con.execute(
                "SELECT COUNT(DISTINCT symbol) FROM prices WHERE is_st IS TRUE"
            ).fetchone()[0]
            n_untradable = con.execute(
                "SELECT COUNT(*) FROM prices WHERE tradable IS FALSE"
            ).fetchone()[0]
            boards = {k: 0 for k in ("SH", "SZ", "BJ")}
            for suffix, n in con.execute(
                "SELECT RIGHT(symbol, 3), COUNT(DISTINCT symbol) FROM prices GROUP BY 1"
            ).fetchall():
                key = str(suffix).lstrip(".")
                if key in boards:
                    boards[key] = int(n)
            has_stock_names = "stock_names" in tables
            n_stock_names = 0
            n_stock_names_missing = 0
            n_symbols_with_stock_name = 0
            if has_stock_names:
                n_stock_names, n_stock_names_missing = con.execute(
                    "SELECT COUNT(*), COUNT(*) FILTER (WHERE stock_name IS NULL OR TRIM(stock_name) = '') "
                    "FROM stock_names"
                ).fetchone()
                n_symbols_with_stock_name = con.execute(
                    "SELECT COUNT(DISTINCT p.symbol) FROM prices p "
                    "JOIN stock_names n ON n.symbol = p.symbol "
                    "WHERE TRIM(COALESCE(n.stock_name, '')) <> ''"
                ).fetchone()[0]
            stock_name_coverage_pct = (
                round(100.0 * int(n_symbols_with_stock_name) / int(n_symbols), 2)
                if n_symbols else None
            )
            payload = {
                "tool": "get_data_status",
                "data_state": "真实",
                "is_simulated": False,
                "db_path": str(resolve_db_path()),
                "read_only": True,
                "tables": {
                    "prices": int(n_price),
                    "fundamentals": int(n_fund),
                    "stock_names": int(n_stock_names),
                },
                "date_range": {
                    "start": dmin.isoformat() if dmin else None,
                    "end": dmax.isoformat() if dmax else None,
                },
                "n_trading_dates": int(n_dates),
                "n_symbols": int(n_symbols),
                "n_industries": int(n_ind),
                "industry_missing_pct": round(100.0 * int(n_ind_null) / int(n_fund), 2)
                if n_fund else None,
                "boards": boards,
                "has_stock_names": bool(has_stock_names),
                "n_stock_names": int(n_stock_names),
                "n_stock_names_missing": int(n_stock_names_missing),
                "n_symbols_with_stock_name": int(n_symbols_with_stock_name),
                "stock_name_coverage_pct": stock_name_coverage_pct,
                "st": {
                    "n_st_rows": int(n_st_rows),
                    "n_st_symbols": int(n_st_symbols),
                    "n_untradable_rows": int(n_untradable),
                },
                "note": "真实市场数据；本地只读缓存；无网络调用；"
                + (
                    f"当前库含 stock_names 表（证券简称，{int(n_stock_names)} 行；"
                    f"价格表 {int(n_symbols)} 只股票中 {int(n_symbols_with_stock_name)} 只有简称）；"
                    if has_stock_names else "当前库无 stock_names 表；"
                )
                + f"当前库无 .BJ 数据；数据截止 {dmax.isoformat() if dmax else 'N/A'}。",
            }
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def get_trading_calendar(start: str | None = None, end: str | None = None) -> str:
    """返回指定区间的交易日列表（取自 prices 的 distinct date）。

    Args:
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
    Returns:
        JSON 字符串：dates（ISO 日期列表）、n_dates、start、end、note；
        失败返回 {"error": "可读原因"}。
    """
    try:
        s_req, e_req = _range_args(start, end)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            rows = con.execute(
                "SELECT DISTINCT date FROM prices WHERE date >= ? AND date <= ? ORDER BY 1",
                [date.fromisoformat(s), date.fromisoformat(e)],
            ).fetchall()
            dates = [r[0].isoformat() for r in rows]
            payload = {
                "tool": "get_trading_calendar",
                "data_state": "真实",
                "is_simulated": False,
                "start": s,
                "end": e,
                "dates": dates,
                "n_dates": len(dates),
                "note": "交易日取自 prices 的 distinct date（任一股有行情即计入）；"
                "区间内无交易日时 dates=[]；事件时间轴应用个股自身行序。",
            }
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def _strip_sql_for_guard(sql: str) -> str:
    """Remove string literals and comments for the read-only SQL guard."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            q = ch
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == q:
                    if i + 1 < n and sql[i + 1] == q:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
        elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|COPY|ATTACH|DETACH|"
    r"PRAGMA|INSTALL|LOAD|EXPORT|IMPORT|CALL|SET|RESET|GRANT|REVOKE|VACUUM|CHECKPOINT|"
    r"COMMENT)\b",
    flags=re.IGNORECASE,
)
# REPLACE is a read-only string function (REPLACE(...)) but also a DML statement
# (REPLACE INTO ...).  Allow the function form; block only statement-level use.
_REPLACE_STATEMENT_SQL = re.compile(r"(?is)^\s*REPLACE\b|\bREPLACE\s+INTO\b")


def _guard_sql(sql: Any) -> str:
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("sql 不能为空，且必须是 SELECT 或 WITH ... SELECT 只读查询")
    s = sql.strip()
    if s.endswith(";"):
        s = s[:-1].strip()
    cleaned = _strip_sql_for_guard(s)
    if ";" in cleaned:
        raise ValueError("一次只允许一条 SQL 语句（检测到多个分号）")
    first = re.match(r"\s*([A-Za-z]+)", cleaned)
    if not first or first.group(1).upper() not in ("SELECT", "WITH"):
        raise ValueError("只允许单条 SELECT 或 WITH ... SELECT 只读查询")
    r = _REPLACE_STATEMENT_SQL.search(cleaned)
    if r:
        raise ValueError(
            "只读查询不允许语句级 REPLACE（REPLACE INTO / 以 REPLACE 开头的写语句）；"
            "REPLACE() 只读函数可以正常使用"
        )
    m = _FORBIDDEN_SQL.search(cleaned)
    if m:
        raise ValueError(f"只读查询不允许使用关键字 {m.group(1).upper()}")
    return s


def _unique_columns(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for c in cols:
        base = c
        if base not in seen:
            seen[base] = 1
            out.append(base)
        else:
            seen[base] += 1
            out.append(f"{base}_{seen[base]}")
    return out


@tool
def query_sql(sql: str, max_rows: int = 100, timeout_seconds: int = 10) -> str:
    """执行只读 SELECT/WITH SQL，返回前 max_rows 行（可复核数据）。

    Args:
        sql: 单条 SELECT 或 WITH ... SELECT；禁止 DDL/DML/ATTACH/COPY 等；
            只读函数 REPLACE(...) 允许，语句级 REPLACE INTO / 以 REPLACE 开头的写语句禁止。
        max_rows: 返回 JSON 的最大行数（1-1000），默认 100。
        timeout_seconds: 查询超时秒数（1-60），默认 10；可通过中断连接实现。
    Returns:
        JSON 字符串：columns/rows/n_rows/n_rows_total/truncated/elapsed_ms/saved_to；
        失败返回 {"error": "可读原因"}。
    """
    try:
        query = _guard_sql(sql)
        max_rows = _max_rows_arg(max_rows, 100, maximum=1000)
        timeout_seconds = _int_arg(timeout_seconds, "timeout_seconds", minimum=1, maximum=60)
        con = None
        timer = None
        timed_out = False
        started = time.perf_counter()
        try:
            con = get_connection()
            if hasattr(con, "interrupt"):
                def _interrupt() -> None:
                    nonlocal timed_out
                    timed_out = True
                    try:
                        con.interrupt()
                    except Exception:
                        pass
                timer = threading.Timer(timeout_seconds, _interrupt)
                timer.daemon = True
                timer.start()
            cur = con.execute(query)
            cols = _unique_columns([d[0] for d in cur.description])
            fetched = cur.fetchmany(HARD_QUERY_CAP + 1)
        except Exception as exc:  # noqa: BLE001
            if timed_out:
                raise ValueError(f"查询超时（超过 {timeout_seconds} 秒）") from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        if len(fetched) > HARD_QUERY_CAP:
            raise ValueError(
                f"查询结果超过 {HARD_QUERY_CAP} 行，请使用聚合、LIMIT 或缩小范围"
            )
        total = len(fetched)
        rows_list = [dict(zip(cols, row)) for row in fetched]
        df = pd.DataFrame(rows_list, columns=cols) if rows_list else pd.DataFrame(columns=cols)
        truncated = total > max_rows
        saved_to = None
        if truncated:
            saved_to = save_cache(
                df, "query_sql", {"sql": query, "timeout_seconds": timeout_seconds}
            )
            df = df.head(max_rows)
        payload = {
            "tool": "query_sql",
            "data_state": "真实",
            "is_simulated": False,
            "params": {
                "sql": query,
                "max_rows": max_rows,
                "timeout_seconds": timeout_seconds,
            },
            "columns": cols,
            "rows": df_records(df),
            "n_rows": int(len(df)),
            "n_rows_total": int(total),
            "truncated": bool(truncated),
            "elapsed_ms": elapsed_ms,
            "saved_to": saved_to,
            "note": "只读单条 SELECT/WITH；已拦截 DDL/DML/ATTACH/COPY/PRAGMA/INSTALL/LOAD 等；"
            "NaN/inf 已转为 null。",
        }
        return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


# ===========================================================================
# 2.2 Read tools
# ===========================================================================
@tool
def load_prices(symbols: list[str] | str, start: str | None = None, end: str | None = None,
                fields: list[str] | None = None, max_rows: int = 200) -> str:
    """读取指定股票的日频行情（支持未复权/前复权字段选择）。

    Args:
        symbols: 1-50 个代码（6 位数字 + .SH/.SZ/.BJ），字符串或列表。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        fields: prices 字段子集；默认 date,symbol,open,high,low,close,adj_close,
            adj_factor,volume,amount,tradable,is_st；date,symbol 始终返回。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 200；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows/n_rows/n_rows_total/truncated/saved_to/missing_symbols/note；
        失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50)
        s_req, e_req = _range_args(start, end)
        cols = _fields_arg(fields, PRICE_FIELDS, DEFAULT_PRICE_FIELDS)
        max_rows = _max_rows_arg(max_rows, 200, maximum=2000)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            df = _load_prices_df(con, syms, s, e, cols)
            present = set(df["symbol"].unique().tolist()) if len(df) else set()
            missing = [x for x in syms if x not in present]
            params = {"symbols": syms, "start": s, "end": e, "fields": cols, "max_rows": max_rows}
            note = (
                "close 未复权、adj_close 前复权；停牌行保留（tradable=false，volume=amount=0）；"
                "不删行、不插补；区间内无数据的代码列入 missing_symbols。"
            )
            if len(df) == 0:
                note = "区间内未找到任何行情数据（" + note + "）"
            return _pack_rows(
                "load_prices", df, params, max_rows=max_rows, note=note,
                extra={"missing_symbols": missing},
            )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def load_fundamentals(symbols: list[str] | str, start: str | None = None, end: str | None = None,
                      fields: list[str] | None = None, max_rows: int = 200) -> str:
    """读取指定股票的日频估值、市值与行业数据。

    Args:
        symbols: 1-50 个代码（6 位数字 + .SH/.SZ/.BJ）。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        fields: fundamentals 字段子集；默认全部 9 个（含 date,symbol）；date,symbol 始终返回。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 200；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows/n_rows/n_rows_total/truncated/saved_to/missing_symbols/note；
        失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50)
        s_req, e_req = _range_args(start, end)
        cols = _fields_arg(fields, FUND_FIELDS, DEFAULT_FUND_FIELDS)
        max_rows = _max_rows_arg(max_rows, 200, maximum=2000)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            df = _load_fundamentals_df(con, syms, s, e, cols)
            present = set(df["symbol"].unique().tolist()) if len(df) else set()
            missing = [x for x in syms if x not in present]
            params = {"symbols": syms, "start": s, "end": e, "fields": cols, "max_rows": max_rows}
            note = (
                "停牌日 pe_ttm/pb_mrq/pcf_ncf_ttm 为空；ps_ttm、市值、行业亦可能缺失；"
                "缺失不插补；industry 为当日或最近一期快照；T 前取值请用 asof_lookup。"
            )
            if len(df) == 0:
                note = "区间内未找到任何基本面数据（" + note + "）"
            return _pack_rows(
                "load_fundamentals", df, params, max_rows=max_rows, note=note,
                extra={"missing_symbols": missing},
            )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def load_panel(start: str, end: str, symbols: list[str] | None = None,
               industry: str | None = None, fields: list[str] | None = None,
               max_rows: int = 300) -> str:
    """按日期区间读取 prices 与 fundamentals 的横向面板（按 date+symbol 连接）。

    Args:
        start: 起始日期 YYYY-MM-DD（含）。
        end: 结束日期 YYYY-MM-DD（含）。
        symbols: 1-50 个代码；可选；与 industry 都不给时仅支持最多 5 天的全市场面板。
        industry: fundamentals.industry 精确名称；可选；与 symbols 同时给出取交集。
        fields: prices/fundamentals 字段并集；默认 date,symbol,industry,close,adj_close,
            volume,amount,tradable,is_st,total_market_cap,pe_ttm,pb_mrq。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 300；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows/n_rows/n_rows_total/truncated/saved_to/note；
        失败返回 {"error": "可读原因"}。
    """
    try:
        s, e = _range_args(start, end, required=True)
        syms = _symbols_arg(symbols, max_n=50, required=False) if symbols is not None else None
        days = (date.fromisoformat(e) - date.fromisoformat(s)).days
        if syms is None and industry is None:
            if days > 5:
                raise ValueError(
                    "load_panel 不带 symbols/industry 的全市场面板只支持最多 5 天；"
                    "更宽区间请按行业/代码筛选，或使用 query_sql/describe_universe 聚合"
                )
        elif syms is None and industry is not None:
            if days > 62:
                raise ValueError("仅按 industry 读取面板时日期跨度不能超过 62 天，请缩小范围或按行业聚合")
        if industry is not None and (not isinstance(industry, str) or not industry.strip()):
            raise ValueError("industry 必须是非空字符串（精确匹配 fundamentals.industry）")
        allowed = sorted(set(PRICE_FIELDS + FUND_FIELDS))
        cols = _fields_arg(fields, allowed, DEFAULT_PANEL_FIELDS)
        max_rows = _max_rows_arg(max_rows, 300, maximum=2000)
        with connection_scope() as con:
            df = _load_panel_df(con, s, e, syms, industry, cols)
            params = {
                "start": s, "end": e, "symbols": syms, "industry": industry,
                "fields": cols, "max_rows": max_rows,
            }
            note = (
                "prices 左连接 fundamentals，按 (date,symbol)；行业过滤按行内 industry，"
                "不用最新行业回填历史；估值/市值缺失保留 null；不向前填充。"
            )
            if len(df) == 0:
                note = "区间/筛选内无数据（" + note + "）"
            return _pack_rows("load_panel", df, params, max_rows=max_rows, note=note)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def load_returns(symbols: list[str] | str, start: str | None = None, end: str | None = None,
                 return_type: str = "simple", max_rows: int = 300) -> str:
    """计算股票的日频收益（adj_close；停牌日收益记 0，首条观测为 null）。

    Args:
        symbols: 1-50 个代码（6 位数字 + .SH/.SZ/.BJ）。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        return_type: simple（默认）或 log；log 用 ln(adj_close/prev_adj_close)。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 300；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows（date,symbol,adj_close,prev_adj_close,ret,tradable,is_st）/
        n_rows/n_rows_total/truncated/saved_to/note；失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50)
        s_req, e_req = _range_args(start, end)
        if return_type not in ("simple", "log"):
            raise ValueError("return_type 只能是 simple 或 log")
        max_rows = _max_rows_arg(max_rows, 300, maximum=2000)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            df = _returns_df(con, syms, s, e, return_type)
            present = set(df["symbol"].unique().tolist()) if len(df) else set()
            missing = [x for x in syms if x not in present]
            params = {
                "symbols": syms, "start": s, "end": e, "return_type": return_type,
                "max_rows": max_rows,
            }
            note = (
                "收益用 adj_close；tradable=false 的交易日 ret=0；每条 symbol 的首条观测 ret=null；"
                "窗口首行的前值会在窗口外照常取；未缩尾/未删极端值。"
                "基准/市场组合另按排除停牌口径（build_benchmark）。"
            )
            return _pack_rows(
                "load_returns", df, params, max_rows=max_rows, note=note,
                extra={"missing_symbols": missing},
            )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def search_symbols(keyword: str, exchange: str | None = None, limit: int = 50) -> str:
    """按代码片段或证券简称检索股票（有 stock_names 时支持中文简称包含检索）。

    Args:
        keyword: 非空代码片段或证券简称，如 "600"、"600519"、"贵州茅台"；
            最多 50 个字符；代码与简称搜索均大小写不敏感、按子串包含匹配。
        exchange: SH / SZ / BJ（可带点）；可选。
        limit: 返回条数上限（1-200），默认 50。
    Returns:
        JSON 字符串：matches（symbol/stock_name/exchange/board/first_date/last_date/
        n_rows/is_st_ever）/n_matches/n_matches_total/truncated/note；
        旧库若无 stock_names 表则退化为仅代码检索（stock_name 为 null，note 会说明）；
        失败返回 {"error": "可读原因"}。
    """
    try:
        if not isinstance(keyword, str) or not keyword.strip():
            raise ValueError("keyword 不能为空；支持代码片段或证券简称检索")
        kw = keyword.strip()
        if len(kw) > 50:
            raise ValueError("keyword 过长（最多 50 个字符；支持代码片段或证券简称）")
        ex = _exchange_arg(exchange)
        lim = _int_arg(limit, "limit", minimum=1, maximum=200)
        with connection_scope() as con:
            tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
            has_stock_names = "stock_names" in tables
            if has_stock_names:
                sql = (
                    "SELECT p.symbol, n.stock_name, MIN(p.date) AS first_date, MAX(p.date) AS last_date, "
                    "COUNT(*) AS n_rows, MAX(CASE WHEN p.is_st THEN 1 ELSE 0 END) AS is_st_ever "
                    "FROM prices p LEFT JOIN stock_names n ON n.symbol = p.symbol "
                    "WHERE (contains(lower(p.symbol), lower(?)) "
                    "OR contains(lower(coalesce(n.stock_name, '')), lower(?)))"
                )
                params: list[Any] = [kw, kw]
                if ex is not None:
                    sql += " AND p.symbol LIKE ?"
                    params.append(f"%.{ex}")
                sql += " GROUP BY p.symbol, n.stock_name ORDER BY p.symbol"
            else:
                sql = (
                    "SELECT p.symbol, NULL AS stock_name, MIN(p.date) AS first_date, "
                    "MAX(p.date) AS last_date, COUNT(*) AS n_rows, "
                    "MAX(CASE WHEN p.is_st THEN 1 ELSE 0 END) AS is_st_ever "
                    "FROM prices p WHERE contains(lower(p.symbol), lower(?))"
                )
                params = [kw]
                if ex is not None:
                    sql += " AND p.symbol LIKE ?"
                    params.append(f"%.{ex}")
                sql += " GROUP BY p.symbol ORDER BY p.symbol"
            all_df = con.execute(sql, params).df()
            total = int(len(all_df))
            part = all_df.head(lim).copy()
            rows = []
            for rec in part.to_dict(orient="records"):
                sym = rec["symbol"]
                rows.append(
                    {
                        "symbol": sym,
                        "stock_name": rec.get("stock_name"),
                        "exchange": sym.rsplit(".", 1)[-1],
                        "board": _board_of(sym),
                        "first_date": rec["first_date"],
                        "last_date": rec["last_date"],
                        "n_rows": int(rec["n_rows"]),
                        "is_st_ever": bool(rec["is_st_ever"]),
                    }
                )
            payload = {
                "tool": "search_symbols",
                "data_state": "真实",
                "is_simulated": False,
                "params": {"keyword": kw, "exchange": ex, "limit": lim},
                "matches": rows,
                "n_matches": len(rows),
                "n_matches_total": total,
                "truncated": bool(total > len(rows)),
                "saved_to": None,
                "note": (
                    "当前库含 stock_names 表：支持代码子串与证券简称中文包含检索（大小写不敏感）；"
                    "按代码升序截断。"
                    if has_stock_names
                    else "当前库无 stock_names 表，仅支持代码检索；名称/拼音搜索不可用；"
                    "搜索为代码子串匹配，按代码升序截断。"
                ),
            }
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


# ===========================================================================
# 2.3..2.5 Detection / derived / optional tools
# ===========================================================================
# ===========================================================================
# Shared limit-price SQL (price_limits and detect_events use the same rules)
# ===========================================================================
def _limit_cte(symbol_where: str, override_pct: float | None = None) -> str:
    """Return a SQL WITH ... lim3 CTE text.

    Rule: main board 10% (ST 5%); ChiNext/STAR 20% (ST also 20%);
    BSE 30%; ChiNext before 2020-08-24: 10% (ST 5%).  Previous close is
    adjusted for ex-rights/ex-dividend using adj_factor.  New-listing
    exceptions are NOT auto-detected (no listing_date in the DB).
    """
    if override_pct is None:
        pct_expr = """
            CASE
                WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('688', '689') THEN 0.20
                WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('600', '601', '603', '605')
                    THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
                WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('300', '301', '302')
                    THEN CASE WHEN date < DATE '2020-08-24'
                              THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
                              ELSE 0.20 END
                WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('000', '001', '002', '003')
                    THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
                WHEN symbol LIKE '%.BJ' THEN 0.30
                ELSE NULL
            END
        """
        rule_expr = """
            CASE
                WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('688', '689')
                    THEN CASE WHEN is_st THEN 'star_st_20pct' ELSE 'star_20pct' END
                WHEN symbol LIKE '%.SH' AND LEFT(symbol, 3) IN ('600', '601', '603', '605')
                    THEN CASE WHEN is_st THEN 'main_st_5pct' ELSE 'main_10pct' END
                WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('300', '301', '302')
                    THEN CASE WHEN date < DATE '2020-08-24'
                              THEN CASE WHEN is_st THEN 'chinext_pre_reform_st_5pct' ELSE 'chinext_pre_reform_10pct' END
                              ELSE CASE WHEN is_st THEN 'chinext_st_20pct' ELSE 'chinext_20pct' END END
                WHEN symbol LIKE '%.SZ' AND LEFT(symbol, 3) IN ('000', '001', '002', '003')
                    THEN CASE WHEN is_st THEN 'main_st_5pct' ELSE 'main_10pct' END
                WHEN symbol LIKE '%.BJ' THEN 'bse_30pct'
                ELSE 'unknown_board'
            END
        """
    else:
        pct_expr = f"{float(override_pct):.10f}"
        rule_expr = "'override_limit_pct'"
    return f"""
        WITH base AS (
            SELECT symbol, date, open, high, low, close, tradable, is_st, adj_factor,
                   LAG(close) OVER w AS prev_close,
                   LAG(adj_factor) OVER w AS prev_factor,
                   LAG(date) OVER w AS prev_date,
                   ROW_NUMBER() OVER w AS rn
            FROM prices
            {symbol_where}
            WINDOW w AS (PARTITION BY symbol ORDER BY date)
        ),
        lim AS (
            SELECT *,
                   CASE
                       WHEN symbol LIKE '%.SH' THEN
                           CASE WHEN LEFT(symbol, 3) IN ('688', '689') THEN 'star'
                                WHEN LEFT(symbol, 3) IN ('600', '601', '603', '605') THEN 'main_sh'
                                ELSE 'unknown' END
                       WHEN symbol LIKE '%.SZ' THEN
                           CASE WHEN LEFT(symbol, 3) IN ('300', '301', '302') THEN 'chinext'
                                WHEN LEFT(symbol, 3) IN ('000', '001', '002', '003') THEN 'main_sz'
                                ELSE 'unknown' END
                       WHEN symbol LIKE '%.BJ' THEN 'bse'
                       ELSE 'unknown'
                   END AS board,
                   {pct_expr} AS limit_pct,
                   {rule_expr} AS limit_rule,
                   CASE
                       WHEN prev_close IS NULL THEN NULL
                       WHEN prev_factor IS NOT NULL AND adj_factor IS NOT NULL AND adj_factor > 0
                           THEN prev_close * prev_factor / adj_factor
                       ELSE prev_close
                   END AS prev_close_adj
            FROM base
        ),
        lim2 AS (
            SELECT *,
                   CASE WHEN limit_pct IS NULL OR prev_close_adj IS NULL THEN NULL
                        ELSE ROUND(prev_close_adj * (1 + limit_pct), 2) END AS limit_up,
                   CASE WHEN limit_pct IS NULL OR prev_close_adj IS NULL THEN NULL
                        ELSE ROUND(prev_close_adj * (1 - limit_pct), 2) END AS limit_down,
                   CASE WHEN prev_close IS NULL THEN 'no_previous_close' ELSE limit_rule END AS limit_note
            FROM lim
        ),
        lim3 AS (
            SELECT *,
                   CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND close IS NOT NULL
                             AND ABS(close - limit_up) <= 0.005
                        THEN TRUE ELSE FALSE END AS at_limit_up,
                   CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND close IS NOT NULL
                             AND ABS(close - limit_down) <= 0.005
                        THEN TRUE ELSE FALSE END AS at_limit_down,
                   CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
                             AND ABS(high - low) <= 1e-6 AND ABS(high - limit_up) <= 0.005
                        THEN TRUE ELSE FALSE END AS one_price_limit_up,
                   CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
                             AND ABS(high - low) <= 1e-6 AND ABS(high - limit_down) <= 0.005
                        THEN TRUE ELSE FALSE END AS one_price_limit_down
            FROM lim2
        )
    """


@tool
def price_limits(symbols: list[str] | str, start: str | None = None, end: str | None = None,
                 limit_pct: float | None = None, max_rows: int = 300) -> str:
    """按板块/ST/日期规则推算涨跌停价，并判定触板与一字板（未复权价）。

    Args:
        symbols: 1-50 个代码（6 位数字 + .SH/.SZ/.BJ）。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        limit_pct: 可选覆盖比例（0.01-0.50）；省略时按主板 10%（ST 5%）、
            创业板/科创板 20%（ST 仍 20%）、北交所 30%、创业板 2020-08-24 前 10%（ST 5%）。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 300；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows（date,symbol,board,is_st,prev_date,prev_close,prev_factor,factor,
        prev_close_adj,limit_pct,limit_up,limit_down,open,high,low,close,tradable,
        at_limit_up,at_limit_down,one_price_limit_up,one_price_limit_down,limit_note）/
        n_rows/n_rows_total/truncated/saved_to/note；失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50)
        s_req, e_req = _range_args(start, end)
        override = None if limit_pct is None else _float_arg(limit_pct, "limit_pct", minimum=0.01, maximum=0.50)
        max_rows = _max_rows_arg(max_rows, 300, maximum=2000)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            symbol_where = f"WHERE symbol IN ({', '.join(['?'] * len(syms))})"
            sql = _limit_cte(symbol_where, override) + """
                SELECT date, symbol, board, is_st, prev_date, prev_close, prev_factor,
                       adj_factor AS factor, prev_close_adj, limit_pct, limit_rule,
                       limit_up, limit_down, open, high, low, close, tradable,
                       at_limit_up, at_limit_down, one_price_limit_up, one_price_limit_down,
                       limit_note, rn
                FROM lim3
                WHERE date >= ? AND date <= ?
                ORDER BY symbol, date
            """
            df = con.execute(
                sql, [*syms, date.fromisoformat(s), date.fromisoformat(e)]
            ).df()
            params = {"symbols": syms, "start": s, "end": e, "limit_pct": override, "max_rows": max_rows}
            note = (
                "前收盘按 adj_factor 还原除权除息影响；limit_up/down=ROUND(prev_close_adj*(1±pct),2)；"
                "触板容差 0.005；一字板要求 high=low=限价；停牌日不判定；"
                "新股首日/前 5 个交易日无涨跌幅限制等例外未自动识别（数据库无 listing_date），"
                "首个观测 limit 为空并标 no_previous_close。"
            )
            if len(df) == 0:
                note = "区间内无数据（" + note + "）"
            return _pack_rows("price_limits", df, params, max_rows=max_rows, note=note)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def asof_lookup(symbols: list[str] | str, as_of: str, fields: list[str] | None = None,
                table: str = "fundamentals", strict_before: bool = True,
                max_staleness_days: int | None = None, max_rows: int = 200) -> str:
    """按 as_of 时点逐字段取最近非空值（默认严格早于 as_of，防前视）。

    Args:
        symbols: 1-50 个代码（6 位数字 + .SH/.SZ/.BJ）。
        as_of: 时点日期 YYYY-MM-DD。
        fields: fundamentals 或 prices 的字段子集；默认 fundamentals 全部估值/市值/行业，
            prices 默认 adj_close,volume,amount,tradable,is_st。
        table: "fundamentals"（默认）或 "prices"。
        strict_before: True（默认）仅取 date < as_of；False 允许 date <= as_of。
        max_staleness_days: 可选整数；按日历日计算 as_of−source_date，超过则把该字段置 null
            并列入 stale_fields；None 表示不限。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 200。
    Returns:
        JSON 字符串：rows（symbol,as_of,table,values,source_dates,age_days,stale_fields）/
        n_rows/truncated/saved_to/note；失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50)
        as_of_s = _date_arg(as_of, "as_of")
        if as_of_s is None:
            raise ValueError("as_of 必须提供 YYYY-MM-DD")
        if table not in ("fundamentals", "prices"):
            raise ValueError("table 只能是 fundamentals 或 prices")
        if not isinstance(strict_before, bool):
            raise ValueError("strict_before 必须是 bool")
        if max_staleness_days is not None:
            max_staleness_days = _int_arg(max_staleness_days, "max_staleness_days", minimum=0, maximum=36500)
        max_rows = _max_rows_arg(max_rows, 200, maximum=2000)
        allowed = ASOF_FUND_FIELDS if table == "fundamentals" else ASOF_PRICE_FIELDS
        default = list(ASOF_FUND_FIELDS) if table == "fundamentals" else ["adj_close", "volume", "amount", "tradable", "is_st"]
        if isinstance(fields, str):
            flds = [x.strip() for x in fields.split(",") if x.strip()]
        elif isinstance(fields, (list, tuple)):
            flds = list(fields)
        elif fields is None:
            flds = default
        else:
            raise ValueError("fields 需要字段名列表或逗号分隔字符串")
        if not flds:
            raise ValueError("fields 不能为空")
        for f in flds:
            if not isinstance(f, str) or f not in allowed:
                raise ValueError(f"未知字段：{f!r}；{table} 可用字段：{allowed}")
        flds = list(dict.fromkeys(flds))
        as_of_date = date.fromisoformat(as_of_s)
        ph = ", ".join(["?"] * len(syms))
        date_op = "<" if strict_before else "<="
        select_parts = ["symbol"]
        for f in flds:
            select_parts.append(f'ARG_MAX("{f}", date) FILTER (WHERE "{f}" IS NOT NULL) AS "{f}"')
            select_parts.append(f'MAX(date) FILTER (WHERE "{f}" IS NOT NULL) AS "{f}__date"')
        sql = (
            f"SELECT {', '.join(select_parts)} FROM {table} "
            f"WHERE symbol IN ({ph}) AND date {date_op} ? GROUP BY symbol"
        )
        with connection_scope() as con:
            df = con.execute(sql, [*syms, as_of_date]).df()
            by_symbol = {row["symbol"]: row for row in df.to_dict(orient="records")}
            rows = []
            for sym in syms:
                rec = by_symbol.get(sym)
                values: dict[str, Any] = {}
                source_dates: dict[str, Any] = {}
                age_days: dict[str, Any] = {}
                stale_fields: list[str] = []
                for f in flds:
                    val = rec.get(f) if rec is not None else None
                    src = rec.get(f + "__date") if rec is not None else None
                    if val is None or (isinstance(val, float) and not math.isfinite(val)):
                        values[f] = None
                        source_dates[f] = None
                        age_days[f] = None
                        continue
                    src_date = pd.Timestamp(src).date() if src is not None and not pd.isna(src) else None
                    age = (as_of_date - src_date).days if src_date is not None else None
                    if max_staleness_days is not None and age is not None and age > max_staleness_days:
                        stale_fields.append(f)
                        values[f] = None
                    else:
                        values[f] = val
                    source_dates[f] = src_date.isoformat() if src_date is not None else None
                    age_days[f] = age
                rows.append(
                    {
                        "symbol": sym,
                        "as_of": as_of_s,
                        "table": table,
                        "values": values,
                        "source_dates": source_dates,
                        "age_days": age_days,
                        "stale_fields": stale_fields,
                    }
                )
            total = len(rows)
            truncated = total > max_rows
            saved_to = None
            out_rows = rows
            if truncated:
                saved_to = save_cache(
                    pd.DataFrame(rows), "asof_lookup",
                    {"symbols": syms, "as_of": as_of_s, "fields": flds, "table": table,
                     "strict_before": strict_before, "max_staleness_days": max_staleness_days},
                )
                out_rows = rows[:max_rows]
            payload = {
                "tool": "asof_lookup",
                "data_state": "真实",
                "is_simulated": False,
                "params": {
                    "symbols": syms, "as_of": as_of_s, "fields": flds, "table": table,
                    "strict_before": strict_before, "max_staleness_days": max_staleness_days,
                    "max_rows": max_rows,
                },
                "rows": json_safe(out_rows),
                "n_rows": len(out_rows),
                "n_rows_total": total,
                "truncated": truncated,
                "saved_to": saved_to,
                "note": (
                    "逐字段取最近非空；strict_before=True 默认不含 as_of 当日；"
                    "无历史的字段为 null，不插值/不回填；age_days 为日历日；"
                    "T-1 停牌时 PE/PB 会回看到最后可交易日。"
                ),
            }
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def data_quality_report(symbols: list[str] | str | None = None, start: str | None = None,
                        end: str | None = None, checks: list[str] | str | None = None,
                        extreme_return_threshold: float = 0.20, max_examples: int = 5) -> str:
    """对 prices/fundamentals 做重复、缺口、价格、停牌、复权与缺失率质量报告。

    Args:
        symbols: 1-50 个代码（可选；省略=全市场）。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        checks: 检查项列表/逗号分隔；省略=全部；可选 duplicate_keys, calendar_gaps,
            high_lt_low, nonpositive_prices, zero_volume, extreme_returns,
            suspension_runs, adj_factor_consistency, fundamental_missing。
        extreme_return_threshold: 极端收益阈值（0.01-1.0），默认 0.20。
        max_examples: 每个检查的示例条数上限（0-20），默认 5。
    Returns:
        JSON 字符串：params/scope/checks/overall_ok/warnings/note；失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50, required=False) if symbols is not None else None
        s_req, e_req = _range_args(start, end)
        if checks is None:
            check_list = list(QUALITY_CHECKS)
        elif isinstance(checks, str):
            check_list = [x.strip() for x in checks.split(",") if x.strip()]
        elif isinstance(checks, (list, tuple)):
            check_list = list(checks)
        else:
            raise ValueError("checks 需要检查项列表或逗号分隔字符串")
        if not check_list:
            raise ValueError("checks 不能为空")
        for c in check_list:
            if not isinstance(c, str) or c not in QUALITY_CHECKS:
                raise ValueError(f"未知检查项：{c!r}；可用：{QUALITY_CHECKS}")
        check_list = list(dict.fromkeys(check_list))
        threshold = _float_arg(extreme_return_threshold, "extreme_return_threshold", minimum=0.01, maximum=1.0)
        max_examples = _int_arg(max_examples, "max_examples", minimum=0, maximum=20)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            sd, ed = date.fromisoformat(s), date.fromisoformat(e)
            sym_sql, sym_params = _sql_in_clause(syms, "symbol")
            out: dict[str, Any] = {}
            warnings_out: list[str] = []
            scope_row = con.execute(
                "SELECT COUNT(*) AS n_price_rows, COUNT(DISTINCT symbol) AS n_symbols "
                f"FROM prices WHERE date >= ? AND date <= ?{sym_sql}",
                [sd, ed, *sym_params],
            ).fetchone()
            n_fund_rows = con.execute(
                f"SELECT COUNT(*) FROM fundamentals WHERE date >= ? AND date <= ?{sym_sql}",
                [sd, ed, *sym_params],
            ).fetchone()[0]
            n_symbols_scope = int(scope_row[1] or 0)

            def scope_sql(unqualified: bool = True) -> str:
                return f"date >= ? AND date <= ?{sym_sql}"

            # duplicate keys
            if "duplicate_keys" in check_list:
                dup_counts = {}
                for table in ("prices", "fundamentals"):
                    q = (
                        f"SELECT COUNT(*) FROM (SELECT date, symbol FROM {table} "
                        f"WHERE date >= ? AND date <= ?{sym_sql} "
                        "GROUP BY date, symbol HAVING COUNT(*) > 1)"
                    )
                    dup_counts[table] = int(con.execute(q, [sd, ed, *sym_params]).fetchone()[0])
                out["duplicate_keys"] = {
                    "prices": dup_counts["prices"], "fundamentals": dup_counts["fundamentals"],
                    "ok": dup_counts["prices"] == 0 and dup_counts["fundamentals"] == 0,
                }

            # calendar gaps
            if "calendar_gaps" in check_list:
                q = f"""
                    WITH d AS (SELECT DISTINCT date FROM prices WHERE date >= ? AND date <= ?),
                    f AS (SELECT symbol, MIN(date) AS mn, MAX(date) AS mx, COUNT(*) AS n
                          FROM prices WHERE date >= ? AND date <= ?{sym_sql} GROUP BY symbol),
                    c AS (SELECT f.symbol,
                                 (SELECT COUNT(*) FROM d WHERE d.date BETWEEN f.mn AND f.mx) AS expected,
                                 f.n
                          FROM f)
                    SELECT COALESCE(SUM(expected - n), 0) AS missing,
                           COUNT(*) FILTER (WHERE expected <> n) AS affected
                    FROM c
                """
                miss, affected = con.execute(q, [sd, ed, sd, ed, *sym_params]).fetchone()
                gaps = {"n_missing_symbol_dates": int(miss), "n_symbols_affected": int(affected), "examples": [], "ok": int(miss) == 0}
                if int(miss) > 0 and max_examples > 0:
                    q2 = f"""
                        WITH d AS (SELECT DISTINCT date FROM prices WHERE date >= ? AND date <= ?),
                        f AS (SELECT symbol, MIN(date) AS mn, MAX(date) AS mx, COUNT(*) AS n
                              FROM prices WHERE date >= ? AND date <= ?{sym_sql} GROUP BY symbol),
                        c AS (SELECT f.symbol,
                                     (SELECT COUNT(*) FROM d WHERE d.date BETWEEN f.mn AND f.mx) AS expected,
                                     f.n
                              FROM f)
                        SELECT symbol, ROUND(expected - n) AS missing FROM c
                        WHERE expected <> n ORDER BY expected - n DESC, symbol LIMIT ?
                    """
                    gaps["examples"] = [
                        {"symbol": r[0], "missing_dates": int(r[1])}
                        for r in con.execute(q2, [sd, ed, sd, ed, *sym_params, max_examples]).fetchall()
                    ]
                out["calendar_gaps"] = gaps

            # high < low
            if "high_lt_low" in check_list:
                n = int(con.execute(
                    f"SELECT COUNT(*) FROM prices WHERE date >= ? AND date <= ?{sym_sql} AND high < low",
                    [sd, ed, *sym_params],
                ).fetchone()[0])
                ex = []
                if n > 0 and max_examples > 0:
                    ex = [
                        {"date": r[0], "symbol": r[1], "high": r[2], "low": r[3]}
                        for r in con.execute(
                            f"SELECT date, symbol, high, low FROM prices WHERE date >= ? AND date <= ?{sym_sql} "
                            "AND high < low ORDER BY date, symbol LIMIT ?",
                            [sd, ed, *sym_params, max_examples],
                        ).fetchall()
                    ]
                out["high_lt_low"] = {"n": n, "examples": json_safe(ex), "ok": n == 0}

            # non-positive prices
            if "nonpositive_prices" in check_list:
                n = int(con.execute(
                    f"SELECT COUNT(*) FROM prices WHERE date >= ? AND date <= ?{sym_sql} "
                    "AND LEAST(open, high, low, close, adj_open, adj_high, adj_low, adj_close) <= 0",
                    [sd, ed, *sym_params],
                ).fetchone()[0])
                ex = []
                if n > 0 and max_examples > 0:
                    ex = [
                        {"date": r[0], "symbol": r[1]}
                        for r in con.execute(
                            f"SELECT date, symbol FROM prices WHERE date >= ? AND date <= ?{sym_sql} "
                            "AND LEAST(open, high, low, close, adj_open, adj_high, adj_low, adj_close) <= 0 "
                            "ORDER BY date, symbol LIMIT ?",
                            [sd, ed, *sym_params, max_examples],
                        ).fetchall()
                    ]
                out["nonpositive_prices"] = {"n": n, "examples": json_safe(ex), "ok": n == 0}

            # zero volume
            if "zero_volume" in check_list:
                zrow = con.execute(
                    f"SELECT COUNT(*) FILTER (WHERE volume = 0), "
                    f"COUNT(*) FILTER (WHERE volume = 0 AND tradable IS FALSE), COUNT(*) "
                    f"FROM prices WHERE date >= ? AND date <= ?{sym_sql}",
                    [sd, ed, *sym_params],
                ).fetchone()
                nz, nuntr, ntot = int(zrow[0]), int(zrow[1]), int(zrow[2])
                ex = []
                if nz > 0 and max_examples > 0:
                    ex = [
                        {"date": r[0], "symbol": r[1], "volume": int(r[2]), "tradable": bool(r[3])}
                        for r in con.execute(
                            f"SELECT date, symbol, volume, tradable FROM prices "
                            f"WHERE date >= ? AND date <= ?{sym_sql} AND volume = 0 "
                            "ORDER BY date, symbol LIMIT ?",
                            [sd, ed, *sym_params, max_examples],
                        ).fetchall()
                    ]
                out["zero_volume"] = {"n": nz, "n_untradable": nuntr,
                                      "share": (nz / ntot) if ntot else None,
                                      "examples": json_safe(ex)}
                if nz > nuntr:
                    warnings_out.append("存在 tradable=true 但 volume=0 的行，需排查数据/流动性问题")

            # extreme returns
            if "extreme_returns" in check_list:
                q = f"""
                    WITH x AS (
                        SELECT symbol, date, adj_close, tradable,
                               LAG(adj_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_adj
                        FROM prices WHERE 1 = 1{sym_sql}
                    ), y AS (
                        SELECT symbol, date, adj_close / prev_adj - 1 AS ret
                        FROM x
                        WHERE date >= ? AND date <= ? AND tradable IS TRUE
                          AND prev_adj IS NOT NULL AND prev_adj > 0
                          AND adj_close IS NOT NULL AND adj_close > 0
                          AND ABS(adj_close / prev_adj - 1) >= ?
                    )
                    SELECT COUNT(*) FROM y
                """
                n = int(con.execute(q, [*sym_params, sd, ed, threshold]).fetchone()[0])
                ex = []
                if n > 0 and max_examples > 0:
                    ex = [
                        {"date": r[0], "symbol": r[1], "ret": float(r[2])}
                        for r in con.execute(
                            q.replace("SELECT COUNT(*) FROM y",
                                      "SELECT date, symbol, ret FROM y ORDER BY date, symbol LIMIT ?"),
                            [*sym_params, sd, ed, threshold, max_examples],
                        ).fetchall()
                    ]
                out["extreme_returns"] = {"threshold": threshold, "n": n,
                                          "share": (n / (scope_row[0] or 1)) if scope_row[0] else None,
                                          "examples": json_safe(ex)}
                if n > 0:
                    warnings_out.append(
                        "extreme_returns 命中真实涨跌停/复牌/新股等也可能是正常现象，需结合 detect_events 解读"
                    )

            # suspension runs (full run history; select runs intersecting scope)
            if "suspension_runs" in check_list:
                q = f"""
                    WITH x AS (
                        SELECT symbol, date, tradable,
                               LAG(tradable) OVER (PARTITION BY symbol ORDER BY date) AS p
                        FROM prices WHERE 1 = 1{sym_sql}
                    ), y AS (
                        SELECT *, CASE WHEN NOT tradable AND (p IS NULL OR p IS TRUE) THEN 1 ELSE 0 END AS start
                        FROM x
                    ), z AS (
                        SELECT symbol, date, tradable, start,
                               SUM(start) OVER (PARTITION BY symbol ORDER BY date
                                                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS grp
                        FROM y
                    ), r AS (
                        SELECT symbol, grp, MIN(date) AS d0, MAX(date) AS d1, COUNT(*) AS len
                        FROM z WHERE NOT tradable AND grp > 0 GROUP BY symbol, grp
                    )
                    SELECT symbol, d0, d1, len FROM r
                    WHERE d1 >= ? AND d0 <= ?
                    ORDER BY len DESC, symbol
                """
                run_rows = con.execute(q, [*sym_params, sd, ed]).fetchall()
                n_runs = len(run_rows)
                max_len = int(max((r[3] for r in run_rows), default=0))
                ex = [
                    {"symbol": r[0], "start": r[1], "end": r[2], "length": int(r[3])}
                    for r in run_rows[:max_examples]
                ] if max_examples > 0 else []
                out["suspension_runs"] = {"n_runs": n_runs, "max_length": max_len,
                                          "examples": json_safe(ex)}

            # adj factor consistency
            if "adj_factor_consistency" in check_list:
                q = f"""
                    SELECT COUNT(*) FILTER (WHERE
                               ABS(adj_close - close * adj_factor) > 1e-6
                               OR ABS(adj_open - open * adj_factor) > 1e-6
                               OR ABS(adj_high - high * adj_factor) > 1e-6
                               OR ABS(adj_low - low * adj_factor) > 1e-6) AS n_mismatch,
                           COALESCE(MAX(ABS(adj_close - close * adj_factor)), 0) AS max_diff
                    FROM prices WHERE date >= ? AND date <= ?{sym_sql}
                """
                n_bad, max_diff = con.execute(q, [sd, ed, *sym_params]).fetchone()
                ex = []
                if int(n_bad) > 0 and max_examples > 0:
                    ex = [
                        {"date": r[0], "symbol": r[1], "abs_diff": float(r[2])}
                        for r in con.execute(
                            f"SELECT date, symbol, ABS(adj_close - close * adj_factor) AS d FROM prices "
                            f"WHERE date >= ? AND date <= ?{sym_sql} AND ABS(adj_close - close * adj_factor) > 1e-6 "
                            "ORDER BY date, symbol LIMIT ?",
                            [sd, ed, *sym_params, max_examples],
                        ).fetchall()
                    ]
                out["adj_factor_consistency"] = {
                    "n_mismatch": int(n_bad), "max_abs_diff": float(max_diff),
                    "ok": int(n_bad) == 0, "examples": json_safe(ex),
                }

            # fundamental missing rates
            if "fundamental_missing" in check_list:
                fields = ["pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm",
                          "total_market_cap", "circulating_a_market_cap", "industry"]
                exprs = ", ".join(
                    f'COUNT(*) FILTER (WHERE "{f}" IS NULL) AS "{f}"' for f in fields
                )
                row = con.execute(
                    f"SELECT COUNT(*) AS n, {exprs} FROM fundamentals "
                    f"WHERE date >= ? AND date <= ?{sym_sql}",
                    [sd, ed, *sym_params],
                ).fetchdf().iloc[0]
                n_total = int(row["n"])
                fm = {}
                for f in fields:
                    n_null = int(row[f])
                    fm[f] = {"n_null": n_null, "share": (n_null / n_total) if n_total else None}
                out["fundamental_missing"] = fm
                if n_total and fm["industry"]["n_null"]:
                    warnings_out.append("fundamentals.industry 有缺失；行业分布/同行业匹配需单列未分类")

            hard_keys = ["duplicate_keys", "calendar_gaps", "high_lt_low", "nonpositive_prices", "adj_factor_consistency"]
            overall_ok = True
            for k in hard_keys:
                if k in out:
                    v = out[k]
                    if k in ("duplicate_keys",):
                        overall_ok = overall_ok and bool(v["ok"])
                    else:
                        overall_ok = overall_ok and bool(v.get("ok", True))
            payload = {
                "tool": "data_quality_report",
                "data_state": "真实",
                "is_simulated": False,
                "params": {
                    "symbols": syms, "start": s, "end": e, "checks": check_list,
                    "extreme_return_threshold": threshold, "max_examples": max_examples,
                },
                "scope": {
                    "n_symbols": n_symbols_scope, "n_price_rows": int(scope_row[0] or 0),
                    "n_fundamental_rows": int(n_fund_rows),
                },
                "checks": out,
                "overall_ok": bool(overall_ok),
                "warnings": warnings_out,
                "note": (
                    "overall_ok 只对硬错误（重复键、日历缺口、high<low、非正价、复权不一致）判 false；"
                    "零量/极端收益/停牌/财务缺失是需要解释的现象，以 warnings 提示；"
                    "extreme_returns 用可交易日 adj_close 收益（阈值可取绝对收益）；"
                    "停牌段在区间边界可能被截断；统计口径见 TOOLS.md §6。"
                ),
            }
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def detect_events(types: list[str] | str | None = None, symbols: list[str] | str | None = None,
                  start: str | None = None, end: str | None = None,
                  return_threshold: float = 0.15, volume_window: int = 20,
                  volume_multiplier: float = 3.0, volume_field: str = "volume",
                  max_rows: int = 200) -> str:
    """检测 ST 戴帽/摘帽、停牌、涨跌停、一字板、极端收益与放量事件。

    Args:
        types: 事件类型列表或逗号分隔字符串；省略=全部。可选 st_enter, st_exit,
            suspend_start, suspend_resume, limit_up, limit_down, one_price_limit,
            extreme_move, volume_spike。
        symbols: 1-50 个代码；省略=全市场。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        return_threshold: extreme_move 的 |收益| 阈值（0.01-1.0），默认 0.15。
        volume_window: 放量基准的先前可交易日数（5-120），默认 20。
        volume_multiplier: 放量倍数阈值（1-20），默认 3.0。
        volume_field: volume 或 amount，默认 volume。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 200；超出则截断并落 CSV。
    Returns:
        JSON 字符串：counts_by_type/rows（date,symbol,type,direction,details）/
        n_rows/n_rows_total/truncated/saved_to/note；失败返回 {"error": "可读原因"}。
    """
    try:
        if types is None:
            req_types = list(EVENT_TYPES)
        elif isinstance(types, str):
            req_types = [x.strip() for x in types.split(",") if x.strip()]
        elif isinstance(types, (list, tuple)):
            req_types = list(types)
        else:
            raise ValueError("types 需要事件类型列表或逗号分隔字符串")
        if not req_types:
            raise ValueError("types 不能为空")
        for t in req_types:
            if not isinstance(t, str) or t not in EVENT_TYPES:
                raise ValueError(f"未知事件类型：{t!r}；可用：{EVENT_TYPES}")
        req_types = list(dict.fromkeys(req_types))
        syms = _symbols_arg(symbols, max_n=50, required=False) if symbols is not None else None
        s_req, e_req = _range_args(start, end)
        th = _float_arg(return_threshold, "return_threshold", minimum=0.01, maximum=1.0)
        vwin = _int_arg(volume_window, "volume_window", minimum=5, maximum=120)
        vmult = _float_arg(volume_multiplier, "volume_multiplier", minimum=1.0, maximum=20.0)
        if volume_field not in ("volume", "amount"):
            raise ValueError("volume_field 只能是 volume 或 amount")
        max_rows = _max_rows_arg(max_rows, 200, maximum=2000)
        events: list[dict] = []
        counts: dict[str, int] = {t: 0 for t in req_types}

        def add_event(day, sym, tp, direction, details):
            events.append(
                {"date": day, "symbol": sym, "type": tp, "direction": direction, "details": details}
            )
            counts[tp] = counts.get(tp, 0) + 1

        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            sd, ed = date.fromisoformat(s), date.fromisoformat(e)
            symbol_where, sym_params = _sql_in_clause(syms, "symbol")

            # ST / suspension transition events
            trans_types = [t for t in req_types if t in ("st_enter", "st_exit", "suspend_start", "suspend_resume")]
            if trans_types:
                q = f"""
                    WITH x AS (
                        SELECT symbol, date, is_st, tradable,
                               LAG(is_st) OVER (PARTITION BY symbol ORDER BY date) AS prev_st,
                               LAG(tradable) OVER (PARTITION BY symbol ORDER BY date) AS prev_tr
                        FROM prices WHERE 1 = 1{symbol_where}
                    )
                    SELECT symbol, date, is_st, tradable, prev_st, prev_tr
                    FROM x
                    WHERE date >= ? AND date <= ?
                      AND ((is_st IS TRUE AND prev_st IS FALSE)
                           OR (is_st IS FALSE AND prev_st IS TRUE)
                           OR (tradable IS TRUE AND prev_tr IS FALSE)
                           OR (tradable IS FALSE AND prev_tr IS TRUE))
                    ORDER BY date, symbol
                """
                for r in con.execute(q, [*sym_params, sd, ed]).fetchall():
                    sym, day, is_st, tradable, prev_st, prev_tr = r
                    for tp in req_types:
                        if tp == "st_enter" and is_st is True and prev_st is False:
                            add_event(day, sym, tp, None, {"prev_is_st": False, "is_st": True})
                        elif tp == "st_exit" and is_st is False and prev_st is True:
                            add_event(day, sym, tp, None, {"prev_is_st": True, "is_st": False})
                        elif tp == "suspend_start" and tradable is False and prev_tr is True:
                            add_event(day, sym, tp, None, {"prev_tradable": True, "tradable": False})
                        elif tp == "suspend_resume" and tradable is True and prev_tr is False:
                            add_event(day, sym, tp, None, {"prev_tradable": False, "tradable": True})

            # limit / one-price board
            limit_types = [t for t in req_types if t in ("limit_up", "limit_down", "one_price_limit")]
            if limit_types:
                cte = _limit_cte(f"WHERE 1 = 1{symbol_where}")
                q = cte + """
                    SELECT date, symbol, board, is_st, limit_pct, limit_up, limit_down,
                           close, high, low, prev_close_adj, prev_date,
                           at_limit_up, at_limit_down, one_price_limit_up, one_price_limit_down,
                           limit_note
                    FROM lim3
                    WHERE date >= ? AND date <= ?
                      AND (at_limit_up OR at_limit_down OR one_price_limit_up OR one_price_limit_down)
                    ORDER BY date, symbol
                """
                for r in con.execute(q, [*sym_params, sd, ed]).fetchall():
                    (day, sym, board, is_st, limit_pct, limit_up, limit_down, close, high, low,
                     prev_close_adj, prev_date, a_up, a_dn, one_up, one_dn, limit_note) = r
                    base_details = {
                        "board": board, "is_st": bool(is_st) if is_st is not None else None,
                        "limit_pct": float(limit_pct) if limit_pct is not None else None,
                        "limit_up": float(limit_up) if limit_up is not None else None,
                        "limit_down": float(limit_down) if limit_down is not None else None,
                        "prev_close_adj": float(prev_close_adj) if prev_close_adj is not None else None,
                        "close": float(close) if close is not None else None,
                        "high": float(high) if high is not None else None,
                        "low": float(low) if low is not None else None,
                        "prev_date": prev_date, "limit_note": limit_note,
                    }
                    if "limit_up" in req_types and a_up is True:
                        add_event(day, sym, "limit_up", "up",
                                  {**base_details, "limit_price": base_details["limit_up"]})
                    if "limit_down" in req_types and a_dn is True:
                        add_event(day, sym, "limit_down", "down",
                                  {**base_details, "limit_price": base_details["limit_down"]})
                    if "one_price_limit" in req_types:
                        if one_up is True:
                            add_event(day, sym, "one_price_limit", "up",
                                      {**base_details, "limit_price": base_details["limit_up"]})
                        if one_dn is True:
                            add_event(day, sym, "one_price_limit", "down",
                                      {**base_details, "limit_price": base_details["limit_down"]})

            # extreme move
            if "extreme_move" in req_types:
                q = f"""
                    WITH x AS (
                        SELECT symbol, date, adj_close, tradable,
                               LAG(adj_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_adj
                        FROM prices WHERE 1 = 1{symbol_where}
                    ), y AS (
                        SELECT symbol, date, adj_close / prev_adj - 1 AS ret
                        FROM x
                        WHERE date >= ? AND date <= ? AND tradable IS TRUE
                          AND prev_adj IS NOT NULL AND prev_adj > 0
                          AND adj_close IS NOT NULL AND adj_close > 0
                          AND ABS(adj_close / prev_adj - 1) >= ?
                    )
                    SELECT symbol, date, ret FROM y ORDER BY date, symbol
                """
                for sym, day, ret in con.execute(q, [*sym_params, sd, ed, th]).fetchall():
                    add_event(day, sym, "extreme_move", "up" if ret > 0 else "down",
                              {"ret": float(ret), "threshold": th})

            # volume spike
            if "volume_spike" in req_types:
                min_valid = max(5, int(math.ceil(vwin / 2)))
                q = f"""
                    WITH base AS (
                        SELECT symbol, date, {volume_field} AS value,
                               AVG({volume_field}) OVER (PARTITION BY symbol ORDER BY date
                                   ROWS BETWEEN {vwin} PRECEDING AND 1 PRECEDING) AS baseline,
                               COUNT({volume_field}) OVER (PARTITION BY symbol ORDER BY date
                                   ROWS BETWEEN {vwin} PRECEDING AND 1 PRECEDING) AS n_valid
                        FROM prices WHERE tradable IS TRUE{symbol_where}
                    )
                    SELECT symbol, date, value, baseline, n_valid
                    FROM base
                    WHERE date >= ? AND date <= ? AND n_valid >= ?
                      AND baseline IS NOT NULL AND baseline > 0
                      AND value > baseline * ?
                    ORDER BY date, symbol
                """
                for sym, day, value, baseline, n_valid in con.execute(
                    q, [*sym_params, sd, ed, min_valid, vmult]
                ).fetchall():
                    add_event(day, sym, "volume_spike", None,
                              {"field": volume_field, "value": float(value),
                               "baseline": float(baseline),
                               "ratio": float(value) / float(baseline),
                               "window": vwin, "multiplier": vmult,
                               "n_valid_prior": int(n_valid)})

            if events:
                df = pd.DataFrame(events)
                df = df.sort_values(["date", "symbol", "type"], kind="mergesort").reset_index(drop=True)
            else:
                df = pd.DataFrame(columns=["date", "symbol", "type", "direction", "details"])
            total = int(len(df))
            truncated = total > max_rows
            saved_to = None
            out_df = df
            params = {
                "types": req_types, "symbols": syms, "start": s, "end": e,
                "return_threshold": th, "volume_window": vwin,
                "volume_multiplier": vmult, "volume_field": volume_field,
                "max_rows": max_rows,
            }
            if truncated:
                saved_to = save_cache(df, "detect_events", params)
                out_df = df.head(max_rows)
            payload = {
                "tool": "detect_events",
                "data_state": "真实",
                "is_simulated": False,
                "params": params,
                "counts_by_type": counts,
                "rows": df_records(out_df),
                "n_rows": int(len(out_df)),
                "n_rows_total": total,
                "truncated": bool(truncated),
                "saved_to": saved_to,
                "note": (
                    "事件按 symbol 的相邻观测判定；首条观测不产生转换事件。st_enter 无 t1 筛选时为 643 个"
                    "原始转换（用 build_st_events 得 511）。limit_up/down 用未复权价、按板块+ST+日期规则"
                    "及 adj_factor 还原前收盘；新股例外未自动识别。one_price_limit 要求 high=low=限价。"
                    "extreme_move 用可交易日 adj_close 收益；volume_spike 用前 volume_window 个可交易日均值。"
                ),
            }
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def build_benchmark(start: str, end: str, method: str = "equal",
                    universe: list[str] | None = None, industry: str | None = None,
                    max_rows: int = 500) -> str:
    """构建等权或市值加权的日频股票基准（排除停牌股；adj_close 收益）。

    Args:
        start: 起始日期 YYYY-MM-DD（含）。
        end: 结束日期 YYYY-MM-DD（含）。
        method: equal（等权，默认）或 mcap（t-1 总市值加权）。
        universe: 可选代码列表（≤500）；省略=全市场。
        industry: 可选行业名称（fundamentals.industry，按当日行业）；与 universe 取交集。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 500；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows（date,ret,n_constituents,index_level）/summary（cum_return,
        ann_vol,max_drawdown,n_days）/n_rows/truncated/saved_to/note；
        失败返回 {"error": "可读原因"}。
    """
    try:
        s_req, e_req = _range_args(start, end, required=True)
        if method not in ("equal", "mcap"):
            raise ValueError("method 只能是 equal 或 mcap")
        uni = _symbols_arg(universe, max_n=500, required=False) if universe is not None else None
        if industry is not None:
            if not isinstance(industry, str) or not industry.strip():
                raise ValueError("industry 必须是非空字符串（fundamentals.industry）")
            industry = industry.strip()
        max_rows = _max_rows_arg(max_rows, 500, maximum=2000)
        with connection_scope() as con:
            s, e = _effective_range(con, s_req, e_req)
            sd, ed = date.fromisoformat(s), date.fromisoformat(e)
            sym_clause, sym_params = _sql_in_clause(uni, "p.symbol")
            ind_clause = " AND industry = ?" if industry is not None else ""
            params: list[Any] = [*sym_params, sd, ed]
            if industry is not None:
                params.append(industry)
            params.extend([sd, ed])
            q = f"""
                WITH base AS (
                    SELECT p.symbol, p.date, p.adj_close, p.tradable, f.industry,
                           f.total_market_cap,
                           LAG(p.adj_close) OVER (PARTITION BY p.symbol ORDER BY p.date) AS prev_adj,
                           LAG(f.total_market_cap) OVER (PARTITION BY p.symbol ORDER BY p.date) AS prev_mcap
                    FROM prices p
                    JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
                    WHERE 1 = 1{sym_clause}
                ),
                rets AS (
                    SELECT date, symbol, adj_close / prev_adj - 1 AS ret,
                           CASE WHEN '{method}' = 'equal' THEN 1.0 ELSE prev_mcap END AS w
                    FROM base
                    WHERE date >= ? AND date <= ? AND tradable IS TRUE
                      AND prev_adj IS NOT NULL AND prev_adj > 0
                      AND adj_close IS NOT NULL AND adj_close > 0
                      AND ('{method}' <> 'mcap' OR (prev_mcap IS NOT NULL AND prev_mcap > 0))
                      {ind_clause}
                ),
                daily AS (
                    SELECT date, SUM(w * ret) / NULLIF(SUM(w), 0) AS ret,
                           COUNT(*) AS n_constituents
                    FROM rets GROUP BY date
                ),
                dates AS (
                    SELECT DISTINCT date FROM prices WHERE date >= ? AND date <= ?
                )
                SELECT d.date, daily.ret, COALESCE(daily.n_constituents, 0) AS n_constituents
                FROM dates d LEFT JOIN daily ON daily.date = d.date
                ORDER BY d.date
            """
            daily = con.execute(q, params).df()
            if len(daily) > 0:
                ret = pd.to_numeric(daily["ret"], errors="coerce")
                idx = (1.0 + ret.fillna(0.0)).cumprod()
                daily["index_level"] = idx
                valid = ret.dropna()
                summary = {
                    "cum_return": float(idx.iloc[-1] - 1.0),
                    "ann_vol": float(valid.std(ddof=1) * math.sqrt(252)) if len(valid) >= 2 else None,
                    "max_drawdown": float((idx / idx.cummax() - 1.0).min()),
                    "n_days": int(len(daily)),
                }
            else:
                daily["index_level"] = pd.Series(dtype=float)
                summary = {"cum_return": None, "ann_vol": None, "max_drawdown": None, "n_days": 0}
            daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
            daily["n_constituents"] = daily["n_constituents"].astype(int)
            daily = daily[["date", "ret", "n_constituents", "index_level"]]
            params_out = {
                "start": s, "end": e, "method": method, "universe": uni,
                "industry": industry, "max_rows": max_rows,
            }
            note = (
                "基准/市场组合口径：排除 tradable=false 的股票（与 data_center 的停牌不计收益一致）；"
                "收益 adj_close；equal=当日有效成分等权；mcap=前一交易日 total_market_cap 加权"
                "（前值缺失则该股当日不进入市值加权）；每日再平衡；index_level 从 1.0 起、"
                "含区间首日收益；不剔除 ST/未来 ST/退市前股票；不是官方指数。"
            )
            if len(daily) == 0 or daily["n_constituents"].sum() == 0:
                note = "区间内没有有效成分/收益（" + note + "）"
            return _pack_rows(
                "build_benchmark", daily, params_out, max_rows=max_rows, note=note,
                extra={"summary": summary},
            )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def describe_universe(as_of: str, symbols: list[str] | None = None, industry: str | None = None,
                      max_rows: int = 100) -> str:
    """描述给定交易日的股票池截面与行业/板块分布。

    Args:
        as_of: 交易日 YYYY-MM-DD。
        symbols: 可选代码列表（≤500）。
        industry: 可选行业精确名称；与 symbols 取交集。
        max_rows: 行业分布返回行数上限（1-500），默认 100。
    Returns:
        JSON 字符串：n_symbols/n_tradable/n_suspended/n_st/st_share/board_distribution/
        industry_distribution/missing_industry/n_rows/truncated/note；失败返回 {"error": "可读原因"}。
    """
    try:
        as_of_s = _date_arg(as_of, "as_of")
        if as_of_s is None:
            raise ValueError("as_of 必须提供 YYYY-MM-DD")
        syms = _symbols_arg(symbols, max_n=500, required=False) if symbols is not None else None
        if industry is not None:
            if not isinstance(industry, str) or not industry.strip():
                raise ValueError("industry 必须是非空字符串（fundamentals.industry）")
            industry = industry.strip()
        max_rows = _max_rows_arg(max_rows, 100, maximum=500)
        with connection_scope() as con:
            q = (
                "SELECT p.symbol, p.tradable, p.is_st, f.industry, f.total_market_cap "
                "FROM prices p LEFT JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date "
                "WHERE p.date = ?"
            )
            params: list[Any] = [date.fromisoformat(as_of_s)]
            clause, sp = _sql_in_clause(syms, "p.symbol")
            q += clause
            params += sp
            if industry is not None:
                q += " AND f.industry = ?"
                params.append(industry)
            df = con.execute(q, params).df()
            n = int(len(df))
            payload: dict[str, Any] = {
                "tool": "describe_universe",
                "data_state": "真实",
                "is_simulated": False,
                "params": {"as_of": as_of_s, "symbols": syms, "industry": industry, "max_rows": max_rows},
                "scope": {"symbols": syms, "industry": industry},
            }
            if n == 0:
                payload.update(
                    {
                        "as_of": as_of_s,
                        "n_symbols": 0, "n_tradable": 0, "n_suspended": 0, "n_st": 0,
                        "n_untradable": 0, "st_share": None,
                        "board_distribution": [], "industry_distribution": [],
                        "missing_industry": {"n_symbols": 0, "share": None},
                        "n_rows": 0, "truncated": False, "saved_to": None,
                        "note": "该日无行情数据（或筛选后为空）；未做任何前向/后向填充。",
                    }
                )
                return to_json(payload)
            df["tradable"] = df["tradable"].astype(bool)
            df["is_st"] = df["is_st"].astype(bool)
            n_tradable = int(df["tradable"].sum())
            n_st = int(df["is_st"].sum())
            n_suspended = n - n_tradable
            n_missing_ind = int(df["industry"].isna().sum())
            boards_order = ["main_sh", "main_sz", "chinext", "star", "bse", "unknown"]
            board_counts = {b: 0 for b in boards_order}
            for sym in df["symbol"].tolist():
                b = _board_of(sym)
                board_counts[b] = board_counts.get(b, 0) + 1
            board_dist = [{"board": b, "n": int(board_counts[b])} for b in boards_order if board_counts.get(b, 0) > 0]
            df["_ind"] = df["industry"].fillna("未分类")
            ind_rows = []
            for name, grp in df.groupby("_ind", sort=False):
                cap = grp["total_market_cap"].dropna()
                ind_rows.append(
                    {
                        "industry": str(name),
                        "n_symbols": int(len(grp)),
                        "n_st": int(grp["is_st"].sum()),
                        "share": float(len(grp) / n),
                        "total_market_cap": float(cap.sum()) if len(cap) else None,
                    }
                )
            ind_rows.sort(key=lambda r: (-r["n_symbols"], r["industry"]))
            total_ind = len(ind_rows)
            truncated = total_ind > max_rows
            saved_to = None
            out_ind = ind_rows
            if truncated:
                saved_to = save_cache(
                    pd.DataFrame(ind_rows), "describe_universe",
                    {"as_of": as_of_s, "symbols": syms, "industry": industry},
                )
                out_ind = ind_rows[:max_rows]
            payload.update(
                {
                    "as_of": as_of_s,
                    "n_symbols": n,
                    "n_tradable": n_tradable,
                    "n_suspended": n_suspended,
                    "n_st": n_st,
                    "n_untradable": n_suspended,
                    "st_share": float(n_st / n),
                    "board_distribution": board_dist,
                    "industry_distribution": out_ind,
                    "missing_industry": {"n_symbols": n_missing_ind,
                                         "share": float(n_missing_ind / n)},
                    "n_rows": len(out_ind),
                    "n_rows_total": total_ind,
                    "truncated": bool(truncated),
                    "saved_to": saved_to,
                    "note": "截面统计：分母为当日有 prices 行的股票数；含停牌/ST；未分类=industry 为空；"
                    "行业按当日 fundamentals.industry，不用最新行业回填；市值缺失不插补；"
                    "板块由代码前缀推断。",
                }
            )
            return to_json(payload)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def build_st_events(min_pre: int = 250, min_post: int = 60,
                    require_tradable: bool = True, max_rows: int = 1000) -> str:
    """按 t1 口径生成 ST 戴帽事件表（is_st false→true 首日）与筛选流程计数。

    Args:
        min_pre: 事件日前最少日频观测数（>=0），默认 250。
        min_post: 事件日后最少日频观测数（>=0），默认 60。
        require_tradable: 是否要求事件日 tradable=true，默认 True。
        max_rows: 返回 JSON 的最大行数（1-5000），默认 1000；超出则截断并落 CSV。
    Returns:
        JSON 字符串：counts（n_events_raw/n_events_after_pre/n_events_after_post/
        n_events_event_day_tradable/n_events_final/n_events_dropped_*）/
        rows（event_id,symbol,event_date,year,industry,n_pre,n_post,tradable）/
        n_rows/n_rows_total/truncated/saved_to/note；失败返回 {"error": "可读原因"}。
    """
    try:
        min_pre = _int_arg(min_pre, "min_pre", minimum=0, maximum=100000)
        min_post = _int_arg(min_post, "min_post", minimum=0, maximum=100000)
        if not isinstance(require_tradable, bool):
            raise ValueError("require_tradable 必须是 bool")
        max_rows = _max_rows_arg(max_rows, 1000, maximum=5000)
        with connection_scope() as con:
            raw = _st_events_all_df(con)
            n_raw = int(len(raw))
            after_pre = raw[raw["n_pre"] >= min_pre]
            after_post = after_pre[after_pre["n_post"] >= min_post]
            final = after_post[after_post["tradable"] == True] if require_tradable else after_post  # noqa: E712
            counts = {
                "n_events_raw": n_raw,
                "n_events_after_pre": int(len(after_pre)),
                "n_events_after_post": int(len(after_post)),
                "n_events_event_day_tradable": int(after_post["tradable"].sum()),
                "n_events_final": int(len(final)),
                "n_events_dropped_pre": int(n_raw - len(after_pre)),
                "n_events_dropped_post": int(len(after_pre) - len(after_post)),
                "n_events_dropped_tradable": int(len(after_post) - len(final)),
                "n_events_dropped_total": int(n_raw - len(final)),
            }
            ev = final.sort_values(["event_date", "symbol"], kind="mergesort").reset_index(drop=True).copy()
            ev.insert(0, "event_id", [f"EV{i:04d}" for i in range(1, len(ev) + 1)])
            ev["event_date"] = pd.to_datetime(ev["event_date"]).dt.strftime("%Y-%m-%d")
            if len(ev) > 0:
                ev["year"] = pd.to_datetime(ev["event_date"]).dt.year.astype(int)
            else:
                ev["year"] = pd.Series(dtype=int)
            ev = ev[["event_id", "symbol", "event_date", "year", "industry",
                     "n_pre", "n_post", "tradable"]].copy()
            ev["n_pre"] = ev["n_pre"].astype(int)
            ev["n_post"] = ev["n_post"].astype(int)
            ev["tradable"] = ev["tradable"].astype(bool)
            params = {"min_pre": min_pre, "min_post": min_post,
                      "require_tradable": require_tradable, "max_rows": max_rows}
            note = (
                "事件=按 symbol/date 排序 is_st false→true 的首日；首条记录 prev 为 NULL 不产生事件；"
                "n_pre/n_post 包含 tradable=false 行；筛选顺序 pre→post→event-day tradable；"
                "默认参数应复刻 t1 的 643→540→516→511 且行与 event_id 与 e_analysis/data/events.csv 一致；"
                "不含 t2 的市值/换手缺失剔除；同一股票可多次事件。"
            )
            if len(ev) == 0:
                note = "没有满足条件的事件（" + note + "）"
            return _pack_rows(
                "build_st_events", ev, params, max_rows=max_rows, note=note,
                extra={"counts": counts},
            )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@tool
def get_forward_returns(symbols: list[str] | str, signal_date: str,
                        horizons: list[int] | None = None, price_field: str = "adj_close",
                        max_rows: int = 200) -> str:
    """生成 signal_date 之后 h 个交易观测的前瞻收益标签（仅用于评估，严禁作特征）。

    Args:
        symbols: 1-50 个代码。
        signal_date: 信号日 YYYY-MM-DD（要求该日有该股票行）。
        horizons: 前瞻步数列表（1-250），默认 [1,5,20]；按该股票自身行序前 h 条观测。
        price_field: adj_close（默认）或 close。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 200。
    Returns:
        JSON 字符串：rows（symbol,signal_date,horizon,entry_date,exit_date,entry_price,
        exit_price,fwd_return,exit_tradable,n_tradable_days,valid）/n_rows/...；
        失败返回 {"error": "可读原因"}。
    """
    try:
        syms = _symbols_arg(symbols, max_n=50)
        sig_s = _date_arg(signal_date, "signal_date")
        if sig_s is None:
            raise ValueError("signal_date 必须提供 YYYY-MM-DD")
        if horizons is None:
            hs = [1, 5, 20]
        elif isinstance(horizons, str):
            hs = [int(x.strip()) for x in horizons.split(",") if x.strip()]
        elif isinstance(horizons, (list, tuple)):
            hs = list(horizons)
        else:
            raise ValueError("horizons 需要整数列表，例如 [1,5,20]")
        if not hs:
            raise ValueError("horizons 不能为空")
        clean_h: list[int] = []
        for h in hs:
            if isinstance(h, bool) or not isinstance(h, (int, np.integer)):
                raise ValueError("horizons 中的每个元素必须是整数")
            if int(h) < 1 or int(h) > 250:
                raise ValueError("horizons 中每个步数必须在 1 到 250 之间")
            clean_h.append(int(h))
        hs = sorted(set(clean_h))
        if price_field not in ("adj_close", "close"):
            raise ValueError("price_field 只能是 adj_close 或 close")
        max_rows = _max_rows_arg(max_rows, 200, maximum=2000)
        with connection_scope() as con:
            ph = ", ".join(["?"] * len(syms))
            q = (
                f"SELECT symbol, date, adj_close, close, tradable FROM prices "
                f"WHERE symbol IN ({ph}) AND date >= ? ORDER BY symbol, date"
            )
            df = con.execute(q, [*syms, date.fromisoformat(sig_s)]).df()
            rows = []
            for sym in syms:
                g = df[df["symbol"] == sym].sort_values("date", kind="mergesort")
                dates = [pd.Timestamp(x).date() for x in g["date"]]
                sig_pos = None
                for i, d in enumerate(dates):
                    if d.isoformat() == sig_s:
                        sig_pos = i
                        break
                if sig_pos is None:
                    for h in hs:
                        rows.append({
                            "symbol": sym, "signal_date": sig_s, "horizon": h,
                            "entry_date": None, "exit_date": None, "entry_price": None,
                            "exit_price": None, "fwd_return": None, "exit_tradable": None,
                            "n_tradable_days": None, "valid": False,
                        })
                    continue
                entry = g.iloc[sig_pos]
                entry_price = entry[price_field]
                for h in hs:
                    exit_pos = sig_pos + h
                    if exit_pos >= len(g):
                        rows.append({
                            "symbol": sym, "signal_date": sig_s, "horizon": h,
                            "entry_date": sig_s, "exit_date": None,
                            "entry_price": float(entry_price) if pd.notna(entry_price) else None,
                            "exit_price": None, "fwd_return": None, "exit_tradable": None,
                            "n_tradable_days": None, "valid": False,
                        })
                        continue
                    exit_row = g.iloc[exit_pos]
                    exit_price = exit_row[price_field]
                    valid = bool(
                        pd.notna(entry_price) and pd.notna(exit_price)
                        and float(entry_price) > 0 and float(exit_price) > 0
                    )
                    fwd = (float(exit_price) / float(entry_price) - 1.0) if valid else None
                    window = g.iloc[sig_pos + 1: exit_pos + 1]
                    n_tradable_days = int(window["tradable"].fillna(False).astype(bool).sum())
                    rows.append({
                        "symbol": sym, "signal_date": sig_s, "horizon": int(h),
                        "entry_date": dates[sig_pos].isoformat(),
                        "exit_date": dates[exit_pos].isoformat(),
                        "entry_price": float(entry_price) if pd.notna(entry_price) else None,
                        "exit_price": float(exit_price) if pd.notna(exit_price) else None,
                        "fwd_return": float(fwd) if fwd is not None else None,
                        "exit_tradable": bool(exit_row["tradable"]) if pd.notna(exit_row["tradable"]) else None,
                        "n_tradable_days": n_tradable_days,
                        "valid": valid,
                    })
            out_df = pd.DataFrame(rows)
            out_df = out_df.sort_values(["symbol", "horizon"], kind="mergesort").reset_index(drop=True)
            params = {"symbols": syms, "signal_date": sig_s, "horizons": hs,
                      "price_field": price_field, "max_rows": max_rows}
            note = (
                "前瞻标签故意使用 signal_date 之后的数据，只能用于评估/回测，绝不能作为 t 时刻特征；"
                "horizon h 按该股票自身行序前进 h 条（非日历日）；exit 行若停牌，adj_close 沿用前值；"
                "行数不足时 valid=false；adj_close 可避免除权除息假跌。"
            )
            return _pack_rows(
                "get_forward_returns", out_df, params, max_rows=max_rows, note=note,
                extra={"missing_symbols": sorted(set(syms) - set(df["symbol"].unique().tolist()))},
            )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def _load_events_input(events: Any) -> pd.DataFrame:
    """Accept list/dict/JSON string/CSV path and return validated event rows."""
    if isinstance(events, str):
        s = events.strip()
        if not s:
            raise ValueError("events 不能为空")
        if s.startswith("[") or s.startswith("{"):
            try:
                payload = json.loads(s)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"events JSON 解析失败：{exc}") from exc
        else:
            p = Path(s)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if not p.exists():
                raise ValueError(f"events 文件不存在：{s}")
            if p.suffix.lower() != ".csv":
                raise ValueError("events 字符串需是 JSON 或 .csv 路径")
            payload = pd.read_csv(p)
            if not {"symbol", "event_date"}.issubset(set(payload.columns)):
                raise ValueError("events CSV 至少需要 symbol、event_date 列")
            payload = payload.to_dict(orient="records")
    elif isinstance(events, dict):
        payload = [events]
    elif isinstance(events, (list, tuple)):
        payload = list(events)
    else:
        raise ValueError("events 需要事件字典列表、JSON 字符串或 CSV 路径")
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or len(payload) == 0:
        raise ValueError("events 不能为空列表")
    if len(payload) > 5000:
        raise ValueError("events 一次最多 5000 个事件")
    rows = []
    for i, e in enumerate(payload):
        if not isinstance(e, dict):
            raise ValueError(f"events 第 {i + 1} 项不是对象")
        if "symbol" not in e or "event_date" not in e:
            raise ValueError(f"events 第 {i + 1} 项缺少 symbol 或 event_date")
        sym = e["symbol"]
        if not isinstance(sym, str) or not SYMBOL_RE.match(sym.strip()):
            raise ValueError(f"events 第 {i + 1} 项 symbol 格式非法：{sym!r}")
        ed = _date_arg(e["event_date"], f"events[{i}].event_date")
        if ed is None:
            raise ValueError(f"events 第 {i + 1} 项 event_date 不能为空")
        eid = e.get("event_id")
        if eid is None or (isinstance(eid, float) and pd.isna(eid)):
            eid = f"F{i + 1:04d}"
        rows.append({"event_id": str(eid), "symbol": sym.strip(), "event_date": ed, "ord": i})
    return pd.DataFrame(rows, columns=["event_id", "symbol", "event_date", "ord"])


@tool
def get_event_features(events: list[dict] | str, fields: list[str] | None = None,
                       max_rows: int = 200) -> str:
    """对给定事件计算事件前特征（严格只用事件日 T 之前的数据，PIT）。

    Args:
        events: 事件列表、JSON 字符串或 CSV 路径（至少含 symbol,event_date；可含 event_id）。
        fields: log_mktcap, pe_ttm, pb_mrq, ret_60, vol_60, turnover_20 的子集；
            默认全部 6 个（与 t2 一致）。
        max_rows: 返回 JSON 的最大行数（1-2000），默认 200；超出则截断并落 CSV。
    Returns:
        JSON 字符串：rows（event_id,symbol,event_date + 特征 + turnover_valid_days,
        prev_tradable）/n_rows/n_rows_total/truncated/saved_to/note；
        失败返回 {"error": "可读原因"}。
    """
    try:
        ev_in = _load_events_input(events)
        if fields is None:
            flds = list(EVENT_FEATURES)
        elif isinstance(fields, str):
            flds = [x.strip() for x in fields.split(",") if x.strip()]
        elif isinstance(fields, (list, tuple)):
            flds = list(fields)
        else:
            raise ValueError("fields 需要字段名列表或逗号分隔字符串")
        if not flds:
            raise ValueError("fields 不能为空")
        for f in flds:
            if not isinstance(f, str) or f not in EVENT_FEATURES:
                raise ValueError(f"未知事件特征：{f!r}；可用：{EVENT_FEATURES}")
        flds = list(dict.fromkeys(flds))
        max_rows = _max_rows_arg(max_rows, 200, maximum=2000)
        syms = sorted(ev_in["symbol"].unique().tolist())
        with connection_scope() as con:
            con.register("_events_input", ev_in)
            ph = ", ".join(["?"] * len(syms))
            q = f"""
                WITH base AS (
                    SELECT p.symbol, p.date, p.adj_close, p.amount, p.tradable,
                           f.total_market_cap, f.pe_ttm, f.pb_mrq, f.circulating_a_market_cap,
                           ROW_NUMBER() OVER w AS rn,
                           LAG(p.adj_close, 1) OVER w AS adj_t1,
                           LAG(p.adj_close, 61) OVER w AS adj_t61,
                           LAST_VALUE(f.total_market_cap IGNORE NULLS) OVER (
                               PARTITION BY p.symbol ORDER BY p.date
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS mktcap_prev,
                           LAST_VALUE(f.pe_ttm IGNORE NULLS) OVER (
                               PARTITION BY p.symbol ORDER BY p.date
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pe_prev,
                           LAST_VALUE(f.pb_mrq IGNORE NULLS) OVER (
                               PARTITION BY p.symbol ORDER BY p.date
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pb_prev,
                           LAG(p.tradable) OVER w AS prev_tradable,
                           p.adj_close / NULLIF(LAG(p.adj_close, 1) OVER w, 0) - 1 AS dret,
                           CASE WHEN f.circulating_a_market_cap > 0
                                THEN p.amount / f.circulating_a_market_cap END AS turn
                    FROM prices p
                    JOIN fundamentals f ON f.symbol = p.symbol AND f.date = p.date
                    WHERE p.symbol IN ({ph})
                    WINDOW w AS (PARTITION BY p.symbol ORDER BY p.date)
                ),
                feat AS (
                    SELECT *,
                           CASE WHEN rn >= 62 THEN adj_t1 / NULLIF(adj_t61, 0) - 1 END AS ret_60,
                           CASE WHEN rn >= 62 THEN STDDEV_SAMP(dret) OVER (
                               PARTITION BY symbol ORDER BY date
                               ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING) END AS vol_60_daily,
                           CASE WHEN rn >= 21 THEN AVG(turn) OVER (
                               PARTITION BY symbol ORDER BY date
                               ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) END AS turnover_20,
                           CASE WHEN rn >= 21 THEN COUNT(turn) OVER (
                               PARTITION BY symbol ORDER BY date
                               ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING) END AS turnover_valid_days
                    FROM base
                )
                SELECT e.event_id, e.symbol, e.event_date,
                       CASE WHEN f.rn >= 2 AND f.mktcap_prev > 0 THEN LN(f.mktcap_prev) END AS log_mktcap,
                       CASE WHEN f.rn >= 2 THEN f.pe_prev END AS pe_ttm,
                       CASE WHEN f.rn >= 2 THEN f.pb_prev END AS pb_mrq,
                       f.ret_60, f.vol_60_daily * SQRT(252) AS vol_60,
                       f.turnover_20, f.turnover_valid_days, f.prev_tradable
                FROM _events_input e
                LEFT JOIN feat f
                  ON f.symbol = e.symbol AND f.date = CAST(e.event_date AS DATE)
                ORDER BY e.ord
            """
            out = con.execute(q, syms).df()
            keep = ["event_id", "symbol", "event_date", *flds, "turnover_valid_days", "prev_tradable"]
            # guards: if flds excludes some, drop them; if requested names are absent, select will fail loudly
            out = out[keep]
            params = {"fields": flds, "n_events": int(len(ev_in)), "max_rows": max_rows}
            note = (
                "特征只用事件日 T 之前的数据（T-1 及之前）：log_mktcap=ln(T 前最近非缺失总市值)；"
                "pe_ttm/pb_mrq=T 前最近非缺失（T-1 停牌时回溯到最后可交易日）；"
                "ret_60=adj_close[T-1]/adj_close[T-61]-1；vol_60=[T-60,T-1] 60 个日收益样本标准差×sqrt(252)；"
                "turnover_20=[T-20,T-1] 日均 amount/circulating_a_market_cap（停牌日 amount=0 记 0；"
                "circ 缺失日忽略；无有效日则 null）；与 e_analysis/scripts/psm_match.py 口径一致。"
            )
            if len(out) == 0:
                note = "没有可返回的事件行（" + note + "）"
            return _pack_rows("get_event_features", out, params, max_rows=max_rows, note=note)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)



