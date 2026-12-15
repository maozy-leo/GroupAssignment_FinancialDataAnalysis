#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analysis agents (@tool) for the Final_Project E topic.

Currently implements:
  - st_event_study: ST 戴帽事件研究（匹配超额收益 ATT / 双向 FE DID / 量能），
    只读复用 e_analysis/scripts/did_estimate.py 的核心计算，返回 7 字段 JSON 字符串。
  - st_exit_study: ST 摘帽事件研究（t16 摘帽第二 Agent；匹配超额收益 / 双向 FE DID /
    量能 / 事件研究 / 参考日与 raw AR 诊断），复用 compute_event_study_metrics 与
    did_estimate 核心，返回同样的 7 字段 JSON 字符串。

本模块不修改 e_analysis/、market.duckdb、data_center/；只读 DB 与输入 CSV。
"""
from __future__ import annotations

import math
import threading
import time
import types
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

try:  # package import
    from .tool_runtime import (
        PROJECT_ROOT,
        TOOL_REGISTRY,
        error_json,
        resolve_db_path,
        to_json,
        tool,
    )
except ImportError:  # run as a plain script from the agents directory
    from tool_runtime import (  # type: ignore
        PROJECT_ROOT,
        TOOL_REGISTRY,
        error_json,
        resolve_db_path,
        to_json,
        tool,
    )


# ---------------------------------------------------------------------------
# Constants / validation metadata
# ---------------------------------------------------------------------------
DID_ESTIMATE_PATH = PROJECT_ROOT / "e_analysis" / "scripts" / "did_estimate.py"
DEFAULT_EVENTS_FILE = "e_analysis/data/events.csv"
DEFAULT_MATCHED_FILE = "e_analysis/data/matched.csv"
DEFAULT_EXIT_EVENTS_FILE = "e_analysis/data/events_exit.csv"
DEFAULT_EXIT_MATCHED_FILE = "e_analysis/data/matched_exit.csv"
PRE_WINDOW = (-60, -11)
MIN_POST_DAYS_VOLUME = 5  # t3 win_mean 的 MIN_LEVEL_DAYS；[0,hi] 至少 5 个交易日
WEIGHTINGS = ("inv_k", "equal")

REQUIRED_EVENTS_COLUMNS = ["event_id", "symbol", "event_date"]
REQUIRED_MATCHED_COLUMNS = [
    "event_id", "event_date", "year", "industry",
    "treated_symbol", "symbol", "is_treated", "n_controls_in_set",
]

# did_estimate module (loaded read-only from source; no bytecode written to e_analysis/)
_DID_MODULE: types.ModuleType | None = None
_DID_LOCK = threading.Lock()

# Small cache of loaded did_estimate data dicts (keyed by DB + matched file stat).
_DATA_CACHE: dict[tuple, dict] = {}
_DATA_CACHE_ORDER: list[tuple] = []
_DATA_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 2
# Cache of event-day limit-up / extreme counts for the exit sample (same keying).
_EXIT_DAY_CACHE: dict[tuple, dict] = {}
_EXIT_DAY_CACHE_ORDER: list[tuple] = []
_EXIT_DAY_CACHE_LOCK = threading.Lock()

# Per-call timing of the last tool execution (diagnostics only; not in payload).
LAST_ELAPSED_SECONDS: float | None = None


class ToolInputError(ValueError):
    """Invalid user input; returned as {"error": ...} by the public tool."""


# ---------------------------------------------------------------------------
# Read-only loading of e_analysis/scripts/did_estimate.py
# ---------------------------------------------------------------------------
def _load_did_module() -> types.ModuleType:
    """Load e_analysis/scripts/did_estimate.py from source without writing bytecode.

    Reading the source and exec-ing it into a fresh module does not create
    e_analysis/__pycache__ (unlike SourceFileLoader), keeping e_analysis read-only.
    """
    global _DID_MODULE
    if _DID_MODULE is not None:
        return _DID_MODULE
    with _DID_LOCK:
        if _DID_MODULE is not None:
            return _DID_MODULE
        if not DID_ESTIMATE_PATH.exists():
            raise FileNotFoundError(f"找不到 e_analysis/scripts/did_estimate.py：{DID_ESTIMATE_PATH}")
        source = DID_ESTIMATE_PATH.read_text(encoding="utf-8")
        module = types.ModuleType("_agents_e_analysis_did_estimate")
        module.__file__ = str(DID_ESTIMATE_PATH)
        exec(compile(source, str(DID_ESTIMATE_PATH), "exec"), module.__dict__)  # noqa: S102
        _DID_MODULE = module
        return module


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _get_core_data(db_path: Path, matched_path: Path) -> dict:
    """Load (or reuse) did_estimate.load_data output for (db, matched file)."""
    key = (str(db_path.resolve()), _file_sig(db_path), str(matched_path.resolve()), _file_sig(matched_path))
    with _DATA_CACHE_LOCK:
        if key in _DATA_CACHE:
            return _DATA_CACHE[key]
        did = _load_did_module()
        data = did.load_data(Path(db_path), Path(matched_path))
        _DATA_CACHE[key] = data
        _DATA_CACHE_ORDER.append(key)
        while len(_DATA_CACHE_ORDER) > _MAX_CACHE_ENTRIES:
            old = _DATA_CACHE_ORDER.pop(0)
            _DATA_CACHE.pop(old, None)
        return data


def clear_data_cache() -> None:
    """Clear the in-process data cache (diagnostics / tests)."""
    with _DATA_CACHE_LOCK:
        _DATA_CACHE.clear()
        _DATA_CACHE_ORDER.clear()


# ---------------------------------------------------------------------------
# Path / CSV / consistency validation
# ---------------------------------------------------------------------------
def _resolve_input_path(value: Any, label: str) -> Path:
    if isinstance(value, Path):
        raw = str(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise ToolInputError(f"{label} 必须是字符串路径（相对 Final_Project 根目录或绝对路径）")
    raw = raw.strip()
    if not raw:
        raise ToolInputError(f"{label} 不能为空字符串")
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    try:
        p = p.resolve()
    except Exception:
        pass
    if not p.exists():
        raise ToolInputError(f"{label} 不存在：{raw}（解析为 {p}）")
    if not p.is_file():
        raise ToolInputError(f"{label} 必须是文件：{raw}（解析为 {p}）")
    return p


def _display_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return p.resolve().as_posix()


def _read_csv_input(path: Path, label: str, required_columns: list[str]) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ToolInputError(f"{label} 为空文件：{path}") from exc
    except Exception as exc:
        raise ToolInputError(f"{label} 无法读取为 CSV：{path}（{type(exc).__name__}: {exc}）") from exc
    if df is None or len(df) == 0:
        raise ToolInputError(f"{label} 为空文件（0 行）：{path}")
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ToolInputError(
            f"{label} 缺少必要列：{missing}；当前列：{list(df.columns)}"
        )
    return df


def _validate_pairing(events_df: pd.DataFrame, matched_df: pd.DataFrame) -> None:
    """Validate events.csv ↔ matched.csv consistency (clear Chinese errors)."""
    ev = events_df.copy()
    mf = matched_df.copy()

    for col in ("event_id", "symbol"):
        if ev[col].isna().any():
            raise ToolInputError(f"events_file 的 {col} 存在缺失值")
        ev[col] = ev[col].astype(str)
    if ev["event_id"].duplicated().any():
        dups = ev.loc[ev["event_id"].duplicated(), "event_id"].unique().tolist()[:5]
        raise ToolInputError(f"events_file 的 event_id 不唯一（示例 {dups}）")
    ev["event_date"] = pd.to_datetime(ev["event_date"], errors="coerce")
    if ev["event_date"].isna().any():
        raise ToolInputError("events_file 的 event_date 存在无法解析的日期（需 YYYY-MM-DD）")

    for col in ("event_id", "event_date", "treated_symbol", "symbol", "industry"):
        if mf[col].isna().any():
            raise ToolInputError(f"matched_file 的 {col} 存在缺失值")
    mf["event_id"] = mf["event_id"].astype(str)
    mf["treated_symbol"] = mf["treated_symbol"].astype(str)
    mf["symbol"] = mf["symbol"].astype(str)
    mf["event_date"] = pd.to_datetime(mf["event_date"], errors="coerce")
    if mf["event_date"].isna().any():
        raise ToolInputError("matched_file 的 event_date 存在无法解析的日期（需 YYYY-MM-DD）")

    is_t = pd.to_numeric(mf["is_treated"], errors="coerce")
    if is_t.isna().any() or not is_t.isin([0, 1]).all():
        raise ToolInputError("matched_file 的 is_treated 必须是 0/1")
    mf["_is_treated"] = is_t.astype(int)

    kv = pd.to_numeric(mf["n_controls_in_set"], errors="coerce")
    if kv.isna().any() or (kv % 1 != 0).any() or (kv < 0).any():
        raise ToolInputError("matched_file 的 n_controls_in_set 必须是非负整数")
    mf["_k"] = kv.astype(int)

    ev_idx = ev.drop_duplicates("event_id").set_index("event_id")
    unknown = sorted(set(mf["event_id"]) - set(ev_idx.index))
    if unknown:
        raise ToolInputError(
            f"events_file 与 matched_file 不匹配：matched_file 含 {len(unknown)} 个 events_file 中不存在的 event_id"
            f"（示例 {unknown[:5]}）"
        )

    ev_date = mf["event_id"].map(ev_idx["event_date"])
    bad_date = mf["event_date"] != ev_date
    if bad_date.any():
        sample = mf.loc[bad_date, "event_id"].unique().tolist()[:5]
        raise ToolInputError(
            f"events_file 与 matched_file 不匹配：{int(bad_date.sum())} 行 event_date 与 events_file 不一致"
            f"（示例 event_id={sample}）"
        )
    ev_symbol = mf["event_id"].map(ev_idx["symbol"])
    tr = mf["_is_treated"] == 1
    bad_sym = tr & (mf["treated_symbol"] != ev_symbol)
    if bad_sym.any():
        sample = mf.loc[bad_sym, "event_id"].unique().tolist()[:5]
        raise ToolInputError(
            f"events_file 与 matched_file 不匹配：{int(bad_sym.sum())} 个 treated 行的 treated_symbol 与 events_file 的 symbol 不一致"
            f"（示例 event_id={sample}）"
        )
    bad_sym2 = tr & (mf["symbol"] != mf["treated_symbol"])
    if bad_sym2.any():
        raise ToolInputError("matched_file 中 is_treated=1 行的 symbol 与 treated_symbol 不一致")
    if "industry" in ev.columns:
        ev_ind = ev_idx["industry"].fillna("<NA>").astype(str)
        bad_ind = mf["industry"].fillna("<NA>").astype(str) != mf["event_id"].map(ev_ind)
        if bad_ind.any():
            sample = mf.loc[bad_ind, "event_id"].unique().tolist()[:5]
            raise ToolInputError(
                f"events_file 与 matched_file 不匹配：{int(bad_ind.sum())} 行 industry 与 events_file 不一致"
                f"（示例 event_id={sample}）"
            )

    g = mf.groupby("event_id", sort=False).agg(
        n_rows=("event_id", "size"), n_treated=("_is_treated", "sum"), k=("_k", "first")
    )
    bad_tr = g["n_treated"] != 1
    if bad_tr.any():
        sample = g.index[bad_tr].tolist()[:5]
        raise ToolInputError(
            f"matched_file 每个事件必须恰有 1 行 is_treated=1；{int(bad_tr.sum())} 个事件不满足（示例 {sample}）"
        )
    bad_k = g["n_rows"] != (1 + g["k"])
    if bad_k.any():
        sample = g.index[bad_k].tolist()[:5]
        raise ToolInputError(
            f"matched_file 中 n_controls_in_set 与每个事件的对照行数不一致：{int(bad_k.sum())} 个事件不满足（示例 {sample}）"
        )
    if mf.duplicated(subset=["event_id", "symbol"]).any():
        raise ToolInputError("matched_file 存在重复的 (event_id, symbol) 行")
    if mf["_k"].max() < 1:
        raise ToolInputError("matched_file 中没有对照行（n_controls_in_set 全为 0）")


# ---------------------------------------------------------------------------
# Window / weighting validation
# ---------------------------------------------------------------------------
def _window_tag(lo: int, hi: int) -> str:
    """Window key tag in e_analysis naming: (-1,20)->m1_p20, (0,10)->0_p10, (-5,20)->m5_p20."""
    lo_s = f"m{abs(lo)}" if lo < 0 else str(lo)
    hi_s = f"p{hi}" if hi >= 0 else f"m{abs(hi)}"
    return f"{lo_s}_{hi_s}"


def _validate_window(window: Any) -> tuple[int, int]:
    if not isinstance(window, (tuple, list, np.ndarray)):
        raise ToolInputError(
            f"window 必须是长度为 2 的整数序列 (lo, hi)，例如 (-1, 20)；当前为 {window!r}"
        )
    if len(window) != 2:
        raise ToolInputError(f"window 长度必须为 2（当前长度 {len(window)}）：{window!r}")
    vals = []
    for v in [window[0], window[1]]:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ToolInputError(f"window 的两个元素必须是整数；当前为 {window!r}")
        vals.append(int(v))
    lo, hi = vals
    if lo > hi:
        raise ToolInputError(f"window 需满足 lo <= hi；当前为 ({lo}, {hi})")
    if lo < -60 or hi > 60:
        raise ToolInputError(f"window 超出允许范围 [-60, 60]：当前为 ({lo}, {hi})")
    if lo > 0 or hi < 0:
        raise ToolInputError(f"window 需满足 lo <= 0 <= hi（须包含事件日 τ=0）；当前为 ({lo}, {hi})")
    return lo, hi


# ---------------------------------------------------------------------------
# Pure computation on loaded did_estimate data
# ---------------------------------------------------------------------------
def compute_event_study_metrics(
    data: dict,
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> dict:
    """Compute all numeric metrics for one (window, weighting) combination.

    Pure with respect to loaded `did_estimate.load_data(...)` data; no I/O.
    Args:
        data: dict returned by e_analysis/did_estimate.load_data (window [-60,+60]).
        window: (lo, hi) within [-60, 60], lo <= 0 <= hi.
        weighting: "inv_k" or "equal".
        include_did: compute stock+calendar-date FE DID on [lo_d, hi], post=tau>=0.
        include_volume: compute abnormal log volume / turnover on [0, hi].
    Returns:
        dict of numeric metrics (all finite).
    """
    de = _load_did_module()
    lo, hi = int(window[0]), int(window[1])
    if weighting not in WEIGHTINGS:
        raise ToolInputError(f"weighting 必须是 'inv_k' 或 'equal'；当前为 {weighting!r}")
    if include_volume and hi < MIN_POST_DAYS_VOLUME - 1:
        raise ToolInputError(
            f"include_volume=True 需要事件后窗口 [0, hi] 至少有 {MIN_POST_DAYS_VOLUME} 个交易日（hi >= {MIN_POST_DAYS_VOLUME - 1}）；"
            f"当前 hi={hi}。请扩大 window 的 hi 或设 include_volume=False。"
        )

    pair = data["pair"]
    R = data["R"]
    E = int(data["E"])
    tag = _window_tag(lo, hi)

    # --- matched abnormal return (requested window) ---
    y, cnt = de.win_sum(R, lo, hi)
    valid = cnt >= 1
    fit = de.fit_event_level(pair, y, valid, weighting)
    fit_eq = de.fit_event_level(pair, y, valid, "equal")

    # --- pre-window placebo CAR (fixed [-60,-11]) ---
    yp, cntp = de.win_sum(R, PRE_WINDOW[0], PRE_WINDOW[1])
    validp = cntp >= 1
    pre = de.fit_event_level(pair, yp, validp, weighting)
    pre_eq = de.fit_event_level(pair, yp, validp, "equal")

    def _num(x):
        if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
            return int(x)
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f"计算结果出现非有限数值：{x!r}")
        return v

    metrics: dict[str, int | float] = {
        # primary keys (requested window; default window=(-1,20) reproduces CAR[-1,+20])
        "att_car_20": _num(fit["coef"]),
        "att_car_20_se": _num(fit["se"]),
        "att_car_20_t": _num(fit["t_stat"]),
        "att_car_20_p": _num(fit["p_value"]),
        "t_stat": _num(fit["t_stat"]),
        "p_value": _num(fit["p_value"]),
        "ci95_low": _num(fit["ci95_low"]),
        "ci95_high": _num(fit["ci95_high"]),
        "n_events": _num(fit["n_events"]),
        "n_controls": _num(fit["n_controls"]),
        "n_symbols": _num(fit["n_symbols"]),
        "n_obs": _num(fit["n_obs"]),
        "att_car_window": _num(fit["coef"]),
        # window-named keys (e.g. att_car_m1_p20 for default; att_car_0_10 for (0,10))
        f"att_car_{tag}": _num(fit["coef"]),
        f"att_car_{tag}_se": _num(fit["se"]),
        f"att_car_{tag}_t": _num(fit["t_stat"]),
        f"att_car_{tag}_p": _num(fit["p_value"]),
        # equal-weight ATT (always computed for replication / comparison)
        "att_car_20_equal": _num(fit_eq["coef"]),
        "att_car_20_equal_se": _num(fit_eq["se"]),
        "att_car_20_equal_t": _num(fit_eq["t_stat"]),
        "att_car_20_equal_p": _num(fit_eq["p_value"]),
        "att_car_20_equal_weight": _num(fit_eq["coef"]),
        f"att_car_{tag}_equal": _num(fit_eq["coef"]),
        f"att_car_{tag}_equal_se": _num(fit_eq["se"]),
        f"att_car_{tag}_equal_t": _num(fit_eq["t_stat"]),
        f"att_car_{tag}_equal_p": _num(fit_eq["p_value"]),
        # pre-window (always fixed [-60,-11])
        "pre_car_m60_m11": _num(pre["coef"]),
        "pre_car_m60_m11_se": _num(pre["se"]),
        "pre_car_m60_m11_t": _num(pre["t_stat"]),
        "pre_car_m60_m11_p": _num(pre["p_value"]),
        "pre_car_m60_m11_equal": _num(pre_eq["coef"]),
        "pre_car_m60_m11_equal_se": _num(pre_eq["se"]),
        "pre_car_m60_m11_equal_t": _num(pre_eq["t_stat"]),
        "pre_car_m60_m11_equal_p": _num(pre_eq["p_value"]),
    }

    # --- pre-trend diagnostics (risk text): joint Wald + near-event drift ---
    es_df, es_info = de.event_study_one(
        data, R, weighting, np.ones(E, dtype=bool), f"ar_{weighting}"
    )
    wald = de.parallel_trend_wald(es_info)
    near_mask = (es_df["rel_day"] >= -10) & (es_df["rel_day"] <= -2)
    near_mean = float(es_df.loc[near_mask, "ar_mean"].mean())
    metrics["pre_wald_chi2"] = _num(wald["wald_chi2"])
    metrics["pre_wald_df"] = _num(wald["df"])
    metrics["pre_wald_p"] = _num(wald["p_value"])
    metrics["near_pre_mean_ar"] = _num(near_mean)

    # --- bidirectional FE DID (stock + calendar-date FE, post = tau >= 0) ---
    if include_did:
        lo_d = lo if lo <= -1 else -1
        event_mask = np.ones(E, dtype=bool)
        base_ok = np.ones(len(pair), dtype=bool)
        panel = de.build_long_panel(
            data, R, base_ok, weighting, lo_d, hi, event_mask, "treated_symbol"
        )
        did = de.fit_panel_fe(
            panel["y"], panel["x"], panel["w"], panel["stock"], panel["n_stock"],
            panel["date"], panel["n_date"], panel["cluster"], panel["G"],
        )
        metrics.update({
            "did_coef": _num(did["coef"]),
            "did_se": _num(did["se"]),
            "did_t": _num(did["t_stat"]),
            "did_p": _num(did["p_value"]),
            "did_ci95_low": _num(did["ci95_low"]),
            "did_ci95_high": _num(did["ci95_high"]),
            "did_n_obs": _num(did["n_obs"]),
            "did_n_events": _num(panel["n_events"]),
            "did_n_controls": _num(panel["n_control_units"]),
            "did_n_symbols": _num(did["n_symbols"]),
            "did_n_stock_fe": _num(did["n_stock_fe"]),
            "did_n_date_fe": _num(did["n_date_fe"]),
        })

    # --- abnormal log volume / turnover (post part of window: [0, hi]) ---
    if include_volume:
        y_lv, _ = de.win_mean(data["LV"], 0, hi)
        valid_lv = data["base_ok_vol"] & np.isfinite(y_lv)
        lv = de.fit_event_level(pair, y_lv, valid_lv, weighting)
        y_lt, _ = de.win_mean(data["LT"], 0, hi)
        valid_lt = data["base_ok_to"] & np.isfinite(y_lt)
        lt = de.fit_event_level(pair, y_lt, valid_lt, weighting)
        if int(lv["n_events"]) == 0 or int(lt["n_events"]) == 0:
            raise ToolInputError(
                f"量能指标在事件后窗口 [0,{hi}] 内没有有效样本（需要至少 {MIN_POST_DAYS_VOLUME} 个有效交易日）；"
                "请扩大 window 的 hi 或设 include_volume=False。"
            )
        vtag = f"log_vol_0_p{hi}_{weighting}"
        ttag = f"log_turn_0_p{hi}_{weighting}"
        metrics.update({
            vtag: _num(lv["coef"]),
            f"{vtag}_se": _num(lv["se"]),
            f"{vtag}_t": _num(lv["t_stat"]),
            f"{vtag}_p": _num(lv["p_value"]),
            f"{vtag}_n_events": _num(lv["n_events"]),
            f"{vtag}_n_controls": _num(lv["n_controls"]),
            f"{vtag}_n_obs": _num(lv["n_obs"]),
            ttag: _num(lt["coef"]),
            f"{ttag}_se": _num(lt["se"]),
            f"{ttag}_t": _num(lt["t_stat"]),
            f"{ttag}_p": _num(lt["p_value"]),
            f"{ttag}_n_events": _num(lt["n_events"]),
            f"{ttag}_n_controls": _num(lt["n_controls"]),
            f"{ttag}_n_obs": _num(lt["n_obs"]),
            "abnormal_log_volume": _num(lv["coef"]),
            "abnormal_log_volume_se": _num(lv["se"]),
            "abnormal_log_volume_t": _num(lv["t_stat"]),
            "abnormal_log_volume_p": _num(lv["p_value"]),
            "abnormal_log_turnover": _num(lt["coef"]),
            "abnormal_log_turnover_se": _num(lt["se"]),
            "abnormal_log_turnover_t": _num(lt["t_stat"]),
            "abnormal_log_turnover_p": _num(lt["p_value"]),
        })

    # all metric values must be finite numbers (bool not accepted)
    for k, v in metrics.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float)):
            raise ValueError(f"metrics[{k}] 不是数值：{type(v).__name__}")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"metrics[{k}] 不是有限数值：{v}")
    return metrics


# ---------------------------------------------------------------------------
# Exit-specific diagnostics (reuse compute_event_study_metrics + did_estimate core)
# ---------------------------------------------------------------------------
def _get_exit_day_counts(db_path: Path, matched_path: Path, data: dict) -> dict:
    """Event-day one-price-limit / extreme return counts for the exit sample.

    Reads prices on the event day (T) for treated symbols (read-only DB) and
    returns counts used by the exit tool's metrics/risk (default: 32 / 5).
    """
    key = (str(db_path.resolve()), _file_sig(db_path), str(matched_path.resolve()), _file_sig(matched_path))
    with _EXIT_DAY_CACHE_LOCK:
        if key in _EXIT_DAY_CACHE:
            return dict(_EXIT_DAY_CACHE[key])
    pair = data["pair"]
    is_t = pair["is_treated"].to_numpy() == 1
    tr = pair.loc[is_t, ["event_id", "event_date", "treated_symbol"]].drop_duplicates("event_id").copy()
    tr["d"] = pd.to_datetime(tr["event_date"]).dt.strftime("%Y-%m-%d")
    syms = sorted(tr["treated_symbol"].astype(str).unique())
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register("symdf", pd.DataFrame({"symbol": syms}))
        px = con.execute(
            "SELECT symbol, date, high, low, adj_close, tradable FROM prices "
            "WHERE symbol IN (SELECT symbol FROM symdf) ORDER BY symbol, date"
        ).fetchdf()
    finally:
        con.close()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    px["prev_adj"] = px.groupby("symbol", sort=False)["adj_close"].shift(1)
    px["ret"] = px["adj_close"] / px["prev_adj"] - 1.0
    px.loc[px["tradable"].to_numpy() == False, "ret"] = 0.0  # noqa: E712
    px["d"] = px["date"].dt.strftime("%Y-%m-%d")
    x = tr.merge(
        px[["symbol", "d", "high", "low", "ret", "tradable"]],
        left_on=["treated_symbol", "d"], right_on=["symbol", "d"], how="left", sort=False,
    )
    if x["high"].isna().any() or x["low"].isna().any() or x["ret"].isna().any():
        miss = int((x["high"].isna() | x["low"].isna() | x["ret"].isna()).sum())
        raise ToolInputError(f"摘帽事件日价格数据缺失：{miss} 个 treated 事件在 market.duckdb 中找不到 T 日行情")
    one_price = (x["high"] == x["low"]) & (x["ret"].abs() >= 0.045)
    extreme = x["ret"].abs() >= 0.15
    out = {"n_oneprice_limit_T": int(one_price.sum()), "n_extreme_T_15": int(extreme.sum())}
    with _EXIT_DAY_CACHE_LOCK:
        _EXIT_DAY_CACHE[key] = dict(out)
        _EXIT_DAY_CACHE_ORDER.append(key)
        while len(_EXIT_DAY_CACHE_ORDER) > _MAX_CACHE_ENTRIES:
            old = _EXIT_DAY_CACHE_ORDER.pop(0)
            _EXIT_DAY_CACHE.pop(old, None)
    return dict(out)


def _exit_daily_ar(data: dict, scheme: str):
    """Per-tau raw mean AR and treated-symbol cluster influence for exit diagnostics.

    Same AR definition as did_estimate.event_study_one; used only to expose
    raw-level AR, reference-day AR and raw-level Wald (not a second estimator).
    """
    pair = data["pair"]
    R = data["R"]
    is_t = data["is_t"]
    E = int(data["E"])
    T = R.shape[1]
    k = pair["k"].to_numpy(dtype=float)
    ev = pair["event_code"].to_numpy()
    beta = np.full(T, np.nan)
    if scheme == "inv_k":
        t_row = np.zeros(E, dtype=int)
        t_row[ev[is_t]] = np.where(is_t)[0]
        ctrl = ~is_t
        evc = ev[ctrl]
        wc = 1.0 / k[ctrl]
        ar = np.full((E, T), np.nan)
        for j in range(T):
            rc = R[ctrl, j]
            fin = np.isfinite(rc)
            num = np.bincount(evc, weights=np.where(fin, wc * rc, 0.0), minlength=E)
            den = np.bincount(evc, weights=np.where(fin, wc, 0.0), minlength=E)
            with np.errstate(invalid="ignore", divide="ignore"):
                cmean = np.where(den > 0, num / den, np.nan)
            ar[:, j] = R[t_row, j] - cmean
        finite = np.isfinite(ar)
        n_tau = finite.sum(axis=0)
        beta = np.where(n_tau > 0, np.nansum(np.where(finite, ar, 0.0), axis=0) / np.maximum(n_tau, 1), np.nan)
        centered = np.where(finite, ar - beta, 0.0)
        ev_treat = pair.loc[is_t].set_index("event_code")["treated_symbol"].reindex(range(E)).to_numpy()
        codes, uniq = pd.factorize(ev_treat, sort=True)
        G = len(uniq)
        s = np.zeros((G, T))
        np.add.at(s, codes, centered)
        s = s / np.maximum(n_tau, 1)
        k_ev = pair.loc[is_t].set_index("event_code")["k"].reindex(range(E)).to_numpy(dtype=float)
        n_ref = float(np.sum(1.0 + k_ev))
        c = (G / (G - 1.0)) * ((n_ref - 1.0) / (n_ref - 2.0))
        return beta, s, c, G
    if scheme == "equal":
        codes, uniq = pd.factorize(pair["treated_symbol"].to_numpy(), sort=True)
        G = len(uniq)
        s = np.zeros((G, T))
        n_tau = np.zeros(T, dtype=int)
        for j in range(T):
            y = R[:, j]
            m = np.isfinite(y)
            yv = y[m]
            tv = is_t[m]
            cv = codes[m]
            nt = float(tv.sum())
            nc = float((~tv).sum())
            if nt <= 0 or nc <= 0:
                continue
            mu_t = float(yv[tv].mean())
            mu_c = float(yv[~tv].mean())
            beta[j] = mu_t - mu_c
            resid = np.where(tv, yv - mu_t, yv - mu_c)
            contrib = np.where(tv, resid / nt, -resid / nc)
            s[:, j] = np.bincount(cv, weights=contrib, minlength=G)
            n_tau[j] = int(m.sum())
        ref_n = int(n_tau[59]) if T > 59 else 815  # tau=-1 is index 59 in [-60,+60]
        c = (G / (G - 1.0)) * ((ref_n - 1.0) / (ref_n - 2.0))
        return beta, s, c, G
    raise ToolInputError("scheme 必须是 'inv_k' 或 'equal'")


def _exit_series(beta, s, c, G, taus, ref_tau: int = -1):
    de = _load_did_module()
    ref = int(np.where(taus == ref_tau)[0][0])
    se_raw = np.sqrt(c * (s * s).sum(axis=0))
    t_raw = np.divide(beta, se_raw, out=np.zeros_like(beta), where=se_raw > 0)
    p_raw = np.array([de.t_two_sided_p(float(x), G - 1) if np.isfinite(x) else 1.0 for x in t_raw])
    dcoef = beta - beta[ref]
    dS = s - s[:, [ref]]
    se = np.sqrt(c * (dS * dS).sum(axis=0))
    tstat = np.divide(dcoef, se, out=np.zeros_like(dcoef), where=se > 0)
    pval = np.array([de.t_two_sided_p(float(x), G - 1) if np.isfinite(x) else 1.0 for x in tstat])
    crit = de.t_crit_two_sided(0.05, G - 1)
    return {"beta": beta, "se_raw": se_raw, "t_raw": t_raw, "p_raw": p_raw,
            "coef": dcoef, "se": se, "t": tstat, "p": pval,
            "ci95_low": dcoef - crit * se, "ci95_high": dcoef + crit * se}


def _exit_wald(beta, s, c, taus, ref_tau: int, lo: int, hi: int, level: bool = False):
    de = _load_did_module()
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    if level:
        b = beta[idx]
        S = s[:, idx]
    else:
        ref = int(np.where(taus == ref_tau)[0][0])
        b = (beta - beta[ref])[idx]
        S = (s - s[:, [ref]])[:, idx]
    V = c * (S.T @ S)
    try:
        wald = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        wald = float(b @ np.linalg.pinv(V) @ b)
    df = len(idx)
    return wald, df, float(de.chi2_sf(wald, df))


def _exit_near(beta, s, c, G, taus, lo: int = -10, hi: int = -2):
    de = _load_did_module()
    idx = np.where((taus >= lo) & (taus <= hi))[0]
    mean = float(beta[idx].mean())
    sg = s[:, idx].sum(axis=1) / len(idx)
    se = math.sqrt(c * float((sg * sg).sum()))
    t = mean / se if se > 0 else float("nan")
    p = de.t_two_sided_p(t, G - 1) if math.isfinite(t) else 1.0
    crit = de.t_crit_two_sided(0.05, G - 1)
    return {"mean": mean, "se": se, "t": t, "p": p, "ci95_low": mean - crit * se, "ci95_high": mean + crit * se}


def compute_exit_event_study_metrics(
    data: dict,
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
    day_counts: dict | None = None,
    n_events_file: int | None = None,
    universe_size: int | None = None,
) -> dict:
    """Exit (摘帽) metrics: compute_event_study_metrics + t16 exit extras.

    Reuses compute_event_study_metrics for the common ATT/pre/DID/volume core
    and did_estimate for equal-weight DID / volume and event-day diagnostics.
    """
    de = _load_did_module()
    lo, hi = int(window[0]), int(window[1])
    if weighting not in WEIGHTINGS:
        raise ToolInputError(f"weighting 必须是 'inv_k' 或 'equal'；当前为 {weighting!r}")
    metrics = dict(compute_event_study_metrics(
        data, window=(lo, hi), weighting=weighting,
        include_did=include_did, include_volume=include_volume,
    ))

    def _num(x):
        if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
            return int(x)
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f"计算结果出现非有限数值：{x!r}")
        return v

    pair = data["pair"]
    R = data["R"]
    E = int(data["E"])
    is_t = data["is_t"]
    taus = np.arange(-60, 61, dtype=int)
    ref = int(np.where(taus == -1)[0][0])
    d0 = int(np.where(taus == 0)[0][0])
    st = {s: _exit_daily_ar(data, s) for s in ("inv_k", "equal")}
    ser = {s: _exit_series(st[s][0], st[s][1], st[s][2], st[s][3], taus) for s in ("inv_k", "equal")}
    prim = weighting
    w_eq = _exit_wald(st["equal"][0], st["equal"][1], st["equal"][2], taus, -1, PRE_WINDOW[0], PRE_WINDOW[1], False)
    w_raw_prim = _exit_wald(st[prim][0], st[prim][1], st[prim][2], taus, -1, PRE_WINDOW[0], PRE_WINDOW[1], True)
    w_raw_eq = _exit_wald(st["equal"][0], st["equal"][1], st["equal"][2], taus, -1, PRE_WINDOW[0], PRE_WINDOW[1], True)
    near = {s: _exit_near(st[s][0], st[s][1], st[s][2], st[s][3], taus) for s in ("inv_k", "equal")}

    metrics.update({
        "pre_wald_equal_chi2": _num(w_eq[0]),
        "pre_wald_equal_p": _num(w_eq[2]),
        "pre_wald_raw_chi2": _num(w_raw_prim[0]),
        "pre_wald_raw_p": _num(w_raw_prim[2]),
        "pre_wald_raw_equal_chi2": _num(w_raw_eq[0]),
        "pre_wald_raw_equal_p": _num(w_raw_eq[2]),
        "ar_at_reference_day": _num(ser[prim]["beta"][ref]),
        "ar_at_reference_day_se": _num(ser[prim]["se_raw"][ref]),
        "ar_at_reference_day_t": _num(ser[prim]["t_raw"][ref]),
        "ar_at_reference_day_p": _num(ser[prim]["p_raw"][ref]),
        "ar_at_reference_day_equal": _num(ser["equal"]["beta"][ref]),
        "control_mean_return_T_minus_1": _num(-ser[prim]["beta"][ref]),
        "near_pre_mean_ar_se": _num(near[prim]["se"]),
        "near_pre_mean_ar_t": _num(near[prim]["t"]),
        "near_pre_mean_ar_p": _num(near[prim]["p"]),
        "near_pre_mean_ar_equal": _num(near["equal"]["mean"]),
        "event_day_ar_mean": _num(ser[prim]["beta"][d0]),
        "event_day_ar_se": _num(ser[prim]["se_raw"][d0]),
        "event_day_ar_t": _num(ser[prim]["t_raw"][d0]),
        "event_day_ar_p": _num(ser[prim]["p_raw"][d0]),
        "event_day_coef": _num(ser[prim]["coef"][d0]),
        "event_day_coef_se": _num(ser[prim]["se"][d0]),
        "event_day_coef_t": _num(ser[prim]["t"][d0]),
        "event_day_coef_p": _num(ser[prim]["p"][d0]),
        "event_day_ar_mean_equal": _num(ser["equal"]["beta"][d0]),
        "event_day_ar_se_equal": _num(ser["equal"]["se_raw"][d0]),
        "event_day_ar_t_equal": _num(ser["equal"]["t_raw"][d0]),
        "event_day_ar_p_equal": _num(ser["equal"]["p_raw"][d0]),
    })

    if include_did:
        lo_d = lo if lo <= -1 else -1
        panel_eq = de.build_long_panel(
            data, R, np.ones(len(pair), dtype=bool), "equal", lo_d, hi,
            np.ones(E, dtype=bool), "treated_symbol",
        )
        did_eq = de.fit_panel_fe(
            panel_eq["y"], panel_eq["x"], panel_eq["w"], panel_eq["stock"], panel_eq["n_stock"],
            panel_eq["date"], panel_eq["n_date"], panel_eq["cluster"], panel_eq["G"],
        )
        metrics.update({
            "did_coef_equal": _num(did_eq["coef"]),
            "did_se_equal": _num(did_eq["se"]),
            "did_t_equal": _num(did_eq["t_stat"]),
            "did_p_equal": _num(did_eq["p_value"]),
            "did_n_obs_equal": _num(did_eq["n_obs"]),
        })

    if include_volume:
        y_lv, _ = de.win_mean(data["LV"], 0, hi)
        valid_lv = data["base_ok_vol"] & np.isfinite(y_lv)
        lv_eq = de.fit_event_level(pair, y_lv, valid_lv, "equal")
        y_lt, _ = de.win_mean(data["LT"], 0, hi)
        valid_lt = data["base_ok_to"] & np.isfinite(y_lt)
        lt_eq = de.fit_event_level(pair, y_lt, valid_lt, "equal")
        metrics.update({
            f"log_vol_0_p{hi}_equal": _num(lv_eq["coef"]),
            f"log_vol_0_p{hi}_equal_se": _num(lv_eq["se"]),
            f"log_turn_0_p{hi}_equal": _num(lt_eq["coef"]),
            f"log_turn_0_p{hi}_equal_se": _num(lt_eq["se"]),
        })

    k_pair = pair.loc[is_t, "k"].to_numpy(dtype=int)  # one row per event: k per event
    n_t1 = int((data["TRD"][is_t, de.TIDX[-1]] == 0).sum())
    n_t0 = int((data["TRD"][is_t, de.TIDX[0]] == 1).sum())
    n_t2 = int((data["TRD"][is_t, de.TIDX[-2]] == 1).sum())
    n_t1_start = int(((data["TRD"][is_t, de.TIDX[-2]] == 1) & (data["TRD"][is_t, de.TIDX[-1]] == 0)).sum())
    n_missing = int((~np.isfinite(R)).sum())
    n_ctrl_sym = int(pair.loc[~is_t, "symbol"].nunique())
    n_uniq = int(len(set(pair["symbol"].astype(str)) | set(pair["treated_symbol"].astype(str)))) if universe_size is None else int(universe_size)
    dc = day_counts or {"n_oneprice_limit_T": 0, "n_extreme_T_15": 0}
    metrics.update({
        "n_events_t_minus_1_suspended": n_t1,
        "n_events_t_tradable": n_t0,
        "n_events_t_minus_2_tradable": n_t2,
        "n_events_t_minus_1_suspend_start": n_t1_start,
        "n_control_symbols": n_ctrl_sym,
        "n_unique_symbols": n_uniq,
        "n_industries": _num(pair["industry"].nunique()),
        "n_event_dates": _num(pd.to_datetime(data["ev_attr"]["event_date"]).nunique()),
        "n_oneprice_limit_T": _num(dc.get("n_oneprice_limit_T", 0)),
        "n_extreme_T_15": _num(dc.get("n_extreme_T_15", 0)),
        "n_missing_return_cells": n_missing,
        "n_k1_events": _num((k_pair == 1).sum()),
        "n_k2_events": _num((k_pair == 2).sum()),
        "n_k3_events": _num((k_pair == 3).sum()),
    })
    # Keep the exit (t16) metric key set exactly (prune generic extras not in exit_results.json)
    for _k in ("att_car_window", "did_n_stock_fe", "did_n_date_fe"):
        metrics.pop(_k, None)
    for _k in list(metrics):
        if _k.startswith(("log_vol_", "log_turn_")) and _k.endswith(("_n_controls", "_n_obs")):
            metrics.pop(_k, None)
    for k, v in metrics.items():
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float)):
            raise ValueError(f"metrics[{k}] 不是数值：{type(v).__name__}")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"metrics[{k}] 不是有限数值：{v}")
    return metrics


# ---------------------------------------------------------------------------
# Payload building
# ---------------------------------------------------------------------------
def _fmt_pct(x: float, nd: int = 3) -> str:
    return f"{x * 100:.{nd}f}%"


def _build_conclusion(metrics: dict, window: tuple[int, int], weighting: str,
                      include_did: bool, include_volume: bool) -> str:
    lo, hi = window
    att = float(metrics["att_car_20"])
    se = float(metrics["att_car_20_se"])
    t = float(metrics["t_stat"])
    p = float(metrics["p_value"])
    if p < 0.01:
        sig = "在 1% 水平显著"
    elif p < 0.05:
        sig = "在 5% 水平显著"
    elif p < 0.10:
        sig = "在 10% 水平显著"
    else:
        sig = "不显著"
    direction = "为负" if att < 0 else ("为正" if att > 0 else "为零")
    pre = float(metrics["pre_car_m60_m11"])
    pre_t = float(metrics["pre_car_m60_m11_t"])
    txt = (
        f"在匹配样本内（{int(metrics['n_events'])} 个事件、{int(metrics['n_controls'])} 个对照、"
        f"{int(metrics['n_symbols'])} 个被处理股票聚类；weighting={weighting}），"
        f"ST 戴帽后窗口 [{lo:+d},{hi:+d}] 的匹配超额收益 ATT = {_fmt_pct(att)}"
        f"（SE={_fmt_pct(se)}，t={t:.2f}，p={p:.3g}），{direction}且{sig}；"
        f"事件前 [-60,-11] 匹配 CAR = {pre * 100:+.3f}%（t={pre_t:.2f}），平行趋势仅部分成立。"
    )
    if include_did:
        lo_d = lo if lo <= -1 else -1
        txt += (
            f"双向固定效应 DID（股票 FE + 日历日期 FE，面板 [{lo_d:+d},{hi:+d}]，post=τ≥0）"
            f"为 {_fmt_pct(float(metrics['did_coef']))}/日（SE={_fmt_pct(float(metrics['did_se']))}，"
            f"t={float(metrics['did_t']):.2f}，p={float(metrics['did_p']):.3g}）。"
        )
    if include_volume:
        vtag = f"log_vol_0_p{hi}_{weighting}"
        ttag = f"log_turn_0_p{hi}_{weighting}"
        txt += (
            f"匹配超额口径的异常 log 成交量（[0,{hi}]）为 {float(metrics[vtag]):.3f}"
            f"（t={float(metrics[vtag + '_t']):.2f}），异常 log 换手为 {float(metrics[ttag]):.3f}"
            f"（t={float(metrics[ttag + '_t']):.2f}）。"
        )
    txt += "以上是匹配样本内的 ATT，不是总体 ATE，也不主张无条件因果；识别局限见 risk。"
    return txt


def _build_risk(metrics: dict, window: tuple[int, int], weighting: str, n_events_file: int,
                n_control_symbols: int, n_industries: int, k_counts: dict) -> list[str]:
    """Risk narrative built from THIS call's metrics / sample facts.

    Rules:
      - every result number comes from the current metrics (weighting- and window-specific);
      - window-independent static facts are prefixed and/or refer to e_analysis/reports/robustness.md;
      - no numbers that the tool does not compute (e.g. strict 1:3 pre CAR) are stated;
      - DID / volume results are not described here, so include_did=False or
        include_volume=False never leaves stale DID/volume claims in risk.
    """
    lo, hi = window
    att = float(metrics["att_car_20"])
    att_t = float(metrics["t_stat"])
    pre = float(metrics["pre_car_m60_m11"])
    pre_se = float(metrics["pre_car_m60_m11_se"])
    pre_t = float(metrics["pre_car_m60_m11_t"])
    pre_p = float(metrics["pre_car_m60_m11_p"])
    wald = float(metrics["pre_wald_chi2"])
    wald_df = int(metrics["pre_wald_df"])
    wp = float(metrics["pre_wald_p"])
    near = float(metrics["near_pre_mean_ar"])
    k_txt = "、".join(f"1:{int(v)}" if k == 1 else f"{int(k)}:{int(v)}" for k, v in sorted(k_counts.items()))
    risk = [
        (
            "平行趋势仅部分成立：事件前 [-60,-11] 匹配 CAR = "
            f"{pre * 100:+.3f}%（SE={pre_se * 100:.3f}%，t={pre_t:.2f}，p={pre_p:.4g}），按当前权重（{weighting}）的事件前"
            f"逐日系数联合 Wald χ²({wald_df})={wald:.2f}（p={wp:.4g}）拒绝原假设；临近事件前 [-10,-2] 日均异常收益 "
            f"{near * 100:+.3f}%；当前窗口 [{lo:+d},{hi:+d}] 的 ATT = {att * 100:+.3f}%（t={att_t:.2f}）。"
            "严格 1:3 等稳健性检验见 e_analysis/reports/robustness.md（本工具不重算）。"
        ),
        (
            "T-1 全停牌（默认匹配样本（matched.csv）事实，非本工具重新判定）：全部事件的 T-1 均为 tradable=false；"
            "事件日 T 是停牌后复牌且首次 is_st=true 的可交易日，不是公告日；停牌日收益按 0 记录，"
            "T-1 停牌可能包含信息提前泄露/选择停牌。"
            f"当前样本匹配事件数 = {int(metrics['n_events'])}（events_file 行数 {n_events_file}）。"
        ),
        (
            "ST 戴帽非随机（方法/识别局限）：PSM 只平衡事件前可观测特征（log_mktcap、PE、PB、ret_60、vol_60、turnover_20），"
            "不可观测的盈利趋势/治理/退市风险仍可能混杂；估计为匹配样本内的 ATT，不是总体 ATE，也不主张无条件因果。"
        ),
        (
            f"对照跨事件复用与退市删失：当前 {int(metrics['n_controls'])} 个对照行来自 {n_control_symbols} 只对照股票，"
            "同一对照可在跨事件复用，跨事件/跨 cluster 相关未被完全消除；"
            "默认匹配样本（matched.csv）事实：个别对照股票退市造成少数缺失对照单元-日（具体见 e_analysis/reports/robustness.md）；"
            "ST 后长期退市风险更高。"
        ),
        (
            f"部分匹配与权重选择：当前样本 k 分布为 {k_txt}（部分匹配事件保留可得对照）；weighting={weighting}，"
            "1/k 与 equal 权重结果略有差异；PS 仅在同事件日同行业内比较，绝对水平不跨事件解释。"
        ),
        (
            "交易制度事实（非本次估计结果）：ST 股票适用 5% 涨跌停（创业板/科创板 ST 为 20%），事件日及窗口收益受涨跌停限制；"
            f"当前匹配样本覆盖 {n_industries} 个行业；事件日期高度聚集（见 e_analysis/reports/robustness.md），日度横截面相关仍可能存在。"
        ),
    ]
    return risk


# ---------------------------------------------------------------------------
# Tool implementation
# ---------------------------------------------------------------------------
def _st_event_study_impl(
    events_file: Any,
    matched_file: Any,
    window: Any,
    weighting: Any,
    include_did: Any,
    include_volume: Any,
) -> str:
    if not isinstance(weighting, str):
        raise ToolInputError(f"weighting 必须是字符串 'inv_k' 或 'equal'；当前为 {weighting!r}")
    if weighting not in WEIGHTINGS:
        raise ToolInputError(f"weighting 必须是 'inv_k' 或 'equal'；当前为 {weighting!r}")
    lo, hi = _validate_window(window)
    if not isinstance(include_did, (bool, np.bool_)):
        raise ToolInputError("include_did 必须是布尔值 True/False")
    if not isinstance(include_volume, (bool, np.bool_)):
        raise ToolInputError("include_volume 必须是布尔值 True/False")
    include_did = bool(include_did)
    include_volume = bool(include_volume)
    if include_volume and hi < MIN_POST_DAYS_VOLUME - 1:
        raise ToolInputError(
            f"include_volume=True 需要事件后窗口 [0, hi] 至少有 {MIN_POST_DAYS_VOLUME} 个交易日（hi >= {MIN_POST_DAYS_VOLUME - 1}）；"
            f"当前 hi={hi}。请扩大 window 的 hi 或设 include_volume=False。"
        )

    events_path = _resolve_input_path(events_file, "events_file")
    matched_path = _resolve_input_path(matched_file, "matched_file")
    events_df = _read_csv_input(events_path, "events_file", REQUIRED_EVENTS_COLUMNS)
    matched_df = _read_csv_input(matched_path, "matched_file", REQUIRED_MATCHED_COLUMNS)
    _validate_pairing(events_df, matched_df)

    symbols = set(matched_df["symbol"].dropna().astype(str)) | set(
        matched_df["treated_symbol"].dropna().astype(str)
    )
    universe = sorted(symbols)
    if not universe:
        raise ToolInputError("matched_file 中没有有效 symbol，无法构造 universe")

    try:
        db_path = resolve_db_path()
    except Exception as exc:
        raise ToolInputError(f"找不到可用的 market.duckdb：{exc}") from exc

    data = _get_core_data(db_path, matched_path)
    metrics = compute_event_study_metrics(
        data, window=(lo, hi), weighting=weighting,
        include_did=include_did, include_volume=include_volume,
    )
    as_of = str(data["meta"]["data_end"])

    pair = data["pair"]
    is_t_pair = pair["is_treated"].to_numpy() == 1
    k_counts = {
        int(k): int(v) for k, v in pair.loc[is_t_pair, "k"].value_counts().sort_index().items()
    }
    n_control_symbols = int(pair.loc[~is_t_pair, "symbol"].nunique())
    n_industries = int(pair["industry"].nunique())
    lo_d = lo if lo <= -1 else -1

    params: dict[str, Any] = {
        "events_file": _display_path(events_path),
        "matched_file": _display_path(matched_path),
        "window": [int(lo), int(hi)],
        "weighting": weighting,
        "include_did": include_did,
        "include_volume": include_volume,
        "pre_window": [int(PRE_WINDOW[0]), int(PRE_WINDOW[1])],
        "did_window": [int(lo_d), int(hi)] if include_did else None,
        "volume_window": [0, int(hi)] if include_volume else None,
        "return_definition": "日收益 = adj_close[t]/adj_close[t-1]-1；停牌日（tradable=false）收益记 0",
        "event_time_definition": "τ=0 为事件日 T（停牌后复牌且首次 is_st=true 的可交易日，不是公告日）；τ=-1 为 T-1（全部事件 tradable=false）",
        "abnormal_return_definition": (
            "AR = treated 日收益 − 同事件匹配对照加权均值（inv_k：每个事件对照总权重=1；"
            "equal：每个匹配观测等权）；事件层等权平均得 ATT/CAR"
        ),
        "clustering": (
            "按 treated symbol 聚类；事件层 CR1 校正 G/(G-1)*(N-1)/(N-2)；"
            "DID CR1 校正 G/(G-1)*(N-1)/(N-K)，K=n_stock_fe+n_date_fe+回归元个数"
        ),
        "did_specification": (
            "y = 股票(symbol) FE + 日历日期 FE + β·Treat×Post；Post=1[τ≥0]；加权最小二乘；聚类 treated symbol；"
            "inv_k 时对照权重 1/k_valid，equal 时全 1"
        ),
        "did_note": (
            "当 window 的 lo=0 时没有 pre 期，DID 自动使用 τ=-1 作为基准日（did_window=[-1,hi]）；"
            "CAR 仍严格按请求的 window；did_window 见 params"
        ),
        "volume_definition": (
            "异常 log 成交量/换手 = log(volume 或 turnover / 该股事件前 [-60,-11] 可交易日基准均值)，基准至少 10 个有效日；"
            "在 [0, hi] 内取有效日均值、winsorize 1%/99%，要求至少 5 个有效日；turnover = amount/circulating_a_market_cap"
        ),
        "pre_trend_test": {
            "weighting": weighting,
            "pre_window": [int(PRE_WINDOW[0]), int(PRE_WINDOW[1])],
            "n_days": int(metrics["pre_wald_df"]),
            "wald_chi2": float(metrics["pre_wald_chi2"]),
            "wald_p": float(metrics["pre_wald_p"]),
            "near_window": [-10, -2],
            "near_event_mean_ar": float(metrics["near_pre_mean_ar"]),
        },
        "sample_counts": {
            "events_file_rows": int(len(events_df)),
            "matched_rows": int(len(pair)),
            "events": int(data["E"]),
            "treated_obs": int(data["E"]),
            "control_obs": int((~data["is_t"]).sum()),
            "treated_symbols": int(data["G"]),
            "control_symbols": n_control_symbols,
            "universe_symbols": int(len(universe)),
            "industries": n_industries,
            "k_distribution": {str(k): int(v) for k, v in k_counts.items()},
        },
        "data_state": "真实",
        "is_simulated": False,
        "data_source": "market.duckdb（只读）",
        "engine": "e_analysis/scripts/did_estimate.py（按文件路径只读导入并复用核心计算；不改写 e_analysis）",
        "agent_note": (
            "agent=st_event_study；底层 e_analysis/results/did_results.json 的 agent 为 did-analyst，"
            "默认参数复现其主结果（同一计算口径）"
        ),
        "metrics_key_note": (
            "att_car_20 / att_car_20_se / t_stat / p_value / n_events / n_controls / n_symbols / n_obs "
            "对应当前请求 window 的估计；默认 window=(-1,20) 时即 CAR[-1,+20]；att_car_{tag} 为同一估计的窗口命名键；"
            "att_car_20_equal 为 equal 权重 ATT"
        ),
        "as_of": as_of,
    }

    conclusion = _build_conclusion(metrics, (lo, hi), weighting, include_did, include_volume)
    risk = _build_risk(metrics, (lo, hi), weighting, int(len(events_df)), n_control_symbols, n_industries, k_counts)

    payload = {
        "agent": "st_event_study",
        "as_of": as_of,
        "universe": universe,
        "params": params,
        "metrics": metrics,
        "conclusion": conclusion,
        "risk": risk,
    }
    return to_json(payload)


# ---------------------------------------------------------------------------
# Public @tool
# ---------------------------------------------------------------------------
@tool
def st_event_study(
    events_file: str = "e_analysis/data/events.csv",
    matched_file: str = "e_analysis/data/matched.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在 PSM 匹配样本上估计 ST 戴帽事件（事件日 T=停牌复牌且首次 ST 可交易日）的匹配超额收益与双向 FE DID。

    Args:
        events_file: 事件表 CSV 路径（相对 Final_Project 根目录或绝对路径），默认 "e_analysis/data/events.csv"；
            需含 event_id、symbol、event_date（可含 industry）列，且与 matched_file 的事件日/代码/行业一致。
        matched_file: PSM 匹配样本 CSV 路径（相对 Final_Project 根目录或绝对路径），默认 "e_analysis/data/matched.csv"；
            需含 event_id、event_date、year、industry、treated_symbol、symbol、is_treated、n_controls_in_set 列。
        window: 事件时间窗口 (lo, hi)（交易日相对事件日 T；默认 (-1, 20)）；要求 -60 <= lo <= 0 <= hi <= 60 且 lo <= hi。
        weighting: 匹配对照权重口径，"inv_k"（每个事件对照总权重=1；默认）或 "equal"（每个匹配观测等权）。
        include_did: 是否计算股票 FE + 日历日期 FE 的双向固定效应 DID（post=τ≥0；默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（事件后 [0, hi]；默认 True，要求 hi >= 4）。
    Returns:
        JSON 字符串，7 字段 agent/as_of/universe/params/metrics/conclusion/risk：
        agent="st_event_study"；as_of 为数据最大日期（默认 "2026-12-11"）；universe 为 matched.csv 的
        唯一 symbol 排序列表（list[str]）；metrics 为有限数值字典（默认参数复现 e_analysis 的
        ATT CAR[-1,+20]=-0.236957695864、DID=-0.012067398507 等）；conclusion 说明匹配样本内效应；
        risk 为非空字符串列表。失败返回 {"error": "可读中文原因"}。
    """
    global LAST_ELAPSED_SECONDS
    t0 = time.perf_counter()
    try:
        out = _st_event_study_impl(
            events_file=events_file, matched_file=matched_file, window=window,
            weighting=weighting, include_did=include_did, include_volume=include_volume,
        )
    except ToolInputError as exc:
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return error_json(str(exc))
    except Exception as exc:  # never raise raw exceptions from the tool
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return error_json(f"st_event_study 运行失败：{type(exc).__name__}: {exc}")
    LAST_ELAPSED_SECONDS = time.perf_counter() - t0
    return out


def _build_exit_conclusion(metrics: dict, window: tuple[int, int], weighting: str,
                           include_did: bool, include_volume: bool) -> str:
    lo, hi = window
    att = float(metrics["att_car_20"])
    se = float(metrics["att_car_20_se"])
    t = float(metrics["t_stat"])
    p = float(metrics["p_value"])
    if p < 0.01:
        sig = "在 1% 水平显著"
    elif p < 0.05:
        sig = "仅 5% 边缘显著"
    elif p < 0.10:
        sig = "在 10% 水平边缘显著（未达 5%）"
    else:
        sig = "统计上不显著"
    direction = "为正" if att > 0 else ("为负" if att < 0 else "为零")
    txt = (
        f"在匹配样本内（{int(metrics['n_events'])} 个摘帽事件、{int(metrics['n_controls'])} 个对照、"
        f"{int(metrics['n_symbols'])} 个 treated symbol 聚类；weighting={weighting}），"
        f"摘帽后窗口 [{lo:+d},{hi:+d}] 的匹配超额收益 ATT = {att * 100:+.3f}%"
        f"（SE={se * 100:.3f}%，t={t:.2f}，p={p:.3g}），{direction}但{sig}"
    )
    if weighting != "equal":
        txt += (
            f"；equal 权重 ATT = {float(metrics['att_car_20_equal']) * 100:+.3f}%"
            f"（p={float(metrics['att_car_20_equal_p']):.3g}）"
        )
    txt += "；该累计 CAR 对 T 日一字涨停/极端复牌事件敏感、依赖极端事件（剔除后 ATT 不显著，见 risk / e_analysis/reports/exit_robustness.md）。"
    if include_did:
        txt += (
            f"双向固定效应 DID（股票 FE + 日历日期 FE，post=τ≥0）为 "
            f"{float(metrics['did_coef']) * 100:+.3f}%/日（SE={float(metrics['did_se']) * 100:.3f}%，"
            f"t={float(metrics['did_t']):.2f}，p={float(metrics['did_p']):.3g}）。"
        )
    if include_volume:
        vtag = f"log_vol_0_p{hi}_{weighting}"
        ttag = f"log_turn_0_p{hi}_{weighting}"
        lv = float(metrics[vtag])
        lt = float(metrics[ttag])
        vol_word = "显著放大" if (lv > 0 and lt > 0) else "显著变化"
        txt += (
            f"成交量与换手{vol_word}：异常 log 成交量（[0,{hi}]）为 {lv:+.3f}"
            f"（t={float(metrics[vtag + '_t']):.2f}），异常 log 换手为 {lt:+.3f}"
            f"（t={float(metrics[ttag + '_t']):.2f}），约 +{lv * 100:.0f}%/+{lt * 100:.0f}% on log。"
        )
    txt += "以上是匹配样本内的结果，不是总体 ATE，也不主张绝对/无条件因果；识别局限见 risk。"
    return txt


def _build_exit_risk(metrics: dict, window: tuple[int, int], weighting: str,
                     include_did: bool, include_volume: bool, n_events_file: int,
                     n_control_symbols: int, n_industries: int, k_counts: dict) -> list[str]:
    """摘帽 risk：t16 六点保留意见，全部动态取本次 metrics/当前样本，不写未计算静态数字。"""
    lo, hi = window
    att = float(metrics["att_car_20"])
    att_t = float(metrics["t_stat"])
    pre = float(metrics["pre_car_m60_m11"])
    pre_se = float(metrics["pre_car_m60_m11_se"])
    pre_t = float(metrics["pre_car_m60_m11_t"])
    pre_p = float(metrics["pre_car_m60_m11_p"])
    wald = float(metrics["pre_wald_chi2"])
    wald_df = int(metrics["pre_wald_df"])
    wp = float(metrics["pre_wald_p"])
    raw_wald = float(metrics["pre_wald_raw_chi2"])
    raw_p = float(metrics["pre_wald_raw_p"])
    ar_ref = float(metrics["ar_at_reference_day"])
    ar_ref_se = float(metrics["ar_at_reference_day_se"])
    ar_ref_t = float(metrics["ar_at_reference_day_t"])
    ar_ref_p = float(metrics["ar_at_reference_day_p"])
    ctl_mean = float(metrics["control_mean_return_T_minus_1"])
    near = float(metrics["near_pre_mean_ar"])
    near_t = float(metrics["near_pre_mean_ar_t"])
    n_ev = int(metrics["n_events"])
    n_ctrl = int(metrics["n_controls"])
    n_events_file = int(n_events_file)
    unmatched = n_events_file - n_ev
    match_rate = (100.0 * n_ev / n_events_file) if n_events_file > 0 else float("nan")
    n_onep = int(metrics["n_oneprice_limit_T"])
    n_ext = int(metrics["n_extreme_T_15"])
    n_t1_susp = int(metrics["n_events_t_minus_1_suspended"])
    n_t0 = int(metrics["n_events_t_tradable"])
    n_missing = int(metrics["n_missing_return_cells"])
    n_industries = int(metrics["n_industries"])
    n_event_dates = int(metrics["n_event_dates"])
    k_txt = "、".join(f"1:{int(v)}" if k == 1 else f"{int(k)}:{int(v)}" for k, v in sorted(k_counts.items()))
    wald_word = "不拒绝" if raw_p >= 0.05 else "拒绝"
    pre_conc = "不支持明显预趋势" if raw_p >= 0.05 else "提示可能存在预趋势"
    t1_lead = ("T-1 全部停牌（即 T-1 全停牌；事件定义/样本事实，非本工具重新判定）"
               if n_t1_susp == n_ev else "T-1 停牌（事件定义/样本事实，非本工具重新判定）")
    if include_did and include_volume:
        did_vol = "，DID 与量能仍显著"
    elif include_did:
        did_vol = "，DID 仍显著"
    elif include_volume:
        did_vol = "，量能仍显著"
    else:
        did_vol = ""
    vol_tail = "，因此正收益证据弱于量能证据" if include_volume else ""
    rob_prefix = "t16 稳健性（默认 inv_k、[-1,+20]）" if (lo, hi) == (-1, 20) and weighting == "inv_k" else "t16 稳健性（默认参数）"
    risk = [
        (
            f"平行趋势/参考日局限：raw pre CAR[-60,-11] {pre_conc}（"
            f"CAR = {pre * 100:+.3f}%，SE={pre_se * 100:.3f}%，t={pre_t:.2f}，p={pre_p:.4g}，≈{pre_p:.2f}；raw AR 水平联合 "
            f"Wald χ²({wald_df})={raw_wald:.2f}（p={raw_p:.4g}，≈{raw_p:.3f}），{wald_word}明显预趋势）；"
            f"但相对 τ=-1 的归一化 pre 系数联合 Wald χ²({wald_df})={wald:.2f}（p={wp:.4g}）拒绝。"
            f"原因是 T-1 停牌：treated 收益按 0，匹配对照 T-1 加权均值 = {ctl_mean * 100:+.3f}%，"
            f"参考日 AR = {ar_ref * 100:+.3f}%（SE={ar_ref_se * 100:.3f}%，t={ar_ref_t:.2f}，p={ar_ref_p:.4g}），"
            "使归一化 pre 系数被参考日机械抬高（见 e_analysis/reports/exit_robustness.md）；不能据此宣称平行趋势成立。"
            f"临近事件前 [-10,-2] 日均原始 AR = {near * 100:+.3f}%（t={near_t:.2f}）；"
            f"当前窗口 [{lo:+d},{hi:+d}] 的 ATT = {att * 100:+.3f}%（t={att_t:.2f}）。"
        ),
        (
            f"累计 CAR 对一字涨停/极端复牌敏感：当前样本 T 日一字/接近涨停（high==low 且 |ret|≥4.5%）{n_onep} 个事件、"
            f"T 日 |ret|≥15% 的极端事件 {n_ext} 个；{rob_prefix}显示剔除这些事件后 ATT 不显著"
            f"{did_vol}（本工具不重算，详见 e_analysis/reports/exit_robustness.md）{vol_tail}。"
        ),
        (
            f"{t1_lead}：本匹配样本 T-1 停牌 {n_t1_susp}/{n_ev}、"
            f"T 日可交易 {n_t0}/{n_ev}；事件日 T 是停牌后复牌且首个 is_st=false 的可交易日，不是公告日；"
            "停牌日收益按 0 记录，T-1 停牌可能包含信息提前泄露/选择停牌，并影响参考日 AR。"
        ),
        (
            "摘帽非随机/可观测混杂：摘帽由财务/合规状况改善等触发，PSM 只平衡事件前可观测特征"
            "（log_mktcap、PE、PB、ret_60、vol_60、turnover_20）；不可观测的盈利趋势、治理、退市/重整风险与"
            "信息提前泄露仍可能混杂；估计为匹配样本内 ATT，不是总体 ATE，不主张绝对因果。"
        ),
        (
            f"对照跨事件复用与退市删失：当前 {n_ctrl} 个对照行来自 {n_control_symbols} 只对照股票，"
            "同一对照可在跨事件复用，跨事件/跨 cluster 相关未被完全消除；"
            f"当前匹配窗口内缺失收益单元 {n_missing} 个；摘帽后长期退市/样本删失及 {unmatched} 个未匹配事件"
            "未被本估计覆盖（详见 exit_robustness.md / psm_exit_summary.json）。"
        ),
        (
            f"匹配率与样本代表性：匹配率仅 {match_rate:.1f}%（{n_ev}/{n_events_file}），即仅 {n_ev} 个摘帽事件匹配、"
            f"{unmatched} 个未匹配，外推到全样本需谨慎；当前样本 k 分布 {k_txt}（部分匹配事件保留可得对照）；"
            f"weighting={weighting}"
            + (
                f"，equal 权重 ATT={float(metrics['att_car_20_equal']) * 100:+.3f}%"
                f"（t={float(metrics['att_car_20_equal_t']):.2f}，p={float(metrics['att_car_20_equal_p']):.4g}）"
                if weighting != "equal" else ""
            )
            + f"；PS 仅在同事件日同行业内比较，绝对水平不跨事件解释；当前匹配样本覆盖 {n_industries} 个行业、"
            f"{n_event_dates} 个事件日，事件日期高度聚集，日度横截面相关仍可能存在。"
        ),
    ]
    return risk


def _st_exit_study_impl(
    events_file: Any,
    matched_file: Any,
    window: Any,
    weighting: Any,
    include_did: Any,
    include_volume: Any,
) -> str:
    if not isinstance(weighting, str):
        raise ToolInputError(f"weighting 必须是字符串 'inv_k' 或 'equal'；当前为 {weighting!r}")
    if weighting not in WEIGHTINGS:
        raise ToolInputError(f"weighting 必须是 'inv_k' 或 'equal'；当前为 {weighting!r}")
    lo, hi = _validate_window(window)
    if not isinstance(include_did, (bool, np.bool_)):
        raise ToolInputError("include_did 必须是布尔值 True/False")
    if not isinstance(include_volume, (bool, np.bool_)):
        raise ToolInputError("include_volume 必须是布尔值 True/False")
    include_did = bool(include_did)
    include_volume = bool(include_volume)
    if include_volume and hi < MIN_POST_DAYS_VOLUME - 1:
        raise ToolInputError(
            f"include_volume=True 需要事件后窗口 [0, hi] 至少有 {MIN_POST_DAYS_VOLUME} 个交易日（hi >= {MIN_POST_DAYS_VOLUME - 1}）；"
            f"当前 hi={hi}。请扩大 window 的 hi 或设 include_volume=False。"
        )

    events_path = _resolve_input_path(events_file, "events_file")
    matched_path = _resolve_input_path(matched_file, "matched_file")
    events_df = _read_csv_input(events_path, "events_file", REQUIRED_EVENTS_COLUMNS)
    matched_df = _read_csv_input(matched_path, "matched_file", REQUIRED_MATCHED_COLUMNS)
    _validate_pairing(events_df, matched_df)

    symbols = set(matched_df["symbol"].dropna().astype(str)) | set(
        matched_df["treated_symbol"].dropna().astype(str)
    )
    universe = sorted(symbols)
    if not universe:
        raise ToolInputError("matched_file 中没有有效 symbol，无法构造 universe")

    try:
        db_path = resolve_db_path()
    except Exception as exc:
        raise ToolInputError(f"找不到可用的 market.duckdb：{exc}") from exc

    data = _get_core_data(db_path, matched_path)
    day_counts = _get_exit_day_counts(db_path, matched_path, data)
    metrics = compute_exit_event_study_metrics(
        data, window=(lo, hi), weighting=weighting,
        include_did=include_did, include_volume=include_volume,
        day_counts=day_counts, n_events_file=int(len(events_df)), universe_size=int(len(universe)),
    )
    as_of = str(data["meta"]["data_end"])

    pair = data["pair"]
    is_t_pair = pair["is_treated"].to_numpy() == 1
    k_counts = {
        int(k): int(v) for k, v in pair.loc[is_t_pair, "k"].value_counts().sort_index().items()
    }
    n_control_symbols = int(pair.loc[~is_t_pair, "symbol"].nunique())
    n_industries = int(pair["industry"].nunique())
    lo_d = lo if lo <= -1 else -1
    n_events_file = int(len(events_df))
    n_matched_events = int(data["E"])
    unmatched = n_events_file - n_matched_events
    match_rate = (n_matched_events / n_events_file) if n_events_file > 0 else None
    ev_attr = data["ev_attr"]
    ev_dates = pd.to_datetime(ev_attr["event_date"])

    params: dict[str, Any] = {
        "events_file": _display_path(events_path),
        "matched_file": _display_path(matched_path),
        "event_type": "ST 摘帽（is_st true→false）",
        "event_definition": (
            "摘帽事件：对每只股票按 date 升序，is_st 由 true 变为 false 的首个交易日；事件资格：n_pre>=250、"
            "n_post>=60、事件日 tradable=true（t15 的 events_exit.csv）"
        ),
        "event_time_definition": (
            "τ=0 为摘帽事件日 T（停牌后复牌且首次 is_st=false 的可交易日，不是公告日）；"
            "τ=-1 为 T-1；T-1 停牌事实见 t_minus_1_fact"
        ),
        "window": [int(lo), int(hi)],
        "weighting": weighting,
        "include_did": include_did,
        "include_volume": include_volume,
        "pre_window": [int(PRE_WINDOW[0]), int(PRE_WINDOW[1])],
        "did_window": [int(lo_d), int(hi)] if include_did else None,
        "volume_window": [0, int(hi)] if include_volume else None,
        "return_definition": "日收益 = adj_close[t]/adj_close[t-1]-1；停牌日（tradable=false）收益记 0",
        "abnormal_return_definition": (
            "AR = treated 日收益 − 同事件匹配对照加权均值（inv_k：每个事件对照总权重=1；"
            "equal：每个匹配观测等权）；事件层等权平均得 ATT/CAR"
        ),
        "clustering": (
            "按 treated symbol 聚类；事件层 CR1 校正 G/(G-1)*(N-1)/(N-2)；"
            "DID CR1 校正 G/(G-1)*(N-1)/(N-K)，K=n_stock_fe+n_date_fe+回归元个数"
        ),
        "did_specification": (
            "y = 股票(symbol) FE + 日历日期 FE + β·Treat×Post；Post=1[τ≥0]；加权最小二乘；聚类 treated symbol；"
            "inv_k 时对照权重 1/k_valid，equal 时全 1"
        ),
        "did_note": (
            "当 window 的 lo=0 时没有 pre 期，DID 自动使用 τ=-1 作为基准日（did_window=[-1,hi]）；"
            "CAR 仍严格按请求的 window；did_window 见 params"
        ),
        "volume_definition": (
            "异常 log 成交量/换手 = log(volume 或 turnover / 该股事件前 [-60,-11] 可交易日基准均值)，基准至少 10 个有效日；"
            "在 [0, hi] 内取有效日均值、winsorize 1%/99%，要求至少 5 个有效日；turnover = amount/circulating_a_market_cap"
        ),
        "pre_trend_test": {
            "weighting": weighting,
            "pre_window": [int(PRE_WINDOW[0]), int(PRE_WINDOW[1])],
            "n_days": int(metrics["pre_wald_df"]),
            "normalized_wald_chi2": float(metrics["pre_wald_chi2"]),
            "normalized_wald_p": float(metrics["pre_wald_p"]),
            "normalized_wald_equal_chi2": float(metrics["pre_wald_equal_chi2"]),
            "normalized_wald_equal_p": float(metrics["pre_wald_equal_p"]),
            "raw_level_wald_chi2": float(metrics["pre_wald_raw_chi2"]),
            "raw_level_wald_p": float(metrics["pre_wald_raw_p"]),
            "raw_level_wald_equal_chi2": float(metrics["pre_wald_raw_equal_chi2"]),
            "raw_level_wald_equal_p": float(metrics["pre_wald_raw_equal_p"]),
            "ar_at_reference_day": float(metrics["ar_at_reference_day"]),
            "control_mean_return_T_minus_1": float(metrics["control_mean_return_T_minus_1"]),
            "near_window": [-10, -2],
            "near_event_mean_ar": float(metrics["near_pre_mean_ar"]),
            "reference_day_note": (
                "T-1 停牌：treated 收益按 0，对照 T-1 加权均值非 0，参考日 AR 使相对 τ=-1 的归一化 pre 系数整体偏移；"
                "raw_level_wald 检验原始 AR 水平，不依赖参考日"
            ),
        },
        "t_minus_1_fact": (
            f"本匹配样本 T-1 停牌 {int(metrics['n_events_t_minus_1_suspended'])}/{n_matched_events}、"
            f"T 日可交易 {int(metrics['n_events_t_tradable'])}/{n_matched_events}；"
            "T-1 停牌为事件定义/样本事实，由 TRD 矩阵核验"
        ),
        "sample_counts": {
            "events_file_rows": n_events_file,
            "eligible_events": n_events_file,
            "matched_events": n_matched_events,
            "matched_rows": int(len(pair)),
            "treated_rows": n_matched_events,
            "control_rows": int((~data["is_t"]).sum()),
            "treated_symbols": int(data["G"]),
            "control_symbols": n_control_symbols,
            "unique_symbols": int(len(universe)),
            "industries": n_industries,
            "event_dates": int(ev_dates.nunique()),
            "k_distribution": {str(k): int(v) for k, v in k_counts.items()},
            "unmatched_events": int(unmatched),
            "match_rate": float(match_rate) if match_rate is not None else None,
            "event_years": {str(int(y)): int((ev_attr["year"] == y).sum()) for y in sorted(set(ev_attr["year"].tolist()))},
            "event_date_range": [str(ev_dates.min().date()), str(ev_dates.max().date())],
        },
        "data_state": "真实",
        "is_simulated": False,
        "data_source": "market.duckdb（只读）",
        "engine": "e_analysis/scripts/did_estimate.py（按文件路径只读导入；复用 compute_event_study_metrics 与 did_estimate 核心；不改写 e_analysis）",
        "agent_note": (
            "agent=st_exit_study；摘帽事件研究（t16 产物 exit_results.json 的 7 字段/指标复现，同一 did_estimate 核心）；"
            "默认参数复现 t16 主结果；universe 使用 matched_exit.csv 主样本（不使用 matched_exit_st*）"
        ),
        "metrics_key_note": (
            "att_car_20 / att_car_20_se / t_stat / p_value / n_events / n_controls / n_symbols / n_obs "
            "对应当前请求 window 的估计；默认 window=(-1,20) 即 CAR[-1,+20]；att_car_{tag} 为窗口命名键；"
            "att_car_20_equal 为 equal 权重 ATT；pre_wald_* 为归一化/原始 AR 联合 Wald；"
            "event_day_* 为 T 日 AR/归一化系数；n_oneprice_limit_T / n_extreme_T_15 为 T 日价格事实"
        ),
        "as_of": as_of,
    }

    conclusion = _build_exit_conclusion(metrics, (lo, hi), weighting, include_did, include_volume)
    risk = _build_exit_risk(
        metrics, (lo, hi), weighting, include_did, include_volume,
        n_events_file, n_control_symbols, n_industries, k_counts,
    )

    payload = {
        "agent": "st_exit_study",
        "as_of": as_of,
        "universe": universe,
        "params": params,
        "metrics": metrics,
        "conclusion": conclusion,
        "risk": risk,
    }
    return to_json(payload)


# ---------------------------------------------------------------------------
# Public @tool
# ---------------------------------------------------------------------------
@tool
def st_exit_study(
    events_file: str = "e_analysis/data/events_exit.csv",
    matched_file: str = "e_analysis/data/matched_exit.csv",
    window: tuple[int, int] = (-1, 20),
    weighting: str = "inv_k",
    include_did: bool = True,
    include_volume: bool = True,
) -> str:
    """在 PSM 匹配样本上估计 ST 摘帽事件（事件日 T=停牌复牌且首个非 ST 可交易日）的匹配超额收益、双向 FE DID 与量能。

    Args:
        events_file: 摘帽事件表 CSV 路径（相对 Final_Project 根目录或绝对路径），默认 "e_analysis/data/events_exit.csv"；
            需含 event_id、symbol、event_date（可含 industry）列，且与 matched_file 的事件日/代码/行业一致。
        matched_file: PSM 匹配样本 CSV 路径（相对 Final_Project 根目录或绝对路径），默认 "e_analysis/data/matched_exit.csv"；
            需含 event_id、event_date、year、industry、treated_symbol、symbol、is_treated、n_controls_in_set 列。
        window: 事件时间窗口 (lo, hi)（交易日相对事件日 T；默认 (-1, 20)）；要求 -60 <= lo <= 0 <= hi <= 60 且 lo <= hi。
        weighting: 匹配对照权重口径，"inv_k"（每个事件对照总权重=1；默认）或 "equal"（每个匹配观测等权）。
        include_did: 是否计算股票 FE + 日历日期 FE 的双向固定效应 DID（post=τ≥0；默认 True）。
        include_volume: 是否计算异常 log 成交量/换手（事件后 [0, hi]；默认 True，要求 hi >= 4）。
    Returns:
        JSON 字符串，7 字段 agent/as_of/universe/params/metrics/conclusion/risk：
        agent="st_exit_study"；as_of 为数据最大日期（默认 "2026-12-11"）；universe 为 matched_exit.csv 的
        唯一 symbol 排序列表（list[str]）；metrics 为有限数值字典（默认参数复现 e_analysis/results/exit_results.json 的
        ATT CAR[-1,+20]=+0.056717167、DID=+0.005390281/日等全部指标）；conclusion 说明匹配样本内效应；
        risk 为非空字符串列表（含摘帽非随机、T-1 全停牌、参考日/预趋势、极端事件敏感、对照复用、匹配率等）。
        失败返回 {"error": "可读中文原因"}。
    """
    global LAST_ELAPSED_SECONDS
    t0 = time.perf_counter()
    try:
        out = _st_exit_study_impl(
            events_file=events_file, matched_file=matched_file, window=window,
            weighting=weighting, include_did=include_did, include_volume=include_volume,
        )
    except ToolInputError as exc:
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return error_json(str(exc))
    except Exception as exc:  # never raise raw exceptions from the tool
        LAST_ELAPSED_SECONDS = time.perf_counter() - t0
        return error_json(f"st_exit_study 运行失败：{type(exc).__name__}: {exc}")
    LAST_ELAPSED_SECONDS = time.perf_counter() - t0
    return out


__all__ = [
    "st_event_study",
    "st_exit_study",
    "compute_event_study_metrics",
    "compute_exit_event_study_metrics",
    "clear_data_cache",
]
