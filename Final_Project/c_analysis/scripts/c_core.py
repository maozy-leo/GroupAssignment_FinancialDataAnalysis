#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""C 选题分析核心（量化策略与机器学习）。

结构与 E 选题的 `e_analysis/scripts/*.py` 类似：本模块负责“可复算的计算”，
`agents/analysis_agents_c.py` 负责把它们包装成 @tool 和 7 字段 JSON。

核心函数：
  - compute_baseline(...)          -> 7 字段 payload
  - compute_ma_backtest(...)       -> (7 字段 payload, 明细 detail)
  - compute_ml_predict(...)        -> (7 字段 payload, 明细 detail)

数据：
  - 默认 510050.SH（50ETF），读取 data/price_510050.csv（由 data/etf_510050_daily.csv 清洗得到）。
  - 也可显式传入 csv_path 读取其他 CSV；若标的在本地无数据，再回退读取 DuckDB 的 prices 表。
"""
from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = PROJECT_ROOT / "figures"

DEFAULT_SYMBOL = "510050.SH"
DEFAULT_FAST = 20
DEFAULT_SLOW = 120
DEFAULT_HORIZON = 5
DEFAULT_MIN_TRAIN = 250
DEFAULT_SPLITS = 5

DEFAULT_LOCAL_CSV = DATA_DIR / "price_510050.csv"
RAW_LOCAL_CSV = DATA_DIR / "etf_510050_daily.csv"
TRADING_DAYS = 252
REQUIRED_KEYS = {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"}
ML_FEATURES = ["ret_1", "ret_5", "ret_20", "vol_20", "ma_dev_20", "vol_ratio_20"]


class ToolInputError(ValueError):
    """参数或数据不满足要求；对外统一返回 {"error": "..."}。"""


# ---------------------------------------------------------------------------
# JSON / 契约校验
# ---------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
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
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def to_json(obj: Any) -> str:
    return json.dumps(json_safe(obj), ensure_ascii=False, allow_nan=False)


def error_json(message: Any) -> str:
    return to_json({"error": str(message)})


def validate_analysis_output(obj: dict) -> tuple[bool, list[str]]:
    """与作业模板同口径的 7 字段校验（只检查结构/有限值，不改写数值）。"""
    problems: list[str] = []
    missing = REQUIRED_KEYS - set(obj)
    if missing:
        problems.append(f"缺少字段: {sorted(missing)}")
    for key in ("agent", "as_of", "conclusion"):
        if key in obj and not isinstance(obj[key], str):
            problems.append(f"{key} 应为字符串")
    if "universe" in obj and not isinstance(obj["universe"], list):
        problems.append("universe 应为列表")
    if "risk" in obj and (not isinstance(obj["risk"], list) or not obj["risk"]):
        problems.append("risk 应为非空列表")
    metrics = obj.get("metrics", {})
    if not isinstance(metrics, dict) or not metrics:
        problems.append("metrics 应为非空字典")
    else:
        for key, value in metrics.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and not math.isfinite(value)
            ):
                problems.append(f"metrics.{key} 为 NaN/inf")
    return (len(problems) == 0, problems)


def finalize(payload: dict) -> str:
    safe = json_safe(payload)
    ok, problems = validate_analysis_output(safe)
    if not ok:
        raise ToolInputError("内部契约校验失败：" + "；".join(problems))
    return to_json(safe)


# ---------------------------------------------------------------------------
# 参数 / 路径 / 数据读取
# ---------------------------------------------------------------------------
def _resolve_db_path() -> Path:
    env = os.environ.get("MARKET_DB")
    if env:
        path = Path(env).expanduser()
        if path.exists():
            return path
        raise FileNotFoundError(f"环境变量 MARKET_DB 指向的数据库不存在：{path}")

    bases = [
        PROJECT_ROOT,
        PROJECT_ROOT.parent,
        PROJECT_ROOT.parent.parent,
        Path.cwd(),
        Path.cwd().parent,
    ]
    candidates: list[Path] = []
    for base in bases:
        candidates.extend(
            [
                base / "database" / "market.duckdb",
                base / "market.duckdb",
                base / "database" / "group_finance.duckdb",
                base / "group_finance.duckdb",
                base / "Final_Project" / "database" / "market.duckdb",
                base / "Final_Project" / "market.duckdb",
            ]
        )
    seen: set[str] = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.exists():
            return path
    raise FileNotFoundError(
        "找不到数据库（market.duckdb / group_finance.duckdb）。"
        f"已尝试 MARKET_DB 与 {PROJECT_ROOT}、其上级目录及 Final_Project 子目录；"
        "非 50ETF 标的请设置 MARKET_DB 或使用 csv_path。"
    )


_SYMBOL_RE = re.compile(r"^\d{6}\.(SH|SZ|BJ)$")


def _symbol_arg(symbol: Any) -> str:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ToolInputError("symbol 不能为空，例如 510050.SH 或 600519.SH")
    value = symbol.strip().upper()
    if not _SYMBOL_RE.match(value):
        raise ToolInputError("symbol 格式应为 6 位数字 + .SH/.SZ/.BJ，例如 510050.SH")
    return value


def _date_arg(value: Any, label: str) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        if isinstance(value, (pd.Timestamp, datetime, date)):
            ts = pd.Timestamp(value)
        elif isinstance(value, str):
            if not value.strip():
                raise ValueError("空字符串")
            ts = pd.Timestamp(value.strip())
        else:
            raise ValueError("类型不支持")
    except Exception as exc:
        raise ToolInputError(f"{label} 日期格式非法：{value!r}，应为 YYYY-MM-DD") from exc
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _int_arg(value: Any, label: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ToolInputError(f"{label} 必须是整数")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("not integer")
        result = int(value)
    except Exception as exc:
        raise ToolInputError(f"{label} 必须是整数，实际为 {value!r}") from exc
    if result < minimum or result > maximum:
        raise ToolInputError(f"{label} 应在 {minimum}~{maximum} 之间，实际为 {result}")
    return result


def _float_arg(value: Any, label: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ToolInputError(f"{label} 必须是数值")
    try:
        result = float(value)
    except Exception as exc:
        raise ToolInputError(f"{label} 必须是数值，实际为 {value!r}") from exc
    if not math.isfinite(result) or result < minimum or result > maximum:
        raise ToolInputError(f"{label} 应在 {minimum}~{maximum} 之间，实际为 {result}")
    return result


def _resolve_csv_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    for base in (PROJECT_ROOT, Path.cwd()):
        candidate = base / path
        if candidate.exists():
            return candidate
    return Path.cwd() / path


_COLUMN_ALIASES: dict[str, set[str]] = {
    "date": {"date", "日期", "时间", "trade_date", "datetime", "day"},
    "open": {"open", "开盘", "开盘价"},
    "high": {"high", "最高", "最高价"},
    "low": {"low", "最低", "最低价"},
    "close": {"close", "收盘", "收盘价"},
    "adj_close": {
        "adj_close", "adjclose", "复权收盘", "复权收盘价",
        "前复权收盘", "前复权收盘价", "后复权收盘", "后复权收盘价",
    },
    "volume": {"volume", "vol", "成交量"},
    "amount": {"amount", "成交额"},
    "symbol": {"symbol", "代码", "股票代码", "证券代码"},
    "tradable": {"tradable", "可交易"},
}


def map_csv_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized: dict[str, str] = {}
    for target, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            normalized[alias.strip().lower().replace(" ", "")] = target
    mapping: dict[str, str] = {}
    for column in df.columns:
        target = normalized.get(str(column).strip().lower().replace(" ", ""))
        if target is not None and target not in mapping.values():
            mapping[column] = target
    return df.rename(columns=mapping)


def _bool_series(series: pd.Series, default: bool = True) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(default)
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "是", "t"}
    ).where(series.notna(), default)


def _read_csv_series(csv_path: Path, symbol: str, start, end) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise ToolInputError(f"CSV 文件不存在：{path}")

    frame = None
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except Exception as exc:
            raise ToolInputError(f"读取 CSV 失败：{path}：{type(exc).__name__}: {exc}") from exc
    if frame is None:
        raise ToolInputError(f"读取 CSV 失败（编码无法识别）：{path}：{last_error}")

    frame = map_csv_columns(frame)
    if "date" not in frame.columns:
        raise ToolInputError(f"CSV 缺少日期列（date/日期）：{path}")
    if "adj_close" not in frame.columns and "close" not in frame.columns:
        raise ToolInputError(f"CSV 缺少收盘价列（close/收盘 或 adj_close）：{path}")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame[frame["date"].notna()].copy()

    if "symbol" in frame.columns:
        symbols = frame["symbol"].astype(str).str.strip().str.upper()
        if (symbols == str(symbol)).any():
            frame = frame[symbols == str(symbol)].copy()
        elif symbols.notna().any() and (symbols != "").any():
            raise ToolInputError(f"CSV 中没有 symbol={symbol} 的记录：{path}")
        else:
            frame["symbol"] = str(symbol)
    else:
        frame["symbol"] = str(symbol)

    if "adj_close" in frame.columns:
        frame["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce")
    else:
        frame["adj_close"] = pd.to_numeric(frame["close"], errors="coerce")
    if "close" not in frame.columns:
        frame["close"] = frame["adj_close"]
    else:
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if "volume" not in frame.columns:
        frame["volume"] = 0.0
    else:
        frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
    if "tradable" not in frame.columns:
        frame["tradable"] = True
    else:
        frame["tradable"] = _bool_series(frame["tradable"], default=True)

    if start is not None:
        frame = frame[frame["date"] >= start]
    if end is not None:
        frame = frame[frame["date"] <= end]
    frame = frame[frame["symbol"] == str(symbol)]
    if frame.empty:
        raise ToolInputError(f"CSV 中没有 {symbol} 在指定区间的记录：{path}")

    return frame[["date", "symbol", "close", "adj_close", "volume", "tradable"]]


def _load_db_series(symbol: str, start, end) -> tuple[pd.DataFrame, str]:
    db_path = _resolve_db_path()
    try:
        con = duckdb.connect(str(db_path), read_only=True)
    except Exception as exc:
        raise ToolInputError(f"无法以只读方式打开数据库：{db_path}：{exc}") from exc
    try:
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        if "prices" not in tables:
            raise ToolInputError(f"数据库缺少 prices 表：{db_path}")
        total = con.execute(
            "SELECT COUNT(*) FROM prices WHERE symbol = ?", [symbol]
        ).fetchone()[0]
        sql = "SELECT date, symbol, close, adj_close, volume, tradable FROM prices WHERE symbol = ?"
        params: list[Any] = [symbol]
        if start is not None:
            sql += " AND date >= ?"
            params.append(start.date())
        if end is not None:
            sql += " AND date <= ?"
            params.append(end.date())
        sql += " ORDER BY date"
        frame = con.execute(sql, params).df()
    except ToolInputError:
        raise
    except Exception as exc:
        raise ToolInputError(f"读取数据库失败：{db_path}：{type(exc).__name__}: {exc}") from exc
    finally:
        try:
            con.close()
        except Exception:
            pass
    if frame.empty:
        if int(total) == 0:
            raise ToolInputError(
                f"数据库中没有标的 {symbol}；数据库：{db_path}"
            )
        raise ToolInputError(f"标的 {symbol} 在指定区间没有行情；数据库：{db_path}")
    return frame, f"{db_path}::prices"


def _load_prices(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    csv_path: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    sym = _symbol_arg(symbol)
    start_ts = _date_arg(start, "start")
    end_ts = _date_arg(end, "end")
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ToolInputError("start 不能晚于 end；例如 2024-01-01 ~ 2026-10-26")

    local_state = "真实（课程真实数据快照；50ETF 前复权日线，2024-01-02~2026-10-26）"
    if csv_path:
        resolved = _resolve_csv_path(csv_path)
        frame = _read_csv_series(resolved, sym, start_ts, end_ts)
        source = str(resolved)
        if resolved.resolve() in {DEFAULT_LOCAL_CSV.resolve(), RAW_LOCAL_CSV.resolve()}:
            data_state = local_state
        else:
            data_state = "本地CSV（来源/真实模拟状态需在报告中确认）"
    elif sym == DEFAULT_SYMBOL and DEFAULT_LOCAL_CSV.exists():
        frame = _read_csv_series(DEFAULT_LOCAL_CSV, sym, start_ts, end_ts)
        source = str(DEFAULT_LOCAL_CSV)
        data_state = local_state
    elif sym == DEFAULT_SYMBOL and RAW_LOCAL_CSV.exists():
        frame = _read_csv_series(RAW_LOCAL_CSV, sym, start_ts, end_ts)
        source = str(RAW_LOCAL_CSV)
        data_state = local_state
    else:
        frame, source = _load_db_series(sym, start_ts, end_ts)
        data_state = "真实（本地 DuckDB 缓存）"

    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["symbol"] = sym
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame["adj_close"] = pd.to_numeric(frame["adj_close"], errors="coerce")
    if frame["adj_close"].isna().any():
        n_null = int(frame["adj_close"].isna().sum())
        raise ToolInputError(f"{sym} 在指定区间有 {n_null} 条 adj_close 空值，无法计算")
    if (frame["adj_close"] <= 0).any():
        raise ToolInputError(f"{sym} 存在非正的前复权收盘价，无法计算")
    if "volume" not in frame.columns:
        frame["volume"] = 0.0
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
    if "tradable" not in frame.columns:
        frame["tradable"] = True
    frame["tradable"] = _bool_series(frame["tradable"], default=True)
    if len(frame) < 2:
        raise ToolInputError(f"{sym} 在指定区间只有 {len(frame)} 个交易日，数据不足")
    return frame, source, data_state


def load_price_frame(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    csv_path: str | None = None,
) -> pd.DataFrame:
    """公开数据读取入口（供校验/绘图脚本使用）。"""
    frame, _, _ = _load_prices(symbol, start, end, csv_path)
    return frame


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------
def annual_vol(returns: Any) -> float | None:
    arr = np.asarray(returns, dtype=float)
    if len(arr) < 2:
        return None
    return float(np.std(arr, ddof=1) * math.sqrt(TRADING_DAYS))


def max_drawdown(returns: Any) -> float:
    arr = np.asarray(returns, dtype=float)
    if len(arr) == 0:
        return 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + arr)])
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))


def cagr(returns: Any) -> float | None:
    arr = np.asarray(returns, dtype=float)
    if len(arr) == 0:
        return None
    ending = float(np.prod(1.0 + arr))
    if ending <= 0:
        return None
    return float(ending ** (TRADING_DAYS / len(arr)) - 1.0)


def sharpe_ratio(returns: Any, risk_free: float) -> float | None:
    arr = np.asarray(returns, dtype=float)
    if len(arr) < 2:
        return None
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return None
    excess = arr - risk_free / TRADING_DAYS
    return float(np.mean(excess) / std * math.sqrt(TRADING_DAYS))


def perf(returns: Any, risk_free: float) -> dict:
    arr = np.asarray(returns, dtype=float)
    total = float(np.prod(1.0 + arr) - 1.0) if len(arr) else 0.0
    result_cagr = cagr(arr)
    vol = annual_vol(arr)
    sharpe = sharpe_ratio(arr, risk_free)
    mdd = max_drawdown(arr)
    calmar = None
    if result_cagr is not None and mdd < -1e-15:
        calmar = float(result_cagr / abs(mdd))
    return {
        "total_return": total,
        "cagr": result_cagr,
        "ann_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "n_days": int(len(arr)),
    }


def pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}%}"
    except Exception:
        return "N/A"


def num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "N/A"


# ---------------------------------------------------------------------------
# 基线
# ---------------------------------------------------------------------------
def compute_baseline(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    csv_path: str | None = None,
) -> dict:
    frame, source, data_state = _load_prices(symbol, start, end, csv_path)
    sym = str(frame["symbol"].iloc[0])
    returns = frame["adj_close"].pct_change().fillna(0.0)
    returns = returns.where(frame["tradable"].astype(bool), 0.0).to_numpy(float)
    cumulative = float(frame["adj_close"].iloc[-1] / frame["adj_close"].iloc[0] - 1.0)
    ann_vol = annual_vol(returns)
    mdd = max_drawdown(returns)
    actual_start = frame["date"].iloc[0].strftime("%Y-%m-%d")
    actual_end = frame["date"].iloc[-1].strftime("%Y-%m-%d")
    conclusion = (
        f"{sym} 在 {actual_start}~{actual_end} 共 {len(frame)} 个交易日："
        f"区间累计收益 {pct(cumulative)}，年化波动 {pct(ann_vol)}，"
        f"最大回撤 {pct(mdd)}。"
    )
    return {
        "topic": "C",
        "agent": "baseline_market",
        "as_of": actual_end,
        "universe": [sym],
        "params": {
            "symbol": sym,
            "start": actual_start,
            "end": actual_end,
            "data_source": source,
            "data_state": data_state,
            "return_definition": "adj_close 日收益；停牌日收益按 0；年化按 252 个交易日",
        },
        "metrics": {
            "cum_return": cumulative,
            "ann_vol": ann_vol,
            "max_drawdown": mdd,
            "n_days": int(len(frame)),
        },
        "conclusion": conclusion,
        "risk": [
            "历史区间表现不代表未来收益。",
            f"样本区间为 {actual_start}~{actual_end}（{len(frame)} 个交易日），单一标的结论不能外推。",
            "停牌日收益按 0 处理；未剔除极端值，也未做交易成本调整。",
            "若使用自行传入的 CSV，其真实/模拟状态需在报告中另行确认。",
        ],
    }


# ---------------------------------------------------------------------------
# 双均线回测
# ---------------------------------------------------------------------------
def compute_ma_backtest(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    fast: int = DEFAULT_FAST,
    slow: int = DEFAULT_SLOW,
    commission: float = 0.0003,
    stamp_duty: float = 0.001,
    slippage: float = 0.0002,
    risk_free: float = 0.02,
    is_ratio: float = 0.7,
    csv_path: str | None = None,
) -> tuple[dict, dict]:
    fast_i = _int_arg(fast, "fast", 2, 500)
    slow_i = _int_arg(slow, "slow", 3, 1000)
    if slow_i <= fast_i:
        raise ToolInputError(f"slow 必须大于 fast；当前 fast={fast_i}, slow={slow_i}")
    commission_f = _float_arg(commission, "commission", 0.0, 0.05)
    stamp_f = _float_arg(stamp_duty, "stamp_duty", 0.0, 0.05)
    slippage_f = _float_arg(slippage, "slippage", 0.0, 0.05)
    risk_free_f = _float_arg(risk_free, "risk_free", 0.0, 0.2)
    ratio = _float_arg(is_ratio, "is_ratio", 0.1, 0.9)

    frame, source, data_state = _load_prices(symbol, start, end, csv_path)
    sym = str(frame["symbol"].iloc[0])
    if len(frame) <= slow_i + 30:
        raise ToolInputError(
            f"{sym} 在区间内仅 {len(frame)} 个交易日；"
            f"慢线 {slow_i} 天预热后样本不足（至少需要 {slow_i + 31} 个交易日）"
        )

    close = frame["adj_close"].astype(float)
    tradable = frame["tradable"].astype(bool).to_numpy()
    returns = close.pct_change().fillna(0.0)
    returns = returns.where(frame["tradable"].astype(bool), 0.0).to_numpy(float)

    ma_fast = close.rolling(fast_i).mean().to_numpy(float)
    ma_slow = close.rolling(slow_i).mean().to_numpy(float)
    signal = (ma_fast > ma_slow).astype(float)
    signal[~np.isfinite(ma_slow)] = 0.0

    # t 日用 t-1 收盘的信号（shift(1)）；停牌日不能调仓，沿用前一日仓位。
    position = np.zeros_like(signal, dtype=float)
    position[1:] = signal[:-1]
    for i in range(len(position)):
        if not tradable[i]:
            position[i] = position[i - 1] if i > 0 else 0.0

    delta = np.diff(position, prepend=0.0)
    buy_cost = commission_f + slippage_f
    sell_cost = commission_f + stamp_f + slippage_f
    cost = delta.clip(min=0.0) * buy_cost + (-delta).clip(min=0.0) * sell_cost
    strategy_returns = position * returns - cost

    start_index = slow_i  # 慢线预热完成后的第一天
    if len(frame) <= start_index + 60:
        raise ToolInputError(
            f"{sym} 预热后只剩 {max(len(frame) - start_index, 0)} 个交易日，"
            "不足以做 70/30 的样本内外切分"
        )
    active_returns = strategy_returns[start_index:]
    active_position = position[start_index:]
    active_delta = delta[start_index:]
    if np.abs(active_position).sum() == 0:
        raise ToolInputError(
            f"{sym} 在该区间的 {fast_i}/{slow_i} 双均线没有产生任何持仓，"
            "请调整标的/区间/参数"
        )

    result_perf = perf(active_returns, risk_free_f)
    buy_hold_perf = perf(returns[start_index:], risk_free_f)

    n_active = len(active_returns)
    n_is = int(round(n_active * ratio))
    if n_is < 20 or n_active - n_is < 20:
        raise ToolInputError(
            f"样本内 {n_active} 个交易日，无法按 {ratio:.0%} 切分（每段至少 20 天）"
        )
    is_perf = perf(active_returns[:n_is], risk_free_f)
    oos_perf = perf(active_returns[n_is:], risk_free_f)

    sharpe_decay = None
    if is_perf["sharpe"] is not None and oos_perf["sharpe"] is not None:
        sharpe_decay = float(oos_perf["sharpe"] - is_perf["sharpe"])
    excess_cagr = None
    if result_perf["cagr"] is not None and buy_hold_perf["cagr"] is not None:
        excess_cagr = float(result_perf["cagr"] - buy_hold_perf["cagr"])

    overfit_flag = (
        is_perf["sharpe"] is not None
        and oos_perf["sharpe"] is not None
        and is_perf["sharpe"] > 0
        and (oos_perf["sharpe"] < 0 or oos_perf["sharpe"] < 0.5 * is_perf["sharpe"])
    )
    if result_perf["sharpe"] is None:
        verdict = "全样本 Sharpe 无法计算（波动为 0 或样本不足）。"
    elif overfit_flag:
        verdict = (
            "样本外 Sharpe 相对样本内明显下降，提示存在过拟合/不稳健，"
            "不能只凭全样本结果下结论。"
        )
        if result_perf["sharpe"] <= 0:
            verdict += "全样本 Sharpe 也不高于 0，策略没有明显优势。"
    elif result_perf["sharpe"] <= 0:
        verdict = (
            "全样本 Sharpe 不高于 0，策略没有明显优势；"
            "且样本内 Sharpe 未显示正向优势，无法支持策略有效的结论。"
        )
    else:
        verdict = (
            "样本内外 Sharpe 差异相对有限，未发现明显过拟合；"
            "但只有单一参数/单一标的，仍需更多稳健性检验。"
        )

    actual_start = frame["date"].iloc[0].strftime("%Y-%m-%d")
    actual_end = frame["date"].iloc[-1].strftime("%Y-%m-%d")
    conclusion = (
        f"{sym} 在 {actual_start}~{actual_end} 的 {fast_i}/{slow_i} 双均线策略"
        f"（{result_perf['n_days']} 个有效交易日，已扣佣金/印花税/滑点）"
        f"全样本 CAGR {pct(result_perf['cagr'])}、年化波动 {pct(result_perf['ann_vol'])}、"
        f"Sharpe {num(result_perf['sharpe'])}、最大回撤 {pct(result_perf['max_drawdown'])}、"
        f"Calmar {num(result_perf['calmar'])}；"
        f"样本内 Sharpe {num(is_perf['sharpe'])} → 样本外 Sharpe "
        f"{num(oos_perf['sharpe'])}（变化 {num(sharpe_decay)}）。"
        f"同期买入持有 CAGR {pct(buy_hold_perf['cagr'])}、"
        f"Sharpe {num(buy_hold_perf['sharpe'])}。{verdict}"
    )

    payload = {
        "topic": "C",
        "agent": "ma_backtest",
        "as_of": actual_end,
        "universe": [sym],
        "params": {
            "symbol": sym,
            "start": actual_start,
            "end": actual_end,
            "fast": fast_i,
            "slow": slow_i,
            "commission": commission_f,
            "stamp_duty": stamp_f,
            "slippage": slippage_f,
            "risk_free": risk_free_f,
            "is_ratio": ratio,
            "warmup_days": slow_i,
            "trade_timing": "t-1 收盘产生信号，t 日按该信号持有；调仓成本计入 t 日",
            "data_source": source,
            "data_state": data_state,
        },
        "metrics": {
            "cagr": result_perf["cagr"],
            "ann_vol": result_perf["ann_vol"],
            "sharpe": result_perf["sharpe"],
            "max_drawdown": result_perf["max_drawdown"],
            "calmar": result_perf["calmar"],
            "total_return": result_perf["total_return"],
            "n_days": result_perf["n_days"],
            "n_trades": int(np.sum(np.abs(active_delta) > 1e-12)),
            "turnover_total": float(np.abs(active_delta).sum()),
            "turnover_annual": float(np.abs(active_delta).sum() * TRADING_DAYS / n_active),
            "exposure": float(np.mean(active_position)),
            "cost_total": float(np.sum(cost[start_index:])),
            "is_cagr": is_perf["cagr"],
            "is_sharpe": is_perf["sharpe"],
            "is_max_drawdown": is_perf["max_drawdown"],
            "is_days": is_perf["n_days"],
            "oos_cagr": oos_perf["cagr"],
            "oos_sharpe": oos_perf["sharpe"],
            "oos_max_drawdown": oos_perf["max_drawdown"],
            "oos_days": oos_perf["n_days"],
            "sharpe_decay": sharpe_decay,
            "buy_hold_cagr": buy_hold_perf["cagr"],
            "buy_hold_sharpe": buy_hold_perf["sharpe"],
            "buy_hold_max_drawdown": buy_hold_perf["max_drawdown"],
            "excess_cagr": excess_cagr,
        },
        "conclusion": conclusion,
        "risk": [
            f"仅单一标的 {sym}、单一参数 {fast_i}/{slow_i}；"
            f"该参数是题目示例固定值，未经样本内优化，换标的或参数可能改变结论。",
            f"样本外仅 {oos_perf['n_days']} 个交易日（样本内 {is_perf['n_days']} 天）；"
            "时间切分只能检验稳定性，不能替代严格的参数选择与多重检验。",
            f"交易成本按固定费率近似（佣金 {commission_f:.4%}、卖出印花税 {stamp_f:.4%}、"
            f"滑点 {slippage_f:.4%}），未考虑冲击成本、涨跌停、最小交易单位和流动性。",
            f"停牌日按 0 收益且不调仓处理；慢线预热期 {slow_i} 天按空仓处理，"
            "指标从预热完成后起算。",
            "历史表现不代表未来；策略未在独立未来样本上验证。",
        ],
    }

    # ---------------- 明细（供 results/figures 使用） ----------------
    active_dates = frame["date"].iloc[start_index:].reset_index(drop=True)
    active_close = frame["adj_close"].iloc[start_index:].reset_index(drop=True)
    equity = np.cumprod(1.0 + active_returns)
    buy_hold_equity = np.cumprod(1.0 + returns[start_index:])
    equity_full = np.concatenate([[1.0], equity])
    drawdown_full = equity_full / np.maximum.accumulate(equity_full) - 1.0
    segment = ["IS"] * n_is + ["OOS"] * (n_active - n_is)

    equity_frame = pd.DataFrame(
        {
            "date": active_dates,
            "close": active_close.to_numpy(float),
            "position": active_position,
            "strategy_return": active_returns,
            "cost": cost[start_index:],
            "equity": equity,
            "buy_hold_equity": buy_hold_equity,
            "drawdown": drawdown_full[1:],
            "segment": segment,
        }
    )
    trade_mask = np.abs(active_delta) > 1e-12
    trade_frame = pd.DataFrame(
        {
            "date": active_dates[trade_mask],
            "close": active_close.to_numpy(float)[trade_mask],
            "position": active_position[trade_mask],
            "delta": active_delta[trade_mask],
            "cost": cost[start_index:][trade_mask],
        }
    )
    is_oos_frame = pd.DataFrame(
        [
            {"period": "IS", **is_perf},
            {"period": "OOS", **oos_perf},
        ]
    )
    detail = {
        "equity_frame": equity_frame,
        "trade_frame": trade_frame,
        "is_oos_frame": is_oos_frame,
        "split_date": active_dates.iloc[n_is] if n_is < n_active else None,
        "active_start": actual_start,
        "active_end": actual_end,
    }
    return payload, detail


# ---------------------------------------------------------------------------
# ML 预测
# ---------------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 80,
) -> np.ndarray:
    """L2 逻辑回归（IRLS / Newton），只用 numpy，确定性可复算。"""
    n, p = x.shape
    design = np.column_stack([np.ones(n, dtype=float), x.astype(float)])
    weights = np.zeros(p + 1, dtype=float)
    penalty = np.ones(p + 1, dtype=float)
    penalty[0] = 0.0
    for _ in range(max_iter):
        z = design @ weights
        prob = sigmoid(z)
        w_diag = np.clip(prob * (1.0 - prob), 1e-9, None)
        gradient = design.T @ (prob - y) + l2 * penalty * weights
        hessian = design.T @ (design * w_diag[:, None]) + l2 * np.diag(penalty)
        hessian = hessian + 1e-8 * np.eye(p + 1)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        weights -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return weights


def predict_proba(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(x), dtype=float), x.astype(float)])
    return sigmoid(design @ weights)


def auc_score(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float(
        (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def f1_score(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> float:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 0.0


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    return float(np.mean(y == pred)) if len(y) else 0.0


def compute_ml_predict(
    symbol: str = DEFAULT_SYMBOL,
    start: str | None = None,
    end: str | None = None,
    horizon: int = DEFAULT_HORIZON,
    min_train: int = DEFAULT_MIN_TRAIN,
    n_splits: int = DEFAULT_SPLITS,
    l2: float = 1.0,
    csv_path: str | None = None,
) -> tuple[dict, dict]:
    horizon_i = _int_arg(horizon, "horizon", 1, 30)
    min_train_i = _int_arg(min_train, "min_train", 60, 5000)
    splits_i = _int_arg(n_splits, "n_splits", 2, 10)
    l2_f = _float_arg(l2, "l2", 0.0, 100.0)

    frame, source, data_state = _load_prices(symbol, start, end, csv_path)
    sym = str(frame["symbol"].iloc[0])
    close = frame["adj_close"].astype(float)
    daily_return = close.pct_change()
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    volume = volume.replace(0.0, np.nan)

    features = pd.DataFrame(
        {
            "ret_1": daily_return,
            "ret_5": close.pct_change(5),
            "ret_20": close.pct_change(20),
            "vol_20": daily_return.rolling(20).std(),
            "ma_dev_20": close / close.rolling(20).mean() - 1.0,
            "vol_ratio_20": volume / volume.rolling(20).mean(),
        },
        index=frame.index,
    )
    features["date"] = frame["date"].to_numpy()
    features["tradable"] = frame["tradable"].astype(bool).to_numpy()
    forward_return = close.shift(-horizon_i) / close - 1.0
    features["y"] = (forward_return > 0).astype(float)
    features.loc[forward_return.isna(), "y"] = np.nan

    data = features.dropna(subset=ML_FEATURES + ["y"]).copy()
    data = data[data["tradable"].astype(bool)].copy()
    data = data.reset_index(drop=True)
    if len(data) <= min_train_i + horizon_i + 10:
        raise ToolInputError(
            f"{sym} 在区间内可用于建模的样本仅 {len(data)} 条；"
            f"要求大于 min_train({min_train_i}) + horizon({horizon_i}) + 10"
        )
    n_samples = len(data)
    block = (n_samples - min_train_i - horizon_i) // splits_i
    if block < 10:
        raise ToolInputError(
            f"时序 CV 每折测试样本只有 {block} 条（要求至少 10）；"
            "请缩短 min_train、减少 n_splits 或扩大样本区间"
        )

    x_all = data[ML_FEATURES].to_numpy(dtype=float)
    y_all = data["y"].to_numpy(dtype=int)

    aucs: list[float] = []
    f1s: list[float] = []
    accuracies: list[float] = []
    skipped = 0
    fold_records: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []

    for k in range(splits_i):
        train_end = min_train_i + k * block
        test_start = train_end + horizon_i
        test_end = min(n_samples, test_start + block)
        if train_end >= n_samples or test_start >= n_samples:
            break
        if test_end - test_start < 10:
            break

        x_train, y_train = x_all[:train_end], y_all[:train_end]
        x_test, y_test = x_all[test_start:test_end], y_all[test_start:test_end]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            skipped += 1
            continue

        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        x_train_s = (x_train - mean) / std
        x_test_s = (x_test - mean) / std

        weights = fit_logistic(x_train_s, y_train, l2=l2_f)
        probability = predict_proba(x_test_s, weights)
        auc = auc_score(y_test, probability)
        if auc is None:
            skipped += 1
            continue
        pred = (probability >= 0.5).astype(int)
        fold_auc = auc
        fold_f1 = f1_score(y_test, probability)
        fold_acc = accuracy_score(y_test, pred)
        aucs.append(fold_auc)
        f1s.append(fold_f1)
        accuracies.append(fold_acc)
        fold_records.append(
            {
                "fold": k + 1,
                "train_end_index": int(train_end - 1),
                "test_start_index": int(test_start),
                "test_end_index": int(test_end - 1),
                "train_end_date": data["date"].iloc[train_end - 1],
                "test_start_date": data["date"].iloc[test_start],
                "test_end_date": data["date"].iloc[test_end - 1],
                "n_train": int(train_end),
                "n_test": int(test_end - test_start),
                "auc": fold_auc,
                "f1": fold_f1,
                "accuracy": fold_acc,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "fold": k + 1,
                    "date": data["date"].iloc[test_start:test_end].reset_index(drop=True),
                    "y_true": y_test,
                    "proba_up": probability,
                }
            )
        )

    if not aucs:
        raise ToolInputError(
            "无法完成时序交叉验证：各折标签只有单一类别或测试样本不足，"
            "请扩大样本区间/调整 horizon 或 min_train"
        )

    auc_mean = float(np.mean(aucs))
    auc_std = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
    f1_mean = float(np.mean(f1s))
    f1_std = float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0
    accuracy_mean = float(np.mean(accuracies))

    base_rate = float(np.mean(y_all))
    baseline_accuracy = float(max(base_rate, 1.0 - base_rate))
    baseline_f1 = float(2.0 * base_rate / (1.0 + base_rate))
    latest_date = None
    latest_proba = None
    latest_pool = features.dropna(subset=ML_FEATURES).copy()
    latest_pool = latest_pool[latest_pool["tradable"].astype(bool)]
    if len(latest_pool) > 0:
        latest = latest_pool.iloc[-1]
        latest_date = pd.Timestamp(latest["date"]).strftime("%Y-%m-%d")
        mean_all = x_all.mean(axis=0)
        std_all = x_all.std(axis=0)
        std_all = np.where(std_all < 1e-12, 1.0, std_all)
        final_weights = fit_logistic((x_all - mean_all) / std_all, y_all, l2=l2_f)
        latest_x = latest[ML_FEATURES].to_numpy(dtype=float).reshape(1, -1)
        latest_proba = float(
            predict_proba((latest_x - mean_all) / std_all, final_weights)[0]
        )

    if auc_mean < 0.55:
        verdict = "AUC 接近 0.5，模型接近随机，没有稳定预测力，不建议用于实盘。"
    elif auc_mean < 0.60:
        verdict = "AUC 略高于 0.5 但优势薄弱，样本外稳定性不足。"
    else:
        verdict = "AUC 显示出一定预测力，但仍需更多独立样本、交易成本和稳健性检验。"

    actual_start = frame["date"].iloc[0].strftime("%Y-%m-%d")
    actual_end = frame["date"].iloc[-1].strftime("%Y-%m-%d")
    conclusion = (
        f"{sym} 在 {actual_start}~{actual_end} 上以未来 {horizon_i} 日涨跌为标签，"
        f"用 {len(aucs)} 折扩展窗口 walk-forward（每折训练/测试之间留 "
        f"purge gap={horizon_i} 天）评估：AUC={auc_mean:.3f}±{auc_std:.3f}，"
        f"F1={f1_mean:.3f}，准确率={accuracy_mean:.3f}；"
        f"基准（永远猜多数类）准确率={baseline_accuracy:.3f}、"
        f"全猜涨 F1={baseline_f1:.3f}，上涨样本占比={base_rate:.3f}。{verdict}"
    )
    if f1_mean < baseline_f1 or accuracy_mean < baseline_accuracy:
        conclusion += (
            " 但以 0.5 为阈值时 F1/准确率未超过简单基准，"
            "说明当前概率校准/阈值不可直接作为交易信号。"
        )
    if latest_proba is not None and latest_date is not None:
        conclusion += (
            f" 截至 {latest_date}，用全部有标签样本重训的模型给出未来 {horizon_i} 日"
            f"上涨概率 {latest_proba:.1%}（该最新预测未经样本外验证）。"
        )

    metrics: dict[str, Any] = {
        "auc": auc_mean,
        "auc_std": auc_std,
        "f1": f1_mean,
        "f1_std": f1_std,
        "accuracy": accuracy_mean,
        "base_rate": base_rate,
        "baseline_accuracy": baseline_accuracy,
        "baseline_f1": baseline_f1,
        "n_samples": int(n_samples),
        "n_folds": int(len(aucs)),
        "n_skipped": int(skipped),
    }
    if latest_proba is not None:
        metrics["latest_proba_up"] = latest_proba

    payload = {
        "topic": "C",
        "agent": "ml_predict",
        "as_of": actual_end,
        "universe": [sym],
        "params": {
            "symbol": sym,
            "start": actual_start,
            "end": actual_end,
            "horizon": horizon_i,
            "min_train": min_train_i,
            "n_splits": splits_i,
            "l2": l2_f,
            "features": ML_FEATURES,
            "label": f"未来 {horizon_i} 日收益 > 0 记为 1",
            "model": "L2 逻辑回归（numpy IRLS/Newton，确定性）",
            "cv": "expanding walk-forward，purge gap=horizon",
            "test_block_rows": int(block),
            "latest_date": latest_date,
            "data_source": source,
            "data_state": data_state,
        },
        "metrics": metrics,
        "conclusion": conclusion,
        "risk": [
            f"{horizon_i} 日标签在时间上重叠；walk-forward 已在训练/测试之间留出 "
            f"{horizon_i} 天，但相邻样本仍可能高度相关。",
            f"仅使用单一标的 {sym} 的价量特征（{', '.join(ML_FEATURES)}），"
            "未加入基本面、行业、市场状态、公告等数据。",
            "walk-forward CV 不是实盘未来样本外；min_train、l2、折数固定，"
            "未做系统的超参数优化，AUC/F1 可能有较大波动。",
            "未考虑交易成本、滑点、涨跌停、流动性和样本选择偏差；"
            "AUC/F1 仅说明统计区分度，不等于可盈利。",
            "最新预测由全部有标签样本重训的模型给出，未经样本外验证；"
            "历史表现不代表未来。",
        ],
    }

    detail = {
        "feature_panel": data[["date"] + ML_FEATURES + ["y"]].copy(),
        "fold_metrics": pd.DataFrame(fold_records),
        "fold_predictions": (
            pd.concat(prediction_frames, ignore_index=True)
            if prediction_frames
            else pd.DataFrame(columns=["fold", "date", "y_true", "proba_up"])
        ),
        "latest": {"date": latest_date, "proba_up": latest_proba},
    }
    return payload, detail
