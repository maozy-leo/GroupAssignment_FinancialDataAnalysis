#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-check for Final_Project/agents/analysis_agents.py (st_event_study).

Covers: registry/docstring/signature, default-parameter replication of
e_analysis/results (did_results.json / did_results_table.csv / robustness.csv),
equal weighting, custom windows (0,10) and (-5,20), include_did/include_volume
flags, invalid inputs (bad weighting/window/flags/files/mismatches), determinism,
timing, and read-only checks (e_analysis/ and market.duckdb unchanged).

Run from any directory:
    python agents/checks/selfcheck_e_agent.py
or
    python -m agents.checks.selfcheck_e_agent
"""
from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
PROJECT_ROOT = HERE.parents[1]
for _p in (str(PROJECT_ROOT), str(AGENTS_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
E_DIR = PROJECT_ROOT / "e_analysis"

try:
    from agents import TOOL_REGISTRY, analysis_agents as aa  # type: ignore
    from agents import st_event_study as exported_st_event_study  # type: ignore
except Exception:  # run as a plain script
    import analysis_agents as aa  # type: ignore
    from tool_runtime import TOOL_REGISTRY  # type: ignore

    exported_st_event_study = aa.st_event_study


RESULTS: list[tuple[str, bool, str, float]] = []
FIRST_CALL_SECONDS: float | None = None
WARM_CALL_SECONDS: float | None = None
DEFAULT_JSON: str | None = None
DEFAULT_OBJ: dict | None = None


def expect(cond: bool, msg: str = "") -> None:
    if not cond:
        raise AssertionError(msg)


def close(got: float, exp: float, tol: float = 1e-9) -> bool:
    return abs(float(got) - float(exp)) <= tol


def call_raw(**kwargs) -> str:
    out = TOOL_REGISTRY["st_event_study"](**kwargs)
    if not isinstance(out, str):
        raise AssertionError(f"st_event_study 返回类型不是 str：{type(out).__name__}")
    return out


def call(**kwargs) -> dict:
    out = call_raw(**kwargs)
    obj = json.loads(out)
    if not isinstance(obj, dict):
        raise AssertionError("st_event_study 返回的不是 JSON 对象")
    return obj


def run(name: str, fn) -> None:
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
        ok = True
    except Exception as exc:  # noqa: BLE001
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    dt = time.perf_counter() - t0
    RESULTS.append((name, ok, detail, dt))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({dt:.2f}s)" + (f" | {detail}" if detail else ""))


def _num(x) -> float:
    expect(isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)),
           f"metrics 含非数值：{x!r}")
    return float(x)


def _expect_error(obj: dict, label: str) -> None:
    expect(isinstance(obj, dict), f"{label}: 返回不是 dict")
    expect(set(obj.keys()) == {"error"}, f"{label}: 错误返回应仅含 error 键，实际 {list(obj.keys())[:5]}")
    expect(isinstance(obj["error"], str) and bool(obj["error"]), f"{label}: error 不是非空字符串")
    expect("Traceback" not in obj["error"], f"{label}: error 含 Traceback")


# =============================================================================
# Reference files (e_analysis outputs; read-only)
# =============================================================================
def _load_refs():
    with open(E_DIR / "results" / "did_results.json", encoding="utf-8") as fh:
        did_json = json.load(fh)
    did_table = pd.read_csv(E_DIR / "results" / "did_results_table.csv")
    robust = pd.read_csv(E_DIR / "results" / "robustness.csv")
    return did_json, did_table, robust


# =============================================================================
# Tests
# =============================================================================
def test_contract_registry_docstring() -> str:
    expect("st_event_study" in TOOL_REGISTRY, "TOOL_REGISTRY 缺少 st_event_study")
    fn = TOOL_REGISTRY["st_event_study"]
    expect(callable(fn), "TOOL_REGISTRY['st_event_study'] 不可调用")
    expect(callable(exported_st_event_study), "agents 未导出可调用的 st_event_study")
    doc = fn.__doc__ or ""
    for kw in ["Args:", "Returns:", "error", "ST 戴帽", "window", "weighting"]:
        expect(kw in doc, f"docstring 缺少 {kw!r}（课程格式：一句话+Args+Returns）")
    sig = inspect.signature(fn)
    expected_params = {
        "events_file": "e_analysis/data/events.csv",
        "matched_file": "e_analysis/data/matched.csv",
        "window": (-1, 20),
        "weighting": "inv_k",
        "include_did": True,
        "include_volume": True,
    }
    expect(list(sig.parameters.keys()) == list(expected_params.keys()),
           f"参数名/顺序不符：{list(sig.parameters.keys())}")
    for name, val in expected_params.items():
        expect(sig.parameters[name].default == val,
               f"默认值不符：{name}={sig.parameters[name].default!r} 期望 {val!r}")
    return f"registry+export OK; signature defaults = {expected_params}"


def test_default_replication() -> str:
    global FIRST_CALL_SECONDS, DEFAULT_JSON, DEFAULT_OBJ
    t0 = time.perf_counter()
    out = call_raw()
    FIRST_CALL_SECONDS = time.perf_counter() - t0
    DEFAULT_JSON = out
    obj = json.loads(out)
    DEFAULT_OBJ = obj

    # --- 7-field contract ---
    expect(list(obj.keys()) == ["agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"],
           f"顶层字段应为 7 个规定字段，实际 {list(obj.keys())}")
    expect(obj["agent"] == "st_event_study", f"agent 应为 st_event_study，实际 {obj['agent']!r}")
    expect(obj["as_of"] == "2026-12-11", f"as_of 应为 2026-12-11，实际 {obj['as_of']!r}")
    uni = obj["universe"]
    expect(isinstance(uni, list) and len(uni) == 1039, f"universe 应为 1,039 个 symbol 的 list，实际 {type(uni).__name__}/{len(uni)}")
    expect(all(isinstance(s, str) for s in uni), "universe 必须是 list[str]")
    expect(uni == sorted(uni), "universe 必须按字典序排序")
    mid = pd.read_csv(E_DIR / "data" / "matched.csv")
    expect(set(uni) == set(mid["symbol"].astype(str)) | set(mid["treated_symbol"].astype(str)),
           "universe 与 matched.csv 的 unique symbols 不一致")
    for k in ["events_file", "matched_file", "window", "weighting", "include_did", "include_volume",
              "data_state", "return_definition", "clustering", "did_specification", "pre_window"]:
        expect(k in obj["params"], f"params 缺少 {k}")
    expect(obj["params"]["window"] == [-1, 20], f"params.window 应为 [-1,20]，实际 {obj['params']['window']}")
    expect(obj["params"]["weighting"] == "inv_k")
    expect(obj["params"]["include_did"] is True and obj["params"]["include_volume"] is True)
    expect(obj["params"]["data_state"] == "真实", "params.data_state 应为 真实")
    expect("adj_close" in obj["params"]["return_definition"] and "停牌" in obj["params"]["return_definition"],
           "params.return_definition 未写 adj_close/停牌口径")
    expect("双向" in obj["params"]["did_specification"] or "FE" in obj["params"]["did_specification"] or "固定效应" in obj["params"]["did_specification"],
           "params.did_specification 未写双向 FE 口径")
    expect(isinstance(obj["conclusion"], str) and len(obj["conclusion"]) > 50, "conclusion 为空/过短")
    for kw in ["匹配样本内", "不是总体 ATE", "无条件因果"]:
        expect(kw in obj["conclusion"], f"conclusion 缺少限定语 {kw!r}")
    expect("-23.696%" in obj["conclusion"], "conclusion 未包含默认 ATT -23.696%")
    risk = obj["risk"]
    expect(isinstance(risk, list) and len(risk) >= 4 and all(isinstance(x, str) and x for x in risk),
           "risk 必须是非空字符串列表且至少 4 条")
    risk_txt = " ".join(risk)
    for kw in ["平行趋势", "T-1", "停牌", "非随机", "对照", "退市"]:
        expect(kw in risk_txt, f"risk 缺少主题 {kw!r}")

    # --- metrics finite/numeric ---
    m = obj["metrics"]
    expect(isinstance(m, dict) and len(m) > 20, "metrics 应为非空数值字典")
    for k, v in m.items():
        expect(isinstance(k, str), "metrics 键必须为字符串")
        expect(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)),
               f"metrics[{k}] 非数值：{type(v).__name__}")
        expect(math.isfinite(float(v)), f"metrics[{k}] 非有限数值：{v}")
    raw = out
    for bad in ["NaN", "Infinity", "-Infinity"]:
        expect(bad not in raw, f"返回 JSON 含非法常量 {bad}")
    # JSON 可再次严格解析（不允许 NaN）
    json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

    # --- default replication against e_analysis/results/did_results.json (full precision) ---
    ref, _, _ = _load_refs()
    rm = ref["metrics"]
    expected = {
        "att_car_20": rm["att_car_20"],
        "att_car_20_se": rm["att_car_20_se"],
        "t_stat": rm["t_stat"],
        "p_value": rm["p_value"],
        "n_events": rm["n_events"],
        "n_controls": rm["n_controls"],
        "n_symbols": rm["n_symbols"],
        "n_obs": rm["n_obs_matched_rows"],
        "att_car_m1_p20": rm["car_windows"]["car_m1_p20"]["coef"],
        "att_car_m1_p20_se": rm["car_windows"]["car_m1_p20"]["se"],
        "att_car_m1_p20_t": rm["car_windows"]["car_m1_p20"]["t_stat"],
        "att_car_m1_p20_p": rm["car_windows"]["car_m1_p20"]["p_value"],
        "att_car_20_equal": rm["att_car_20_equal_weight"]["coef"],
        "att_car_20_equal_se": rm["att_car_20_equal_weight"]["se"],
        "att_car_20_equal_t": rm["att_car_20_equal_weight"]["t_stat"],
        "att_car_20_equal_p": rm["att_car_20_equal_weight"]["p_value"],
        "pre_car_m60_m11": rm["car_windows"]["car_m60_m11_pre"]["coef"],
        "pre_car_m60_m11_se": rm["car_windows"]["car_m60_m11_pre"]["se"],
        "pre_car_m60_m11_t": rm["car_windows"]["car_m60_m11_pre"]["t_stat"],
        "pre_car_m60_m11_p": rm["car_windows"]["car_m60_m11_pre"]["p_value"],
        "pre_car_m60_m11_equal": rm["car_windows"]["car_m60_m11_pre_equal"]["coef"],
        "did_coef": rm["did_fe"]["ret_m1_p20_inv_k"]["coef"],
        "did_se": rm["did_fe"]["ret_m1_p20_inv_k"]["se"],
        "did_t": rm["did_fe"]["ret_m1_p20_inv_k"]["t_stat"],
        "did_p": rm["did_fe"]["ret_m1_p20_inv_k"]["p_value"],
        "did_n_obs": rm["did_fe"]["ret_m1_p20_inv_k"]["n_obs"],
        "did_n_events": rm["did_fe"]["ret_m1_p20_inv_k"]["n_events"],
        "did_n_controls": rm["did_fe"]["ret_m1_p20_inv_k"]["n_controls"],
        "did_n_symbols": rm["did_fe"]["ret_m1_p20_inv_k"]["n_symbols"],
        "log_vol_0_p20_inv_k": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"],
        "log_vol_0_p20_inv_k_se": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["se"],
        "log_vol_0_p20_inv_k_t": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["t_stat"],
        "log_vol_0_p20_inv_k_p": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["p_value"],
        "log_vol_0_p20_inv_k_n_events": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["n_events"],
        "log_vol_0_p20_inv_k_n_controls": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["n_controls"],
        "log_vol_0_p20_inv_k_n_obs": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["n_obs"],
        "log_turn_0_p20_inv_k": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"],
        "log_turn_0_p20_inv_k_se": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["se"],
        "log_turn_0_p20_inv_k_t": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["t_stat"],
        "log_turn_0_p20_inv_k_p": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["p_value"],
        "log_turn_0_p20_inv_k_n_events": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["n_events"],
        "log_turn_0_p20_inv_k_n_controls": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["n_controls"],
        "log_turn_0_p20_inv_k_n_obs": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["n_obs"],
        "abnormal_log_volume": rm["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"],
        "abnormal_log_turnover": rm["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"],
    }
    for k, exp in expected.items():
        expect(k in m, f"metrics 缺少默认键 {k}")
        expect(close(m[k], exp, 1e-9), f"metrics[{k}]={m[k]!r} 与 e_analysis 参考值 {exp!r} 差异 > 1e-9")
    # TOOLS §3.5 的 rounded 报告值核对（系数/SE/t 可到 1e-9；p 用相对误差）
    tols = {
        "att_car_20": -0.236957695864, "att_car_20_se": 0.017152233681,
        "t_stat": -13.814975954, "n_events": 355, "n_controls": 923, "n_symbols": 341,
        "att_car_20_equal": -0.236184517253, "pre_car_m60_m11": 0.036097824918,
        "did_coef": -0.012067398507, "did_se": 0.001166541006, "did_n_obs": 28110,
        "did_t": -10.344598640,
    }
    for k, exp in tols.items():
        expect(close(m[k], exp, 1e-9), f"metrics[{k}]={m[k]!r} 与 TOOLS 报告值 {exp!r} 差异 > 1e-9")
    expect(close(m["p_value"], 9.151574e-35, 1e-40), f"p_value 与 TOOLS 报告值不一致：{m['p_value']!r}")
    expect(close(m["did_p"], 5.49e-22, 1e-23), f"did_p 与 TOOLS 报告值不一致：{m['did_p']!r}")
    expect(close(m["log_vol_0_p20_inv_k"], -0.281663, 1e-6), "log 成交量与 TOOLS 报告值 -0.281663 不一致")
    expect(close(m["log_turn_0_p20_inv_k"], -0.250550, 1e-6), "log 换手与 TOOLS 报告值 -0.250550 不一致")
    return (f"cold call {FIRST_CALL_SECONDS:.2f}s; 7 字段 OK; universe=1039 list[str]; "
            f"{len(expected)} 项指标与 did_results.json 差异 ≤1e-9")


def test_equal_weighting() -> str:
    ref, _, _ = _load_refs()
    rm = ref["metrics"]
    obj = call(weighting="equal")
    m = obj["metrics"]
    expect(obj["params"]["weighting"] == "equal", "params.weighting 未回显 equal")
    expected = {
        "att_car_20": rm["att_car_20_equal_weight"]["coef"],
        "att_car_20_se": rm["att_car_20_equal_weight"]["se"],
        "t_stat": rm["att_car_20_equal_weight"]["t_stat"],
        "p_value": rm["att_car_20_equal_weight"]["p_value"],
        "att_car_20_equal": rm["att_car_20_equal_weight"]["coef"],
        "pre_car_m60_m11": rm["car_windows"]["car_m60_m11_pre_equal"]["coef"],
        "did_coef": rm["did_fe"]["ret_m1_p20_equal"]["coef"],
        "did_se": rm["did_fe"]["ret_m1_p20_equal"]["se"],
        "did_t": rm["did_fe"]["ret_m1_p20_equal"]["t_stat"],
        "did_p": rm["did_fe"]["ret_m1_p20_equal"]["p_value"],
        "log_vol_0_p20_equal": rm["volume_turnover"]["log_vol_0_p20_equal"]["coef"],
        "log_turn_0_p20_equal": rm["volume_turnover"]["log_turn_0_p20_equal"]["coef"],
    }
    for k, exp in expected.items():
        expect(k in m, f"equal 口径 metrics 缺少 {k}")
        expect(close(m[k], exp, 1e-9), f"equal 口径 metrics[{k}]={m[k]!r} 与参考 {exp!r} 差异 > 1e-9")
    expect(not close(m["att_car_20"], rm["att_car_20"], 1e-12), "equal 口径 ATT 不应与 inv_k 相同")
    expect(not close(m["did_coef"], rm["did_fe"]["ret_m1_p20_inv_k"]["coef"], 1e-12), "equal 口径 DID 不应与 inv_k 相同")
    return f"equal ATT={m['att_car_20']:.12f}; equal DID={m['did_coef']:.12f}; equal pre={m['pre_car_m60_m11']:.12f}"


def test_custom_windows() -> str:
    ref, table, robust = _load_refs()
    # ---- window (0,10) ----
    obj = call(window=(0, 10))
    m = obj["metrics"]
    expect(obj["params"]["window"] == [0, 10], "params.window 未回显 [0,10]")
    expect(obj["params"]["did_window"] == [-1, 10],
           f"window=(0,10) 时 did_window 应为 [-1,10]，实际 {obj['params']['did_window']}")
    expect(obj["params"]["volume_window"] == [0, 10], "window=(0,10) 时 volume_window 应为 [0,10]")
    m06 = table.loc[table["estimate_id"] == "M06"].iloc[0]  # matched CAR [0,+10] inv_k
    for k, exp in [("att_car_20", m06["coef"]), ("att_car_20_se", m06["se"]), ("t_stat", m06["t_stat"]),
                   ("p_value", m06["p_value"]), ("n_events", m06["n_events"]),
                   ("n_controls", m06["n_controls"]), ("n_obs", m06["n_obs"]),
                   ("att_car_0_p10", m06["coef"]), ("att_car_0_p10_se", m06["se"])]:
        expect(k in m, f"window=(0,10) metrics 缺少 {k}")
        expect(close(m[k], exp, 1e-9), f"window=(0,10) metrics[{k}]={m[k]!r} 与 M06 参考 {exp!r} 差异 > 1e-9")
    expect(close(m["att_car_0_p10_equal"], -0.231724475403, 1e-9),
           f"window=(0,10) equal ATT 不符：{m['att_car_0_p10_equal']!r}")
    d04 = table.loc[table["estimate_id"] == "D04"].iloc[0]  # DID ret [-1,+10] inv_k
    for k, exp in [("did_coef", d04["coef"]), ("did_se", d04["se"]), ("did_t", d04["t_stat"]),
                   ("did_p", d04["p_value"]), ("did_n_obs", d04["n_obs"])]:
        expect(close(m[k], exp, 1e-9), f"window=(0,10) metrics[{k}]={m[k]!r} 与 D04 参考 {exp!r} 差异 > 1e-9")
    expect(close(m["log_vol_0_p10_inv_k"], -0.434378745648, 1e-9),
           f"window=(0,10) log 成交量不符：{m['log_vol_0_p10_inv_k']!r}")
    expect(close(m["log_turn_0_p10_inv_k"], -0.401378863381, 1e-9),
           f"window=(0,10) log 换手不符：{m['log_turn_0_p10_inv_k']!r}")
    expect(not close(m["att_car_20"], DEFAULT_OBJ["metrics"]["att_car_20"], 1e-6),
           "自定义窗口 ATT 不应等于默认窗口值")
    # ---- window (-5,20) ----
    obj2 = call(window=(-5, 20))
    m2 = obj2["metrics"]
    expect(obj2["params"]["window"] == [-5, 20])
    expect(obj2["params"]["did_window"] == [-5, 20],
           f"window=(-5,20) 时 did_window 应为 [-5,20]，实际 {obj2['params']['did_window']}")
    expect(obj2["params"]["volume_window"] == [0, 20])
    r29 = robust[(robust["category"] == "alternative_window") & (robust["window"] == "[-5,+20]") & (robust["weight_scheme"] == "inv_k")].iloc[0]
    r30 = robust[(robust["category"] == "alternative_window") & (robust["window"] == "[-5,+20]") & (robust["weight_scheme"] == "equal")].iloc[0]
    for k, exp in [("att_car_20", r29["coef"]), ("att_car_20_se", r29["se"]), ("t_stat", r29["t_stat"]),
                   ("p_value", r29["p_value"]), ("n_events", r29["n_events"]),
                   ("att_car_m5_p20", r29["coef"]), ("att_car_m5_p20_se", r29["se"]),
                   ("att_car_m5_p20_equal", r30["coef"]), ("att_car_m5_p20_equal_se", r30["se"])]:
        expect(k in m2, f"window=(-5,20) metrics 缺少 {k}")
        expect(close(m2[k], exp, 1e-9), f"window=(-5,20) metrics[{k}]={m2[k]!r} 与 robustness.csv 参考 {exp!r} 差异 > 1e-9")
    # DID (-5,20) 独立复算参考值（Schur/双向 FE 复算，见 t4 verify_robustness / 独立探针）
    expect(close(m2["did_coef"], -0.011024026023, 1e-9), f"window=(-5,20) DID 不符：{m2['did_coef']!r}")
    expect(close(m2["did_se"], 0.001111217495, 1e-9), f"window=(-5,20) DID SE 不符：{m2['did_se']!r}")
    expect(int(round(m2["did_n_obs"])) == 33222, f"window=(-5,20) did_n_obs 应为 33222，实际 {m2['did_n_obs']!r}")
    expect(close(m2["log_vol_0_p20_inv_k"], DEFAULT_OBJ["metrics"]["log_vol_0_p20_inv_k"], 1e-12),
           "window=(-5,20) 的量能窗口为 [0,20]，应与默认一致")
    return ("(0,10): ATT=-0.234569011098 (t=-17.281), DID[-1,10]=-0.024441637369, vol=-0.434378745648; "
            "(-5,20): ATT=-0.255899194849 (t=-14.643), DID=-0.011024026023, n_obs=33222")


def test_include_flags() -> str:
    base = DEFAULT_OBJ["metrics"]
    # include_did=False
    o = call(include_did=False)
    m = o["metrics"]
    expect(o["params"]["include_did"] is False)
    expect(o["params"]["did_window"] is None, "include_did=False 时 did_window 应为 None")
    expect(not any(k.startswith("did_") for k in m), "include_did=False 仍返回 did_* 指标")
    expect(close(m["att_car_20"], base["att_car_20"], 1e-12), "include_did=False 改变了 ATT")
    expect(close(m["log_vol_0_p20_inv_k"], base["log_vol_0_p20_inv_k"], 1e-12), "include_did=False 改变了量能指标")
    # include_volume=False
    o2 = call(include_volume=False)
    m2 = o2["metrics"]
    expect(o2["params"]["include_volume"] is False)
    expect(o2["params"]["volume_window"] is None, "include_volume=False 时 volume_window 应为 None")
    bad = [k for k in m2 if k.startswith(("log_vol", "log_turn", "abnormal_log"))]
    expect(not bad, f"include_volume=False 仍返回量能指标：{bad[:5]}")
    expect(close(m2["att_car_20"], base["att_car_20"], 1e-12), "include_volume=False 改变了 ATT")
    expect(close(m2["did_coef"], base["did_coef"], 1e-12), "include_volume=False 改变了 DID")
    # both False
    o3 = call(include_did=False, include_volume=False)
    m3 = o3["metrics"]
    expect(not any(k.startswith("did_") for k in m3), "both False 仍含 did_*")
    expect(not any(k.startswith(("log_vol", "log_turn", "abnormal_log")) for k in m3), "both False 仍含量能")
    expect(close(m3["att_car_20"], base["att_car_20"], 1e-12), "both False 改变了 ATT")
    # 短 post 窗口：include_volume=False 可运行；include_volume=True 报错
    o4 = call(window=(0, 2), include_volume=False)
    expect(o4["params"]["did_window"] == [-1, 2], "window=(0,2) 时 did_window 应为 [-1,2]")
    expect(close(o4["metrics"]["att_car_0_p2"], -0.165964654513, 1e-9),
           f"window=(0,2) ATT 不符：{o4['metrics']['att_car_0_p2']!r}")
    e = call(window=(0, 2), include_volume=True)
    _expect_error(e, "window=(0,2) include_volume=True")
    return "include_did/include_volume flags OK; short window (0,2) handled (volume error when hi<4)"


def test_text_parameter_consistency() -> str:
    """Risk/conclusion narrative must follow the current call's parameters (t12/F1).

    - static default/robustness numbers removed from risk;
    - custom window/weighting: no stale default-parameter numbers, current ones present;
    - include_did/include_volume=False: no description of unreturned DID/volume results.
    """
    static_tokens = ["+1.96%", "t=1.65", "6 个缺失", "46 个", "130 个交易日", "EV0306"]
    calls = {
        "default": call(),
        "equal": call(weighting="equal"),
        "w0_10": call(window=(0, 10)),
        "wm5_20": call(window=(-5, 20)),
    }
    # 1) static default/robustness literals must be gone from risk & conclusion for every call
    for label, obj in calls.items():
        text = obj["conclusion"] + " " + " ".join(obj["risk"])
        for tok in static_tokens:
            expect(tok not in text, f"{label}: risk/conclusion 仍含静态默认/稳健性字面量 {tok!r}")
    # 2) equal: inv_k-specific numbers must not leak; equal-specific numbers must appear
    eq_text = calls["equal"]["conclusion"] + " " + " ".join(calls["equal"]["risk"])
    for tok in ["+3.610%", "t=3.22", "77.29", "-23.696%", "-1.207%", "t=-13.81", "-0.282", "1.122%"]:
        expect(tok not in eq_text, f"equal: 文本仍含 inv_k/默认参数专属值 {tok!r}")
    for tok in ["-23.618%", "+2.175%", "t=1.98", "80.19", "-13.80", "-0.927%", "-0.286"]:
        expect(tok in eq_text, f"equal: 文本缺少当前 equal 参数对应值 {tok!r}")
    # 3) custom window (0,10): default-window ATT/DID/volume values must not leak; current values must appear
    w1 = calls["w0_10"]
    w1_text = w1["conclusion"] + " " + " ".join(w1["risk"])
    for tok in ["-23.696%", "-1.207%", "-0.282", "-0.251"]:
        expect(tok not in w1_text, f"window=(0,10): 文本仍含默认窗口专属值 {tok!r}")
    for tok in ["-23.457%", "-2.444%", "-0.434", "-0.401"]:
        expect(tok in w1_text, f"window=(0,10): 文本缺少当前窗口对应值 {tok!r}")
    # 4) custom window (-5,20)
    w2_text = calls["wm5_20"]["conclusion"] + " " + " ".join(calls["wm5_20"]["risk"])
    for tok in ["-23.696%", "-1.207%"]:
        expect(tok not in w2_text, f"window=(-5,20): 文本仍含默认窗口专属值 {tok!r}")
    for tok in ["-25.590%", "-1.102%"]:
        expect(tok in w2_text, f"window=(-5,20): 文本缺少当前窗口对应值 {tok!r}")
    # 5) pre-trend numbers follow the requested weighting (inv_k vs equal)
    expect("+3.610%" in (calls["default"]["conclusion"] + " ".join(calls["default"]["risk"])),
           "default: pre CAR +3.610% 缺失")
    expect("+2.175%" in eq_text and "+3.610%" not in eq_text,
           "equal: pre 趋势数字未按 equal 权重更新")
    # 6) include flags: no description of unreturned DID / volume results
    no_did = call(include_did=False)
    nd_text = no_did["conclusion"] + " " + " ".join(no_did["risk"])
    for tok in ["DID", "双向固定效应", "did_coef", "did_se"]:
        expect(tok not in nd_text, f"include_did=False: 文本仍描述未返回的 DID（{tok!r}）")
    no_vol = call(include_volume=False)
    nv_text = no_vol["conclusion"] + " " + " ".join(no_vol["risk"])
    for tok in ["异常 log", "log 成交量", "log 换手", "量能"]:
        expect(tok not in nv_text, f"include_volume=False: 文本仍描述未返回的量能结果（{tok!r}）")
    both = call(include_did=False, include_volume=False)
    b_text = both["conclusion"] + " " + " ".join(both["risk"])
    for tok in ["DID", "双向固定效应", "异常 log", "log 成交量", "log 换手", "量能"]:
        expect(tok not in b_text, f"include_did/include_volume=False: 文本仍含未返回结果描述（{tok!r}）")
    # 7) static-fact prefixes present where static facts are retained
    default_text = calls["default"]["conclusion"] + " " + " ".join(calls["default"]["risk"])
    for tok in ["默认匹配样本（matched.csv）事实", "交易制度事实（非本次估计结果）"]:
        expect(tok in default_text, f"default: 静态事实缺少限定前缀 {tok!r}")
    return ("default/equal/(0,10)/(-5,20): 静态字面量已清除、当前参数数值齐全、无默认专属值泄漏；"
            "include_did=False / include_volume=False / both: 文本不再描述未返回的 DID/量能结果")


def test_errors() -> str:
    # weighting
    for w in ["IVK", "", "inv-k", "equal_weight", None, 123]:
        _expect_error(call(weighting=w), f"weighting={w!r}")
    # window
    bad_windows = [
        (-1,), (-1, 20, 30), [20, -1], (-61, 20), (-1, 61), (-61, 61), (5, 20), (-5, -1),
        "(-1,20)", None, 5, (-1, 20.0), (1.5, 20), (True, 20), (-1, "20"), (0, 20.5),
    ]
    for w in bad_windows:
        _expect_error(call(window=w), f"window={w!r}")
    # flags
    for kw in [{"include_did": "false"}, {"include_volume": 1}, {"include_did": None}]:
        _expect_error(call(**kw), f"flags {kw}")
    # path types / missing files
    _expect_error(call(events_file=123), "events_file=123")
    _expect_error(call(matched_file=None), "matched_file=None")
    _expect_error(call(events_file="e_analysis/data/does_not_exist.csv"), "missing events")
    _expect_error(call(matched_file="e_analysis/data/does_not_exist.csv"), "missing matched")
    _expect_error(call(events_file=""), "empty events path")

    # temp-file based validation errors
    events = pd.read_csv(E_DIR / "data" / "events.csv")
    matched = pd.read_csv(E_DIR / "data" / "matched.csv")
    details = []
    with tempfile.TemporaryDirectory(prefix="st_event_study_selfcheck_") as td:
        td = Path(td)

        def write(df_or_text, name):
            p = td / name
            if isinstance(df_or_text, str):
                p.write_text(df_or_text, encoding="utf-8")
            else:
                df_or_text.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
            return str(p)

        # a) empty files
        p_empty = write("", "empty.csv")
        _expect_error(call(matched_file=p_empty), "empty matched file")
        _expect_error(call(events_file=p_empty), "empty events file")
        details.append("empty")
        # b) missing required columns
        p = write(matched.drop(columns=["n_controls_in_set"]), "matched_missing_k.csv")
        _expect_error(call(matched_file=p), "matched missing n_controls_in_set")
        p = write(matched.drop(columns=["treated_symbol"]), "matched_missing_treated.csv")
        _expect_error(call(matched_file=p), "matched missing treated_symbol")
        p = write(events.drop(columns=["event_date"]), "events_missing_date.csv")
        _expect_error(call(events_file=p), "events missing event_date")
        details.append("missing_columns")
        # c) unknown event_id in matched
        mm = matched.copy()
        mm.loc[mm.index[0], "event_id"] = "EVXXXX"
        p = write(mm, "matched_unknown_event.csv")
        _expect_error(call(matched_file=p), "matched unknown event_id")
        details.append("unknown_event")
        # d) event_date mismatch
        mm = matched.copy()
        first_eid = mm.loc[mm["is_treated"] == 1, "event_id"].iloc[0]
        mm.loc[mm["event_id"] == first_eid, "event_date"] = "1999-01-01"
        p = write(mm, "matched_bad_date.csv")
        _expect_error(call(matched_file=p), "matched event_date mismatch")
        details.append("bad_date")
        # e) treated_symbol mismatch
        mm = matched.copy()
        tr_idx = mm.index[mm["is_treated"] == 1][0]
        mm.loc[tr_idx, "treated_symbol"] = "000000.SZ"
        mm.loc[tr_idx, "symbol"] = "000000.SZ"
        p = write(mm, "matched_bad_symbol.csv")
        _expect_error(call(matched_file=p), "matched treated_symbol mismatch")
        details.append("bad_symbol")
        # f) n_controls_in_set inconsistent with control rows
        mm = matched.copy()
        eid = mm.loc[mm["is_treated"] == 1, "event_id"].iloc[0]
        mm.loc[mm["event_id"] == eid, "n_controls_in_set"] = 9
        p = write(mm, "matched_bad_k.csv")
        _expect_error(call(matched_file=p), "matched k mismatch")
        details.append("bad_k")
        # g) events file missing a matched event_id
        me = events[~events["event_id"].isin([first_eid])].copy()
        p = write(me, "events_missing_event.csv")
        _expect_error(call(events_file=p), "events missing matched event")
        details.append("events_subset")
    return f"{len(bad_windows)} bad windows + 6 bad weightings + 3 bad flags + 5 path errors + 10 file errors all returned {{'error'}}"


def test_abs_paths_and_determinism() -> str:
    global WARM_CALL_SECONDS
    abs_events = str((E_DIR / "data" / "events.csv").resolve())
    abs_matched = str((E_DIR / "data" / "matched.csv").resolve())
    t0 = time.perf_counter()
    out_abs = call_raw(events_file=abs_events, matched_file=abs_matched)
    WARM_CALL_SECONDS = time.perf_counter() - t0
    expect(json.loads(out_abs)["metrics"] == DEFAULT_OBJ["metrics"], "绝对路径调用 metrics 与默认不一致")
    expect(out_abs == DEFAULT_JSON, "绝对路径调用返回 JSON 与默认（相对路径）不完全一致")
    # repeat calls (cold data cached) must be byte-identical
    out2 = call_raw()
    expect(out2 == DEFAULT_JSON, "重复调用返回 JSON 不一致")
    out3 = call_raw(weighting="inv_k", window=(-1, 20), include_did=True, include_volume=True)
    expect(out3 == DEFAULT_JSON, "用默认参数显式调用返回 JSON 不一致")
    return f"abs paths OK; warm call {WARM_CALL_SECONDS:.2f}s; repeated calls byte-identical ({len(out2)} bytes)"


def _snapshot_e_dir():
    snap = {}
    for p in sorted(E_DIR.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(E_DIR).as_posix()] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


def test_readonly() -> str:
    snap = _snapshot_e_dir()
    # e_analysis is snapshotted in main before tests; compare via stored global
    expect(snap == E_SNAPSHOT_BEFORE, f"e_analysis 文件发生变化：{sorted(set(snap) ^ set(E_SNAPSHOT_BEFORE))[:5]}")
    expect("__pycache__" not in "".join(snap.keys()), "e_analysis 被写入了 __pycache__")
    st = os.stat(DB_PATH_ABS)
    expect((st.st_size, st.st_mtime_ns) == DB_STAT_BEFORE, "market.duckdb size/mtime 在自检过程中发生变化")
    return f"e_analysis 文件数={len(snap)} 未变（无 __pycache__）；DB size={st.st_size} 未变"


E_SNAPSHOT_BEFORE: dict = {}
DB_PATH_ABS: str = ""
DB_STAT_BEFORE: tuple = (0, 0)


def main() -> int:
    global E_SNAPSHOT_BEFORE, DB_PATH_ABS, DB_STAT_BEFORE
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("=" * 72)
    print("selfcheck_e_agent.py — Final_Project/agents/analysis_agents.py (st_event_study; checks/selfcheck_e_agent.py)")
    print("=" * 72)
    E_SNAPSHOT_BEFORE = _snapshot_e_dir()
    try:
        dbp = aa.resolve_db_path()
    except Exception as exc:
        print(f"[FAIL] 无法解析 DB 路径：{exc}")
        return 1
    DB_PATH_ABS = str(dbp)
    st = os.stat(dbp)
    DB_STAT_BEFORE = (st.st_size, st.st_mtime_ns)
    print(f"DB: {dbp}  ({st.st_size} bytes)")
    print(f"e_analysis files snapshot: {len(E_SNAPSHOT_BEFORE)}")

    tests = [
        ("contract/registry/docstring/signature", test_contract_registry_docstring),
        ("default replication (did_results.json, ≤1e-9)", test_default_replication),
        ("equal weighting recompute", test_equal_weighting),
        ("custom windows (0,10) / (-5,20)", test_custom_windows),
        ("include_did/include_volume flags", test_include_flags),
        ("risk/conclusion text follows params (t12/F1)", test_text_parameter_consistency),
        ("error inputs", test_errors),
        ("absolute paths / determinism", test_abs_paths_and_determinism),
        ("read-only: e_analysis & market.duckdb", test_readonly),
    ]
    t_all = time.perf_counter()
    for name, fn in tests:
        run(name, fn)
    total = time.perf_counter() - t_all
    passed = sum(1 for _, ok, _, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print("\n" + "=" * 72)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks, total {total:.2f}s")
    print(f"TIMING: cold default call = {FIRST_CALL_SECONDS:.2f}s; warm call = {WARM_CALL_SECONDS:.2f}s; 目标 <60s")
    if failed:
        print("FAILED:")
        for name, ok, detail, _ in RESULTS:
            if not ok:
                print(f" - {name}: {detail}")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
