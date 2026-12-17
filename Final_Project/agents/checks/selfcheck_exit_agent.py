#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-check for Final_Project/agents/analysis_agents.py (st_exit_study, t17).

Covers: contract/registry/docstring/signature (registry 24 = 17 data + 7 E Agents),
default-parameter replication of e_analysis/results/exit_results.json (all 116 metrics,
7 fields, universe 690), t16 risk/conclusion contract, equal weighting,
custom windows (0,10) / (-5,20) vs exit_key_numbers.csv, include_did/include_volume
flags, invalid inputs (bad weighting/window/flags/files/mismatches/DB), absolute
paths & determinism, read-only checks, and st_event_study regression vs did_results.json.

Run from any directory:
    python agents/checks/selfcheck_exit_agent.py
or
    python -m agents.checks.selfcheck_exit_agent
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import os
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
E_DIR = PROJECT_ROOT / "e_analysis"
for _p in (str(PROJECT_ROOT), str(AGENTS_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents import TOOL_REGISTRY, analysis_agents as aa  # noqa: E402
from agents import st_event_study as exported_st_event_study  # noqa: E402
from agents import st_exit_study as exported_st_exit_study  # noqa: E402

RESULTS: list[tuple[str, bool, str, float]] = []
FIRST_CALL_SECONDS: float | None = None
WARM_CALL_SECONDS: float | None = None
DEFAULT_JSON: str | None = None
DEFAULT_OBJ: dict | None = None
SNAPSHOT_BEFORE: dict | None = None
DB_BEFORE: tuple | None = None
CACHE_BEFORE: list | None = None


def expect(cond: bool, msg: str = "") -> None:
    if not cond:
        raise AssertionError(msg)


def close(got: float, exp: float, tol: float = 1e-9) -> bool:
    return abs(float(got) - float(exp)) <= tol


def call_raw(**kwargs) -> str:
    out = TOOL_REGISTRY["st_exit_study"](**kwargs)
    if not isinstance(out, str):
        raise AssertionError(f"st_exit_study 返回类型不是 str：{type(out).__name__}")
    return out


def call(**kwargs) -> dict:
    obj = json.loads(call_raw(**kwargs))
    if not isinstance(obj, dict):
        raise AssertionError("st_exit_study 返回的不是 JSON 对象")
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


# ---------------------------------------------------------------------------
# Reference files (read-only)
# ---------------------------------------------------------------------------
def _load_refs():
    with open(E_DIR / "results" / "exit_results.json", encoding="utf-8") as fh:
        exit_json = json.load(fh)
    with open(E_DIR / "results" / "did_results.json", encoding="utf-8") as fh:
        did_json = json.load(fh)
    key = pd.read_csv(E_DIR / "results" / "exit_key_numbers.csv")
    matched = pd.read_csv(E_DIR / "data" / "matched_exit.csv")
    return exit_json, did_json, key, matched


# ---------------------------------------------------------------------------
# Snapshot helpers
# ---------------------------------------------------------------------------
def _snapshot_e() -> dict:
    import hashlib
    out = {}
    for p in sorted(E_DIR.rglob("*")):
        if p.is_file():
            out[p.relative_to(E_DIR).as_posix()] = (
                int(p.stat().st_size),
                int(p.stat().st_mtime_ns),
                hashlib.sha256(p.read_bytes()).hexdigest()[:16],
            )
    return out


def _db_stat() -> tuple:
    from tool_runtime import resolve_db_path
    p = resolve_db_path()
    st = p.stat()
    return (str(p), int(st.st_size), int(st.st_mtime_ns))


def _cache_snapshot() -> list:
    c = AGENTS_DIR / "cache"
    if not c.exists():
        return []
    return sorted(p.name for p in c.glob("*") if p.is_file())


# =============================================================================
# Tests (9)
# =============================================================================
def test_contract_registry_docstring() -> str:
    expect("st_exit_study" in TOOL_REGISTRY, "TOOL_REGISTRY 缺少 st_exit_study")
    fn = TOOL_REGISTRY["st_exit_study"]
    expect(callable(fn), "TOOL_REGISTRY['st_exit_study'] 不可调用")
    expect(callable(exported_st_exit_study), "agents 未导出可调用的 st_exit_study")
    expect(callable(exported_st_event_study), "agents 未导出可调用的 st_event_study")
    analysis_expected = {
        "st_event_study", "st_exit_study",
        "suspend_resume_study", "limit_up_study", "limit_down_study",
        "extreme_up_study", "extreme_down_study",
    }
    expect(len(TOOL_REGISTRY) == 24, f"TOOL_REGISTRY 应为 24（17 数据 + 7 E 分析 Agent），实际 {len(TOOL_REGISTRY)}")
    expect(analysis_expected <= set(TOOL_REGISTRY), f"分析 Agent 注册不全：{sorted(analysis_expected - set(TOOL_REGISTRY))}")
    doc = fn.__doc__ or ""
    for kw in ["Args:", "Returns:", "error", "ST 摘帽", "window", "weighting", "exit_results.json"]:
        expect(kw in doc, f"docstring 缺少 {kw!r}（课程格式：一句话+Args+Returns）")
    sig = inspect.signature(fn)
    expected_params = {
        "events_file": "e_analysis/data/events_exit.csv",
        "matched_file": "e_analysis/data/matched_exit.csv",
        "window": (-1, 20),
        "weighting": "inv_k",
        "include_did": True,
        "include_volume": True,
    }
    expect(list(sig.parameters.keys()) == list(expected_params.keys()),
           f"参数名/顺序不符：{list(sig.parameters.keys())}")
    for name, val in expected_params.items():
        expect(sig.parameters[name].default == val,
               f"{name} 默认值不符：{sig.parameters[name].default!r} != {val!r}")
    src = (AGENTS_DIR / "analysis_agents.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    decos = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("st_event_study", "st_exit_study"):
            decos[node.name] = [ast.unparse(d) for d in node.decorator_list]
    for name in ("st_event_study", "st_exit_study"):
        expect(any("tool" in d for d in decos.get(name, [])), f"{name} 未被 @tool 装饰：{decos.get(name)}")
    tools_md = (AGENTS_DIR / "TOOLS.md").read_text(encoding="utf-8")
    expect("st_exit_study" in tools_md and "24" in tools_md
           and ("registry 仍为 24" in tools_md or "TOOL_REGISTRY` 当前 **24 项**" in tools_md),
           "TOOLS.md 未同步 st_exit_study / registry=24")
    return f"registry=24 (7 E Agents); signature defaults OK; @tool OK; TOOLS mentions exit"


def test_default_replication() -> str:
    global FIRST_CALL_SECONDS, DEFAULT_JSON, DEFAULT_OBJ
    t0 = time.perf_counter()
    raw = call_raw()
    FIRST_CALL_SECONDS = time.perf_counter() - t0
    obj = json.loads(raw)
    DEFAULT_JSON, DEFAULT_OBJ = raw, obj
    exit_json, _, _, matched = _load_refs()
    expect(set(obj.keys()) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"},
           f"顶层字段不符：{list(obj.keys())}")
    expect(obj["agent"] == "st_exit_study" and obj["as_of"] == "2026-12-11",
           f"agent/as_of 不符：{obj['agent']}/{obj['as_of']}")
    exp_uni = sorted(set(matched["symbol"].astype(str)) | set(matched["treated_symbol"].astype(str)))
    expect(isinstance(obj["universe"], list) and all(isinstance(x, str) for x in obj["universe"]),
           "universe 不是 list[str]")
    expect(obj["universe"] == exp_uni and len(obj["universe"]) == 690,
           f"universe 不符：n={len(obj['universe'])} expected={len(exp_uni)}")
    ref = exit_json["metrics"]
    expect(set(obj["metrics"].keys()) == set(ref.keys()),
           f"metrics 键集合与 exit_results.json 不一致：missing={sorted(set(ref)-set(obj['metrics']))[:5]} "
           f"extra={sorted(set(obj['metrics'])-set(ref))[:5]}")
    bad = []
    for k, v in ref.items():
        got = _num(obj["metrics"][k])
        if not math.isfinite(got) or abs(got - float(v)) > 1e-9 + 1e-9 * abs(float(v)):
            bad.append((k, got, v))
    expect(not bad, f"默认指标与 exit_results.json 不一致（前 5）：{bad[:5]}")
    # params contract
    p = obj["params"]
    expect(p["data_state"] == "真实" and p["is_simulated"] is False, "params 数据状态不符")
    expect(p["events_file"] == "e_analysis/data/events_exit.csv" and p["matched_file"] == "e_analysis/data/matched_exit.csv",
           f"params 路径不符：{p['events_file']}/{p['matched_file']}")
    expect(p["window"] == [-1, 20] and p["weighting"] == "inv_k" and p["include_did"] is True
           and p["include_volume"] is True and p["pre_window"] == [-60, -11]
           and p["did_window"] == [-1, 20] and p["volume_window"] == [0, 20], "params 窗口/权重/开关不符")
    expect("摘帽" in str(p.get("event_type", "")) and "摘帽" in str(p.get("event_definition", "")),
           "params 事件定义未写摘帽")
    expect("is_st=false" in str(p.get("event_time_definition", "")) and "不是公告日" in str(p.get("event_time_definition", "")),
           "params 未写 T=首个非 ST 可交易日、不是公告日")
    sc = p.get("sample_counts", {})
    expect(sc.get("events_file_rows") == 350 and sc.get("matched_events") == 229 and sc.get("matched_rows") == 815
           and sc.get("unmatched_events") == 121 and abs(float(sc.get("match_rate", 0)) - 229 / 350) < 1e-12,
           f"params sample_counts 不符：{sc}")
    expect("229/229" in str(p.get("t_minus_1_fact", "")), "params 未写 T-1 全部停牌的样本事实")
    # risk / conclusion (t16/captain wording)
    risk = obj["risk"]
    expect(isinstance(risk, list) and len(risk) >= 6 and all(isinstance(x, str) and len(x) > 20 for x in risk),
           f"risk 非空列表/长度不符：n={len(risk) if isinstance(risk, list) else None}")
    rtext = " ".join(risk)
    req_risk = ["+0.323%", "t=0.27", "0.79", "0.066", "117.58", "2.282e-07", "T-1 全部停牌", "不是公告日",
                "摘帽非随机", "对照跨事件复用", "退市删失", "匹配率", "65.4%", "229/350", "32 个事件", "极端事件 5 个",
                "DID 与量能仍显著"]
    for tok in req_risk:
        expect(tok in rtext, f"risk 缺少 t16 关键保留意见/数字：{tok!r}")
    conc = obj["conclusion"]
    expect(isinstance(conc, str) and len(conc) > 80, "conclusion 过短")
    for tok in ["匹配样本内", "摘帽", "+5.672%", "仅 5% 边缘显著", "依赖极端事件", "成交量与换手显著放大",
                "约 +78%/+80% on log", "不是总体 ATE", "不主张绝对/无条件因果"]:
        expect(tok in conc, f"conclusion 缺少要求的分层表述：{tok!r}")
    return (f"cold {FIRST_CALL_SECONDS:.2f}s; 7 字段; universe=690; 116 指标全部 ≤1e-9; "
            f"risk {len(risk)} 条含六点保留意见; conclusion 分层表述 OK")


def test_equal_weighting() -> str:
    exit_json, _, _, _ = _load_refs()
    ref = exit_json["metrics"]
    obj = call(weighting="equal")
    m = obj["metrics"]
    checks = [
        ("att_car_20", ref["att_car_20_equal"]), ("att_car_20_se", ref["att_car_20_equal_se"]),
        ("att_car_20_t", ref["att_car_20_equal_t"]), ("att_car_20_p", ref["att_car_20_equal_p"]),
        ("pre_car_m60_m11", ref["pre_car_m60_m11_equal"]), ("did_coef", ref["did_coef_equal"]),
        ("did_se", ref["did_se_equal"]), ("did_t", ref["did_t_equal"]), ("did_p", ref["did_p_equal"]),
        ("did_n_obs", ref["did_n_obs_equal"]), ("log_vol_0_p20_equal", ref["log_vol_0_p20_equal"]),
        ("log_turn_0_p20_equal", ref["log_turn_0_p20_equal"]),
        ("pre_wald_chi2", ref["pre_wald_equal_chi2"]), ("pre_wald_p", ref["pre_wald_equal_p"]),
        ("pre_wald_raw_chi2", ref["pre_wald_raw_equal_chi2"]), ("pre_wald_raw_p", ref["pre_wald_raw_equal_p"]),
        ("ar_at_reference_day", ref["ar_at_reference_day_equal"]),
        ("near_pre_mean_ar", ref["near_pre_mean_ar_equal"]),
        ("event_day_ar_mean", ref["event_day_ar_mean_equal"]),
        ("event_day_ar_se", ref["event_day_ar_se_equal"]),
        ("event_day_ar_t", ref["event_day_ar_t_equal"]),
        ("event_day_ar_p", ref["event_day_ar_p_equal"]),
    ]
    for k, exp in checks:
        expect(close(_num(m[k]), float(exp)), f"equal {k}={m[k]} != {exp}")
    expect(obj["params"]["weighting"] == "equal", "params weighting 未反映 equal")
    text = obj["conclusion"] + " " + " ".join(obj["risk"])
    for tok in ["+5.201%", "10% 水平边缘显著", "未达 5%", "+1.213%", "63.90", "0.08947", "0.979%",
                "约 +78%/+80% on log", "成交量与换手显著放大"]:
        expect(tok in text, f"equal 文本缺少当前 equal 参数数值/表述：{tok!r}")
    for tok in ["+0.323%", "0.7874", "117.58", "65.83", "t=0.27", "+5.672%", "+0.539%/日", "+0.782", "+0.797"]:
        expect(tok not in text, f"equal 文本出现默认 inv_k 专属值：{tok!r}")
    return "equal ATT=+5.201%, pre=+1.213%, DID=+0.499%/日, 量能=+0.781/+0.798; 文本按 equal 动态"


def test_custom_windows() -> str:
    key = pd.read_csv(E_DIR / "results" / "exit_key_numbers.csv")
    details = []
    for lo, hi in [(0, 10), (-5, 20)]:
        lab = f"[{lo:+d},{hi:+d}]"
        for w in ("inv_k", "equal"):
            obj = call(window=(lo, hi), weighting=w)
            m = obj["metrics"]
            kr = key[(key["section"] == "att_window") & (key["window"] == lab) & (key["weighting"] == w)].iloc[0]
            for k, exp in [("att_car_20", kr["coef"]), ("att_car_20_se", kr["se"]),
                           ("t_stat", kr["t_stat"]), ("p_value", kr["p_value"])]:
                expect(close(_num(m[k]), float(exp)), f"窗口 {lab} {w} {k}={m[k]} != key 表 {exp}")
            expect(obj["params"]["window"] == [lo, hi], f"params window 未反映 {lab}")
            exp_did = [lo if lo <= -1 else -1, hi]
            expect(obj["params"]["did_window"] == exp_did, f"did_window 不符：{obj['params']['did_window']} != {exp_did}")
            expect(obj["params"]["volume_window"] == [0, hi], f"volume_window 不符：{obj['params']['volume_window']}")
            if w == "inv_k":
                text = obj["conclusion"] + " " + " ".join(obj["risk"])
                expect(f"{float(m['att_car_20']) * 100:+.3f}%" in obj["conclusion"],
                       f"{lab}: conclusion 未用当前 ATT")
                expect("当前窗口" in obj["risk"][0] and lab in obj["risk"][0],
                       f"{lab}: risk[0] 未写当前窗口")
                expect(f"{float(m['att_car_20']) * 100:+.3f}%" in obj["risk"][0],
                       f"{lab}: risk[0] 未用当前 ATT")
                for tok in ["+5.672%", "+0.539%/日"]:
                    expect(tok not in text, f"{lab}: 文本残留默认窗口专属值 {tok!r}")
                if hi == 10:
                    for tok in ["+0.782", "+0.797"]:
                        expect(tok not in text, f"{lab}: 文本残留默认窗口量能 {tok!r}")
                details.append(f"{lab} {w}: ATT={m['att_car_20']:.6f}")
    return "; ".join(details) + "; key_numbers 与 params(窗口/DID/量能) 均一致"


def test_include_flags() -> str:
    no_did = call(include_did=False)
    expect(not [k for k in no_did["metrics"] if k.startswith("did_")], "include_did=False 仍返回 did_* 指标")
    expect(no_did["params"]["did_window"] is None, "include_did=False 的 did_window 应 None")
    nd_text = no_did["conclusion"] + " " + " ".join(no_did["risk"])
    for tok in ["DID", "双向固定效应", "did_coef", "did_se"]:
        expect(tok not in nd_text, f"include_did=False 文本仍描述 DID（{tok!r}）")
    no_vol = call(include_volume=False)
    expect(not [k for k in no_vol["metrics"] if k.startswith(("log_vol_", "log_turn_", "abnormal_log"))],
           "include_volume=False 仍返回量能指标")
    expect(no_vol["params"]["volume_window"] is None, "include_volume=False 的 volume_window 应 None")
    nv_text = no_vol["conclusion"] + " " + " ".join(no_vol["risk"])
    for tok in ["异常 log", "成交量", "换手", "量能"]:
        expect(tok not in nv_text, f"include_volume=False 文本仍描述量能（{tok!r}）")
    both = call(include_did=False, include_volume=False)
    b_text = both["conclusion"] + " " + " ".join(both["risk"])
    for tok in ["DID", "双向固定效应", "异常 log", "成交量", "换手", "量能"]:
        expect(tok not in b_text, f"both=False 文本仍含未返回结果：{tok!r}")
    expect(_num(both["metrics"]["att_car_20"]) == _num(DEFAULT_OBJ["metrics"]["att_car_20"]), "both=False ATT 改变")
    short_ok = call(window=(0, 2), include_volume=False)
    expect("error" not in short_ok, "window=(0,2), include_volume=False 失败")
    short_err = call(window=(0, 2), include_volume=True)
    _expect_error(short_err, "window=(0,2), include_volume=True")
    return "include_did=False / include_volume=False / both 均不返回对应指标且文本不描述；hi<4 量能校验 OK"


def test_error_inputs() -> str:
    cases: list[tuple[str, dict]] = []
    for w in ["bad", "", None, 1, "EQUAL"]:
        cases.append((f"bad weighting {w!r}", {"weighting": w}))
    for win in [(-1,), (0, 10, 20), ("a", 5), (1.5, 5), (True, 20), (5, -1), (-61, 5), (0, 61),
                (1, 20), (-5, -1)]:
        cases.append((f"bad window {win!r}", {"window": win}))
    for key, bad in [("include_did", "True"), ("include_did", 1), ("include_volume", None), ("include_volume", 0)]:
        cases.append((f"bad flag {key}={bad!r}", {key: bad}))
    cases.append(("missing events file", {"events_file": "e_analysis/data/__no_such_exit_events__.csv"}))
    cases.append(("missing matched file", {"matched_file": "e_analysis/data/__no_such_exit_matched__.csv"}))
    cases.append(("directory as events_file", {"events_file": "e_analysis/data"}))
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        ev = pd.read_csv(E_DIR / "data" / "events_exit.csv")
        mf = pd.read_csv(E_DIR / "data" / "matched_exit.csv")
        (td / "empty_events.csv").write_text("", encoding="utf-8")
        cases.append(("empty events file", {"events_file": str(td / "empty_events.csv")}))
        ev.drop(columns=["event_date"]).to_csv(td / "events_no_date.csv", index=False)
        cases.append(("events missing event_date", {"events_file": str(td / "events_no_date.csv")}))
        mf.drop(columns=["industry"]).to_csv(td / "matched_no_industry.csv", index=False)
        cases.append(("matched missing industry", {"matched_file": str(td / "matched_no_industry.csv")}))
        # events missing a matched event
        ev[ev["event_id"] != mf.loc[mf["is_treated"] == 1, "event_id"].iloc[0]].to_csv(
            td / "events_missing_one.csv", index=False)
        cases.append(("events missing matched event", {"events_file": str(td / "events_missing_one.csv")}))
        # date mismatch
        bad_m = mf.copy()
        bad_m.loc[bad_m["is_treated"] == 1, "event_date"] = "2000-01-01"
        bad_m.to_csv(td / "matched_bad_date.csv", index=False)
        cases.append(("matched date mismatch", {"matched_file": str(td / "matched_bad_date.csv")}))
        # k mismatch
        bad_k = mf.copy()
        first_ev = bad_k.loc[bad_k["is_treated"] == 1, "event_id"].iloc[0]
        bad_k.loc[bad_k["event_id"] == first_ev, "n_controls_in_set"] = 99
        bad_k.to_csv(td / "matched_bad_k.csv", index=False)
        cases.append(("matched k mismatch", {"matched_file": str(td / "matched_bad_k.csv")}))
        # MARKET_DB missing
        old_env = os.environ.get("MARKET_DB")
        os.environ["MARKET_DB"] = str(td / "__no_such_market__.duckdb")
        try:
            obj_db = call()
        finally:
            if old_env is None:
                os.environ.pop("MARKET_DB", None)
            else:
                os.environ["MARKET_DB"] = old_env
        _expect_error(obj_db, "MARKET_DB missing")
        cases.append(("MARKET_DB missing", {"__checked__": True}))
    failures = []
    for label, kw in cases:
        if kw.get("__checked__"):
            continue
        try:
            obj = call(**kw)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{label}: raised {type(exc).__name__}: {exc}")
            continue
        if not (isinstance(obj, dict) and set(obj.keys()) == {"error"} and isinstance(obj["error"], str)
                and obj["error"] and "Traceback" not in obj["error"]):
            failures.append(f"{label}: {str(obj)[:100]}")
    expect(not failures, f"错误用例未按契约返回 error：{failures[:5]}")
    # after restoring MARKET_DB, default call must work again
    ok = call()
    expect(ok["agent"] == "st_exit_study" and close(_num(ok["metrics"]["att_car_20"]), _num(DEFAULT_OBJ["metrics"]["att_car_20"])),
           "MARKET_DB 恢复后默认调用失败")
    return f"{len(cases)} 个错误用例全部返回仅含 error 的 JSON；MARKET_DB 恢复后默认调正常"


def test_abs_paths_determinism() -> str:
    global WARM_CALL_SECONDS
    t0 = time.perf_counter()
    raw2 = call_raw()
    WARM_CALL_SECONDS = time.perf_counter() - t0
    expect(raw2 == DEFAULT_JSON, "重复默认调用未逐字节一致")
    abs_ev = str((E_DIR / "data" / "events_exit.csv").resolve())
    abs_mf = str((E_DIR / "data" / "matched_exit.csv").resolve())
    raw_abs = call_raw(events_file=abs_ev, matched_file=abs_mf)
    expect(raw_abs == DEFAULT_JSON, "绝对路径输入与默认输出不一致")
    expect(WARM_CALL_SECONDS < 60, f"默认热调用过慢：{WARM_CALL_SECONDS:.2f}s")
    return f"重复调用逐字节一致；绝对路径输出逐字节一致；warm={WARM_CALL_SECONDS:.2f}s"


def test_read_only() -> str:
    after = _snapshot_e()
    expect(after == SNAPSHOT_BEFORE,
           f"e_analysis 发生变化：new={sorted(set(after)-set(SNAPSHOT_BEFORE))[:5]} "
           f"changed={[k for k in SNAPSHOT_BEFORE if k in after and after[k] != SNAPSHOT_BEFORE[k]][:5]}")
    db_after = _db_stat()
    expect(db_after == DB_BEFORE, f"market.duckdb 发生变化：{DB_BEFORE} -> {db_after}")
    cache_after = _cache_snapshot()
    expect(cache_after == CACHE_BEFORE, f"agents/cache 发生变化：{CACHE_BEFORE} -> {cache_after}")
    expect(not (E_DIR / "__pycache__").exists() or "__pycache__" in " ".join(SNAPSHOT_BEFORE),
           "e_analysis/__pycache__ 被新生成")
    return f"e_analysis {len(after)} 个文件、DB size/mtime、agents/cache 均未变"


def test_regression_st_event_study() -> str:
    _, did_json, _, _ = _load_refs()
    ref = did_json["metrics"]
    raw = TOOL_REGISTRY["st_event_study"]()
    obj = json.loads(raw)
    expect(obj["agent"] == "st_event_study" and obj["as_of"] == "2026-12-11", "st_event_study 基础字段变化")
    checks = [
        ("att_car_20", ref["att_car_20"]), ("att_car_20_se", ref["att_car_20_se"]),
        ("t_stat", ref["t_stat"]), ("p_value", ref["p_value"]),
        ("att_car_20_equal", ref["att_car_20_equal_weight"]["coef"]),
        ("pre_car_m60_m11", ref["car_windows"]["car_m60_m11_pre"]["coef"]),
        ("did_coef", ref["did_fe"]["ret_m1_p20_inv_k"]["coef"]),
        ("did_n_obs", ref["did_fe"]["ret_m1_p20_inv_k"]["n_obs"]),
        ("log_vol_0_p20_inv_k", ref["volume_turnover"]["log_vol_0_p20_inv_k"]["coef"]),
        ("log_turn_0_p20_inv_k", ref["volume_turnover"]["log_turn_0_p20_inv_k"]["coef"]),
    ]
    for k, exp in checks:
        expect(close(_num(obj["metrics"][k]), float(exp)), f"st_event_study {k} 变化：{obj['metrics'][k]} != {exp}")
    text = obj["conclusion"] + " " + " ".join(obj["risk"])
    for tok in ["+1.96%", "t=1.65", "EV0306", "6 个缺失", "46 个", "130 个交易日"]:
        expect(tok not in text, f"st_event_study 文本出现旧静态字面量：{tok!r}")
    expect("匹配样本内" in obj["conclusion"] and "不是总体 ATE" in obj["conclusion"]
           and "不主张无条件因果" in obj["conclusion"], "st_event_study conclusion 契约变化")
    expect(len(TOOL_REGISTRY) == 24, f"registry 总数变化：{len(TOOL_REGISTRY)}")
    return "st_event_study 默认数值/文本/7 字段未变（ATT -0.236957695864 等）；registry=24"


# =============================================================================
# main
# =============================================================================
def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    global SNAPSHOT_BEFORE, DB_BEFORE, CACHE_BEFORE
    SNAPSHOT_BEFORE = _snapshot_e()
    DB_BEFORE = _db_stat()
    CACHE_BEFORE = _cache_snapshot()
    print("selfcheck_exit_agent.py — Final_Project/agents/analysis_agents.py (st_exit_study, t17; checks/selfcheck_exit_agent.py)")
    print("=" * 78)
    print(f"DB: {DB_BEFORE[0]}  ({DB_BEFORE[1]} bytes)")
    print(f"e_analysis files snapshot: {len(SNAPSHOT_BEFORE)}")
    print(f"agents/cache files before: {len(CACHE_BEFORE)}")
    t0 = time.perf_counter()
    run("contract/registry/docstring/signature", test_contract_registry_docstring)
    run("default replication (exit_results.json, ≤1e-9)", test_default_replication)
    run("equal weighting recompute + text", test_equal_weighting)
    run("custom windows (0,10) / (-5,20)", test_custom_windows)
    run("include_did/include_volume flags", test_include_flags)
    run("error inputs", test_error_inputs)
    run("absolute paths / determinism", test_abs_paths_determinism)
    run("read-only: e_analysis, market.duckdb, cache", test_read_only)
    run("regression: st_event_study unchanged", test_regression_st_event_study)
    total = time.perf_counter() - t0
    npass = sum(1 for _, ok, _, _ in RESULTS if ok)
    nfail = len(RESULTS) - npass
    print("\n" + "=" * 78)
    print(f"SUMMARY: {npass} PASS / {nfail} FAIL / {len(RESULTS)} checks, total {total:.2f}s")
    if FIRST_CALL_SECONDS is not None:
        print(f"TIMING: cold default call = {FIRST_CALL_SECONDS:.2f}s; warm call = "
              f"{WARM_CALL_SECONDS if WARM_CALL_SECONDS is not None else float('nan'):.2f}s; 目标 <60s")
    print("=" * 78)
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
