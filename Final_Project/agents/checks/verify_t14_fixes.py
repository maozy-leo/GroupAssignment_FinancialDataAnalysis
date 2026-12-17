#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t14 review: verify t12 F1 (risk/conclusion text), t13 F2 (TOOLS state) and read-only checks.

It does NOT re-run t7/t8/t11 (those are run separately as t14 F3 commands).
This is a text-consistency and documentation review; the numeric metrics themselves were
independently verified in t11 (verify_event_agent.py), and here the text is compared with
the current call's metrics/params.

Run from anywhere:
    python agents/checks/verify_t14_fixes.py

Writes nothing to the repository except Python's normal __pycache__.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
PROJECT_ROOT = HERE.parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
DB_PATH = WORKSPACE_ROOT / "market.duckdb"
E_ANALYSIS = PROJECT_ROOT / "e_analysis"
TOOLS_MD = AGENTS_DIR / "TOOLS.md"
CACHE_DIR = AGENTS_DIR / "cache"

sys.path.insert(0, str(PROJECT_ROOT))
from agents import st_event_study, TOOL_REGISTRY  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
KEY_FILES = ["analysis_agents.py", "checks/selfcheck_e_agent.py", "checks/selfcheck_exit_agent.py",
             "checks/selfcheck_data_tools.py", "TOOLS.md", "data_agent.py", "tool_runtime.py",
             "checks/verify_data_tools.py", "__init__.py"]


def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    return ok


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, sha256(p))
            for p in sorted(root.rglob("*")) if p.is_file()}


def cache_state() -> list[str]:
    return sorted(p.name for p in CACHE_DIR.glob("*") if p.is_file()) if CACHE_DIR.exists() else []


def call(**kwargs) -> dict:
    raw = st_event_study(**kwargs)
    if not isinstance(raw, str):
        raise TypeError(f"returned {type(raw).__name__}, expected str")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON is not an object")
    return obj


def fmt_pct(x: float) -> str:
    return f"{x * 100:.3f}%"


def expected_conclusion(obj: dict) -> str:
    m = obj["metrics"]; p = obj["params"]
    lo, hi = p["window"]; w = p["weighting"]
    att = float(m["att_car_20"]); se = float(m["att_car_20_se"])
    t = float(m["t_stat"]); pv = float(m["p_value"])
    if pv < 0.01:
        sig = "在 1% 水平显著"
    elif pv < 0.05:
        sig = "在 5% 水平显著"
    elif pv < 0.10:
        sig = "在 10% 水平显著"
    else:
        sig = "不显著"
    direction = "为负" if att < 0 else ("为正" if att > 0 else "为零")
    pre = float(m["pre_car_m60_m11"]); pre_t = float(m["pre_car_m60_m11_t"])
    txt = (
        f"在匹配样本内（{int(m['n_events'])} 个事件、{int(m['n_controls'])} 个对照、"
        f"{int(m['n_symbols'])} 个被处理股票聚类；weighting={w}），"
        f"ST 戴帽后窗口 [{lo:+d},{hi:+d}] 的匹配超额收益 ATT = {fmt_pct(att)}"
        f"（SE={fmt_pct(se)}，t={t:.2f}，p={pv:.3g}），{direction}且{sig}；"
        f"事件前 [-60,-11] 匹配 CAR = {pre * 100:+.3f}%（t={pre_t:.2f}），平行趋势仅部分成立。"
    )
    if p["include_did"]:
        lo_d = lo if lo <= -1 else -1
        txt += (
            f"双向固定效应 DID（股票 FE + 日历日期 FE，面板 [{lo_d:+d},{hi:+d}]，post=τ≥0）"
            f"为 {fmt_pct(float(m['did_coef']))}/日（SE={fmt_pct(float(m['did_se']))}，"
            f"t={float(m['did_t']):.2f}，p={float(m['did_p']):.3g}）。"
        )
    if p["include_volume"]:
        vtag = f"log_vol_0_p{hi}_{w}"
        ttag = f"log_turn_0_p{hi}_{w}"
        txt += (
            f"匹配超额口径的异常 log 成交量（[0,{hi}]）为 {float(m[vtag]):.3f}"
            f"（t={float(m[vtag + '_t']):.2f}），异常 log 换手为 {float(m[ttag]):.3f}"
            f"（t={float(m[ttag + '_t']):.2f}）。"
        )
    txt += "以上是匹配样本内的 ATT，不是总体 ATE，也不主张无条件因果；识别局限见 risk。"
    return txt


def expected_risk0(obj: dict) -> str:
    m = obj["metrics"]; p = obj["params"]
    lo, hi = p["window"]; w = p["weighting"]
    att = float(m["att_car_20"]); att_t = float(m["t_stat"])
    pre = float(m["pre_car_m60_m11"]); pre_se = float(m["pre_car_m60_m11_se"])
    pre_t = float(m["pre_car_m60_m11_t"]); pre_p = float(m["pre_car_m60_m11_p"])
    wald = float(m["pre_wald_chi2"]); wald_df = int(m["pre_wald_df"])
    wp = float(m["pre_wald_p"]); near = float(m["near_pre_mean_ar"])
    return (
        "平行趋势仅部分成立：事件前 [-60,-11] 匹配 CAR = "
        f"{pre * 100:+.3f}%（SE={pre_se * 100:.3f}%，t={pre_t:.2f}，p={pre_p:.4g}），按当前权重（{w}）的事件前"
        f"逐日系数联合 Wald χ²({wald_df})={wald:.2f}（p={wp:.4g}）拒绝原假设；临近事件前 [-10,-2] 日均异常收益 "
        f"{near * 100:+.3f}%；当前窗口 [{lo:+d},{hi:+d}] 的 ATT = {att * 100:+.3f}%（t={att_t:.2f}）。"
        "严格 1:3 等稳健性检验见 e_analysis/reports/robustness.md（本工具不重算）。"
    )


STALE = ["+1.96%", "t=1.65", "6 个缺失", "46 个", "130 个交易日", "EV0306", "5 个缺失"]
DID_TERMS = ["DID", "双向固定效应", "did_coef", "did_se", "did_t", "did_p"]
VOL_TERMS = ["异常 log", "log 成交量", "log 换手", "量能"]


def text_for(obj: dict) -> str:
    return (obj["conclusion"] + "\n" + "\n".join(obj["risk"]))


def main() -> int:
    db_before = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha256(DB_PATH))
    e_before = snapshot_dir(E_ANALYSIS)
    agents_before = {k: (sha256(AGENTS_DIR / k), (AGENTS_DIR / k).stat().st_mtime_ns) for k in KEY_FILES}
    cache_before = cache_state()

    cases = [
        ("default (inv_k, -1..20)", {}),
        ("equal (equal, -1..20)", {"weighting": "equal"}),
        ("window=(0,10)", {"window": (0, 10)}),
        ("include_did=False", {"include_did": False}),
        ("include_volume=False", {"include_volume": False}),
        ("window=(-5,20) extra", {"window": (-5, 20)}),
    ]
    objs: dict[str, dict] = {}
    for name, kw in cases:
        t0 = time.perf_counter()
        try:
            o = call(**kw)
            objs[name] = o
            print(f"[call] {name}: {time.perf_counter()-t0:.2f}s")
        except Exception as exc:  # noqa: BLE001
            check(f"F1 call {name}: returned JSON", False, f"{type(exc).__name__}: {exc}")

    if "default (inv_k, -1..20)" not in objs:
        check("F1: default call succeeded", False, "needed for default-specific tokens")
        return 1
    default = objs["default (inv_k, -1..20)"]
    dm = default["metrics"]

    for name, kw in cases:
        if name not in objs:
            continue
        o = objs[name]
        m = o["metrics"]; p = o["params"]
        text = text_for(o)
        risk = o["risk"]
        # whole-text checks
        check(f"F1 {name}: no uncomputed static tokens (strict1:3/EV0306/6/46/130)", not any(t in text for t in STALE),
              f"hits={[t for t in STALE if t in text]}")
        check(f"F1 {name}: risk never describes DID/volume results",
              not any(t in "\n".join(risk) for t in DID_TERMS + VOL_TERMS),
              "risk is window/weighting metrics + static-fact-labelled items only")
        # exact risk[0] and conclusion from current metrics/params
        exp_conc = expected_conclusion(o)
        exp_r0 = expected_risk0(o)
        check(f"F1 {name}: conclusion exactly matches current metrics/params",
              o["conclusion"] == exp_conc,
              "exact match" if o["conclusion"] == exp_conc else f"got={o['conclusion'][:160]!r}")
        check(f"F1 {name}: risk[0] exactly matches current pre/near/ATT/Wald metrics and window",
              len(risk) == 6 and risk[0] == exp_r0,
              "exact match" if len(risk) == 6 and risk[0] == exp_r0 else f"got={risk[0][:160] if risk else None!r}")
        # dynamic fragments in the other risk items and static-fact prefixes
        sc = p["sample_counts"]
        k_txt = "、".join(f"1:{int(v)}" if int(k) == 1 else f"{int(k)}:{int(v)}"
                         for k, v in sorted(sc["k_distribution"].items(), key=lambda kv: int(kv[0])))
        exp_bits = {
            1: [f"当前样本匹配事件数 = {int(m['n_events'])}（events_file 行数 {int(sc['events_file_rows'])}）",
                "默认匹配样本（matched.csv）事实"],
            2: ["不是总体 ATE", "不主张无条件因果"],
            3: [f"当前 {int(m['n_controls'])} 个对照行来自 {int(sc['control_symbols'])} 只对照股票",
                "默认匹配样本（matched.csv）事实"],
            4: [f"当前样本 k 分布为 {k_txt}", f"weighting={p['weighting']}"],
            5: [f"当前匹配样本覆盖 {int(sc['industries'])} 个行业", "交易制度事实（非本次估计结果）"],
        }
        miss = {i: [b for b in bits if b not in risk[i]] for i, bits in exp_bits.items()}
        miss = {i: v for i, v in miss.items() if v}
        check(f"F1 {name}: other risk items carry current sample facts and required static-fact labels",
              not miss, f"missing={miss}")
        check(f"F1 {name}: static-fact labels present in T-1, de-listing and market-rule items",
              "默认匹配样本（matched.csv）事实" in risk[1]
              and "默认匹配样本（matched.csv）事实" in risk[3]
              and "交易制度事实（非本次估计结果）" in risk[5],
              "prefix/labels")
        # include flags: no unreturned DID / volume claims
        if not p["include_did"]:
            check(f"F1 {name}: include_did=False -> no DID text in conclusion",
                  not any(t in o["conclusion"] for t in DID_TERMS), "DID terms absent")
        if not p["include_volume"]:
            check(f"F1 {name}: include_volume=False -> no volume text in conclusion",
                  not any(t in o["conclusion"] for t in VOL_TERMS), "volume terms absent")

    # default-specific numbers must not leak into changed weighting/window texts
    def dtokens_left() -> list[str]:
        return [fmt_pct(float(dm["att_car_20"])),
                f"{float(dm['pre_car_m60_m11']) * 100:+.3f}%",
                fmt_pct(float(dm["did_coef"])),
                f"{float(dm['log_vol_0_p20_inv_k']):.3f}",
                f"{float(dm['pre_wald_chi2']):.2f}",
                "inv_k"]
    if "equal (equal, -1..20)" in objs:
        text = text_for(objs["equal (equal, -1..20)"])
        hits = [t for t in dtokens_left() if t in text]
        # note: -0.251 turnover coincides at rounding; do not use it as a differentiator
        check("F1 equal: no default-weighting tokens (ATT/pre/DID/volume/Wald/inv_k) leak", not hits,
              f"hits={hits}")
    if "window=(0,10)" in objs:
        text = text_for(objs["window=(0,10)"])
        hits = [t for t in [fmt_pct(float(dm["att_car_20"])), fmt_pct(float(dm["did_coef"])),
                            f"{float(dm['log_vol_0_p20_inv_k']):.3f}",
                            f"{float(dm['log_turn_0_p20_inv_k']):.3f}", "[-1,+20]"] if t in text]
        check("F1 window=(0,10): no default-window tokens (ATT/DID/volume/turnover/window) leak", not hits,
              f"hits={hits}")

    # ---------------- F2: TOOLS.md consistency ----------------
    tools = TOOLS_MD.read_text(encoding="utf-8")
    forbidden = ["待封装", "未完成", "均未完成", "目前还没有任何一个分析 Agent", "M2 目前只有",
                 "封装后须复现", "新 Agent 名拟为"]
    fcounts = {x: tools.count(x) for x in forbidden}
    check("F2: no '待封装/未完成' or other removed old-state residues", all(v == 0 for v in fcounts.values()),
          f"counts={fcounts}")
    check("F2: no stale '8/8' selfcheck count; current 9/9 count present",
          tools.count("8/8") == 0 and tools.count("9/9") >= 3, f"8/8={tools.count('8/8')} 9/9={tools.count('9/9')}")
    # Dynamic tool inventory, not a hard-coded "current" count.  The owner's guide:
    # analysis tools = TOOL_REGISTRY - the fixed 17 data-tool names.
    scd_src = (HERE / "selfcheck_data_tools.py").read_text(encoding="utf-8")
    dm = re.search(r"DATA_TOOL_NAMES\s*=\s*frozenset\(\s*\{(.*?)\}\s*\)", scd_src, re.S)
    data_tool_names = set(re.findall(r'"([^"]+)"', dm.group(1))) if dm else set()
    registry_names = set(TOOL_REGISTRY)
    analysis_tool_names = registry_names - data_tool_names
    check("F2: data tools parsed as 17 and all present in the shared registry",
          len(data_tool_names) == 17 and data_tool_names <= registry_names,
          f"data_tools={len(data_tool_names)} missing={sorted(data_tool_names - registry_names)[:5]}")
    expected_analysis = {
        "st_event_study", "st_exit_study",
        "suspend_resume_study", "limit_up_study", "limit_down_study",
        "extreme_up_study", "extreme_down_study",
    }
    check("F2: analysis Agent set is exactly 7 E Agents; registry = data ∪ analysis = 24",
          analysis_tool_names == expected_analysis
          and registry_names == data_tool_names | analysis_tool_names
          and len(registry_names) == 24,
          f"analysis={sorted(analysis_tool_names)} registry={len(registry_names)}")
    reg24 = len(re.findall(r"TOOL_REGISTRY` 当前(?:共)? 24 项", tools))
    check("F2: TOOLS states registry 24 (17 data tools + 7 analysis Agents) consistently",
          reg24 >= 5 and tools.count("17 数据工具 + 7 分析 Agent") >= 5
          and "18 项" not in tools
          and "TOOL_REGISTRY` 当前 19 项" not in tools and "TOOL_REGISTRY 当前 19 项" not in tools
          and "TOOL_REGISTRY` 当前共 17 项" not in tools and "TOOL_REGISTRY 当前 17 项" not in tools,
          f"registry-24 lines={reg24}; '17 数据工具 + 7 分析 Agent'={tools.count('17 数据工具 + 7 分析 Agent')}")
    check("F2: st_event_study status unchanged (t10 @tool, t11 PASS, t12 F1)",
          tools.count("已封装 `@tool`（t10）") >= 3
          and tools.count("t11 独立验收 PASS（54/54）") >= 5
          and tools.count("t12 修复 F1 文本") >= 5
          and "t10/t11/t12 已完成 `st_event_study` 的封装、独立验收与 F1 文本修复" in tools,
          "status phrases")
    check("F2: st_exit_study documented as t17 @tool + default exit_results.json reproduction; t18 marked pending/independent acceptance",
          (tools.count("已封装 `@tool`（t17）") >= 3 or tools.count("已封装（t17）") >= 3)
          and tools.count("exit_results.json") >= 5
          and ("t18 待独立验收" in tools or "t18 独立验收 PASS" in tools or "t18 独立验收" in tools),
          "status phrases")
    check("F2: current analysis Agent status = 7 E Agents implemented; baseline/ma/ml still pending",
          ("分析 Agent 已封装 7 个" in tools or "已封装 `@tool` 7 个" in tools)
          and "`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现" in tools
          and "C 的 3 个 Agent 按 C README 显式 import" in tools
          and "M2 目前仅 `st_event_study`" not in tools
          and "仅 `st_event_study` 已封装" not in tools,
          "M2 status lines")
    # explicit self-contradiction patterns for all 7 E Agents
    bad = []
    for agent_name in sorted(expected_analysis):
        pats = [
            rf"{agent_name}[^\n]{{0,80}}(?:待实现|未实现|待封装|未完成)",
            rf"(?:待实现|未实现|待封装|未完成)[^\n]{{0,80}}{agent_name}",
        ]
        for pat in pats:
            bad += [ln.strip() for ln in tools.splitlines()
                    if re.search(pat, ln) and "已封装" not in ln and "已完成" not in ln
                    and "7 个 E Agent" not in ln]
    check("F2: no self-contradictory statement that st_event_study or st_exit_study is pending", not bad,
          f"bad_lines={bad[:5]}")

    # ---------------- read-only / side effects ----------------
    db_after = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha256(DB_PATH))
    e_after = snapshot_dir(E_ANALYSIS)
    agents_after = {k: (sha256(AGENTS_DIR / k), (AGENTS_DIR / k).stat().st_mtime_ns) for k in KEY_FILES}
    check("read-only: market.duckdb size/mtime/sha256 unchanged",
          db_after == db_before, f"sha_same={db_after[2] == db_before[2]}")
    check("read-only: e_analysis all files hash/mtime unchanged",
          e_after == e_before, f"files={len(e_after)} changed={sorted(k for k in set(e_after)&set(e_before) if e_after[k]!=e_before[k])[:5]}")
    check("side effects: t12/t13/t17 and key agents files unchanged by t14 calls",
          agents_after == agents_before, f"files={len(KEY_FILES)}")
    check("cache: agents/cache empty before and after", cache_before == [] and cache_state() == [],
          f"before={cache_before} after={cache_state()}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print("\n" + "=" * 76)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks")
    if failed:
        print("FAILED:")
        for n, ok, d in RESULTS:
            if not ok:
                print(f"  - {n}: {d}")
    print("=" * 76)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
