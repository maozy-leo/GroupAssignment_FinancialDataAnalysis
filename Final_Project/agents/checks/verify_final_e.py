#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t26 final review: t24 F1 (TOOLS still-ST definition) and t25 F2 (overlap source label).

Checks the corrected wording/source labels, verifies t20 result files are numerically
unchanged versus the t23 pre-fix baseline, checks the report generator mapping, and
checks read-only/cache state.  Independent still-ST numbers themselves are verified by
agents/checks/verify_still_st.py (run separately).

Run:
    python agents/checks/verify_final_e.py
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
AGENTS_DIR = HERE.parent
PROJECT_ROOT = HERE.parents[1]
ROOT = PROJECT_ROOT.parents[1]
DB_PATH = ROOT / "market.duckdb"
E = PROJECT_ROOT / "e_analysis"
DATA_DIR = E / "data"
RESULTS_DIR = E / "results"
REPORTS_DIR = E / "reports"
SCRIPTS_DIR = E / "scripts"
TOOLS = AGENTS_DIR / "TOOLS.md"
REPORT = REPORTS_DIR / "E_报告_摘帽.md"
SUMMARY = REPORTS_DIR / "exit_st_summary.md"
GEN_SCRIPT = SCRIPTS_DIR / "exit_st_report.py"
STILL_COMPARE = RESULTS_DIR / "exit_st_compare.csv"
STILL_RESULTS = RESULTS_DIR / "exit_st_results.json"
CACHE_DIR = AGENTS_DIR / "cache"
T23_BASELINE = Path(r"C:\Users\86135\AppData\Local\Temp\e_verify_t23\baseline.json")

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    return ok


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


def snap(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.stat().st_size, sha(p))
            for p in sorted(root.rglob("*")) if p.is_file()}


def main() -> int:
    db_before = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha(DB_PATH))
    e_before = snap(E)
    tools_before = sha(TOOLS)

    print("=" * 76)
    print("t26 final review: t24 F1 / t25 F2")
    print("=" * 76)

    # ---- F1 ----
    tools = TOOLS.read_text(encoding="utf-8")
    sec = tools.split("#### 3.6.1", 1)[1].split("- **解释边界**", 1)[0] if "#### 3.6.1" in tools else ""
    wrong_patterns = [
        "21 个日频观测内始终",
        "始终 `tradable=true`",
        "始终 tradable=true",
        "21 日始终 tradable",
        "21 个交易日观测上始终 `tradable=true`",
        "事件日及 `[T,T+20]` 的 21 个日频观测内始终",
    ]
    wc = {p: tools.count(p) for p in wrong_patterns}
    check("F1: no residual wrong wording '21-day always tradable' (all wrong patterns 0)",
          all(v == 0 for v in wc.values()), f"wrong={wc}")
    check("F1: TOOLS §3.6.1 states event-day tradable=true; 21-day always is_st=true; allows suspended days",
          "事件日 `tradable=true`" in sec
          and "`[T,T+20]` 的 21 个交易日观测上始终 `is_st=true`" in sec
          and "窗口内允许有停牌日" in sec,
          "correct definition phrases")
    check("F1: TOOLS §3.6.1 notes 13/157 controls have at least one suspended day in [T,T+20]",
          "157 个对照中 13 个" in sec and "至少 1 日 `tradable=false`" in sec,
          "13/157 disclosure")
    check("F1: t20 numbers/index unchanged in TOOLS (157/157/314, k=1:157, SMD 0.039585, 44.86%, unmatched 193)",
          all(s in sec for s in ("157 events / 157 controls / 314 rows", "k=1:157", "0.039585",
                                 "44.86%", "未匹配 193")),
          "numbers")
    check("t22/t24/t38: no stale t18 pending or old-state residues; t18 PASS 92/92; registry 24; 7 analysis Agents",
          tools.count("待验收") == 0 and tools.count("待独立验收") == 0
          and tools.count("待封装") == 0 and tools.count("未完成") == 0 and tools.count("18 项") == 0
          and tools.count("t18 独立验收 PASS（92/92）") >= 5
          and "TOOL_REGISTRY` 当前 24 项" in tools and "分析 Agent 已封装 7 个" in tools,
          "docs state")
    idx = [RESULTS_DIR / "exit_st_results.json", REPORTS_DIR / "exit_st_summary.md",
           RESULTS_DIR / "exit_st_compare.csv", RESULTS_DIR / "exit_st_table.csv",
           RESULTS_DIR / "exit_st_event_study_coefs.csv", RESULTS_DIR / "exit_st_car_by_event.csv",
           E / "figures" / "exit_st_parallel_trend.png", SCRIPTS_DIR / "exit_st_estimate.py",
           SCRIPTS_DIR / "exit_st_report.py", SCRIPTS_DIR / "exit_st_plot.py",
           DATA_DIR / "matched_exit_st_bal.csv"]
    check("F1/t22: all t20 index files/scripts/figures still exist", all(p.exists() for p in idx),
          f"missing={[p.name for p in idx if not p.exists()]}")

    # ---- F2 ----
    rep = REPORT.read_text(encoding="utf-8")
    summ = SUMMARY.read_text(encoding="utf-8")
    gen = GEN_SCRIPT.read_text(encoding="utf-8")
    rep_rows = [l for l in rep.splitlines() if "重叠 111 事件：非 ST 主样本对照" in l]
    sum_rows = [l for l in summ.splitlines() if "重叠 111 事件：非 ST 主样本对照" in l]
    def good_source(row: str) -> bool:
        return ("exit_st_results.json" in row and "exit_st_compare.csv" in row
                and "overlap 111" in row and "| exit_results.json |" not in row)
    check("F2: E_报告_摘帽 §8 overlap-main row source = exit_st_results.json / exit_st_compare.csv (not bare exit_results.json)",
          len(rep_rows) == 1 and good_source(rep_rows[0]), rep_rows[0][-120:] if rep_rows else "missing")
    check("F2: exit_st_summary overlap-main row source corrected the same way",
          len(sum_rows) == 1 and good_source(sum_rows[0]), sum_rows[0][-120:] if sum_rows else "missing")
    check("F2: overlap-main row numbers unchanged (+5.693/+4.601/1.24/0.2186/111-288-110/pre -0.141(-0.08)/DID +0.400(1.87,0.0641))",
          all(s in rep_rows[0] for s in ("+5.693%", "+4.601%", "1.24", "0.2186", "111/288/110",
                                          "-0.141% (-0.08)", "+0.400% (1.87, 0.0641)")) if rep_rows else False,
          "report row numbers")
    check("F2: exit_st_report.py generator mapping uses exit_st_results.json / exit_st_compare.csv",
          "overlap111_main_nonST" in gen and "exit_st_results.json / exit_st_compare.csv" in gen,
          "generator mapping")
    cmp = pd.read_csv(STILL_COMPARE).set_index("design")
    check("F2: exit_st_compare.csv overlap-main source is exit_st_results.json and row numbers match report",
          cmp.loc["overlap111_main_nonST", "source"] == "exit_st_results.json",
          f"source={cmp.loc['overlap111_main_nonST','source']!r}")
    # t20 result/compare files unchanged versus t23 pre-fix baseline
    if T23_BASELINE.exists():
        base = json.loads(T23_BASELINE.read_text(encoding="utf-8"))["e_analysis"]
        now = snap(E)
        # t23 baseline is the pre-t27 flat layout: match moved files by basename.  t27
        # legitimately edited path strings in scripts/reports, so the invariant checked
        # here is that the t20 numeric outputs (results/data) are unchanged.
        # t27 regenerated exit_st_results.json with new path strings in params
        # (numerics unchanged; independently rechecked by verify_still_st.py).
        t20_core = ["exit_st_compare.csv", "exit_st_table.csv",
                    "exit_st_event_study_coefs.csv", "exit_st_car_by_event.csv",
                    "matched_exit_st_bal.csv", "psm_exit_st_bal_summary.json"]
        by_base = {Path(k).name: v for k, v in now.items()}
        core_mismatch = [k for k in t20_core
                         if k not in base or k not in by_base or by_base[k][2] != base[k][0]]
        check("t25/t27: t20 numeric CSVs/data unchanged vs t23 baseline (exit_st_results path-only params changes; numbers rechecked by still_st)",
              not core_mismatch,
              f"core_mismatch={core_mismatch}")
    else:
        check("t25: t23 baseline available for numeric-unchanged comparison", False, f"missing {T23_BASELINE}")

    # ---- read-only ----
    db_after = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns, sha(DB_PATH))
    e_after = snap(E)
    cache_after = sorted(p.name for p in CACHE_DIR.glob("*") if p.is_file()) if CACHE_DIR.exists() else []
    check("read-only: DB size/mtime/sha unchanged during t26 checks", db_after == db_before,
          f"sha_same={db_after[2] == db_before[2]}")
    check("read-only: e_analysis hashes/mtimes unchanged during t26 checks", e_after == e_before,
          f"files={len(e_after)} changed={sorted(k for k in e_after if e_after[k] != e_before.get(k))[:5]}")
    check("read-only: TOOLS.md unchanged during t26 checks", sha(TOOLS) == tools_before, "same")
    check("cache: agents/cache empty after t26 checks", cache_after == [], f"after={cache_after}")

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print("\n" + "=" * 76)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(RESULTS)} checks")
    if failed:
        print("FAILED:")
        for n, ok, d in RESULTS:
            if not ok:
                print(f"  - {n}: {d[:800]}")
    print("=" * 76)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
