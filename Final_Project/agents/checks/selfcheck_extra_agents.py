#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-check for the five t38 supplementary-event @tool analysis agents.

Calls each tool's default (-1,+20) and checks the 7-field payload, finite
metrics, default files/event groups, and agreement with
e_analysis/results/extra_results.json (<=1e-9).  It also checks the new registry
size (24 = 17 data tools + 7 E analysis Agents).

Run from Final_Project (or anywhere) with MARKET_DB pointing to market.duckdb:
    python agents/checks/selfcheck_extra_agents.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
E = PROJECT_ROOT / "e_analysis"
EXTRA_RESULTS = E / "results" / "extra_results.json"
TOOLS_MD = PROJECT_ROOT / "agents" / "TOOLS.md"
README = E / "README.md"
AGENTS_INIT = PROJECT_ROOT / "agents" / "__init__.py"

sys.path.insert(0, str(PROJECT_ROOT))
from agents import TOOL_REGISTRY  # noqa: E402
from agents import (  # noqa: E402
    suspend_resume_study, limit_up_study, limit_down_study,
    extreme_up_study, extreme_down_study,
)

TOOLS = {
    "suspend_resume_study": "suspend_resume",
    "limit_up_study": "limit_up",
    "limit_down_study": "limit_down",
    "extreme_up_study": "extreme_move_pos",
    "extreme_down_study": "extreme_move_neg",
}
DEFAULT_FILES = {
    "suspend_resume_study": ("extra_events_suspend_resume.csv", "extra_matched_suspend_resume.csv"),
    "limit_up_study": ("extra_events_limit_up.csv", "extra_matched_limit_up.csv"),
    "limit_down_study": ("extra_events_limit_down.csv", "extra_matched_limit_down.csv"),
    "extreme_up_study": ("extra_events_extreme_move_pos.csv", "extra_matched_extreme_move_pos.csv"),
    "extreme_down_study": ("extra_events_extreme_move_neg.csv", "extra_matched_extreme_move_neg.csv"),
}
CHECKS: list[tuple[str, bool, str]] = []
TIMINGS: dict[str, float] = {}


def check(name: str, cond: bool, detail: str = "") -> bool:
    CHECKS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} | {detail}")
    return bool(cond)


def finite(obj) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, dict):
        return all(finite(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite(v) for v in obj)
    return True


def main() -> int:
    print("selfcheck_extra_agents.py — t38 supplementary E analysis Agents")
    ref = json.loads(EXTRA_RESULTS.read_text(encoding="utf-8"))["metrics"]
    if not os.environ.get("MARKET_DB"):
        os.environ["MARKET_DB"] = str(PROJECT_ROOT.parents[1] / "market.duckdb")
    names = set(TOOLS)
    check("TOOL_REGISTRY == 24 and all 5 supplementary Agent names present",
          len(TOOL_REGISTRY) == 24 and names <= set(TOOL_REGISTRY),
          f"n={len(TOOL_REGISTRY)} missing={sorted(names - set(TOOL_REGISTRY))}")
    check("agents exports all 5 supplementary Agent callables",
          all(callable(f) for f in (suspend_resume_study, limit_up_study, limit_down_study,
                                    extreme_up_study, extreme_down_study)), "5 exports")
    for name, group in TOOLS.items():
        t0 = time.perf_counter()
        raw = TOOL_REGISTRY[name]()
        elapsed = time.perf_counter() - t0
        TIMINGS[name] = elapsed
        obj = json.loads(raw)
        m = obj.get("metrics", {})
        p = obj.get("params", {})
        ok7 = set(obj) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"}
        check(f"{name}: 7 fields; agent/as_of; universe list[str]; all metrics finite",
              ok7 and obj.get("agent") == name and obj.get("as_of") == "2026-12-11"
              and isinstance(obj.get("universe"), list) and len(obj["universe"]) > 0
              and all(isinstance(x, str) for x in obj["universe"])
              and finite(m) and isinstance(obj.get("params"), dict),
              f"keys={len(obj)} metrics={len(m)} n_universe={len(obj.get('universe', []))}")
        check(f"{name}: params event_group={group}; default files match t31; conclusion/risk nonempty",
              p.get("event_group") == group
              and p.get("events_file") == f"e_analysis/data/extra_events_{DEFAULT_FILES[name][0].removeprefix('extra_events_')}"
              and p.get("matched_file") == f"e_analysis/data/extra_matched_{DEFAULT_FILES[name][1].removeprefix('extra_matched_')}"
              and isinstance(obj.get("conclusion"), str) and len(obj["conclusion"]) > 80
              and isinstance(obj.get("risk"), list) and len(obj["risk"]) >= 5,
              f"events={p.get('events_file')} matched={p.get('matched_file')} risk={len(obj.get('risk', []))}")
        exp = ref[group]
        keys = ["att_car_m1_p20", "att_car_m1_p20_se", "did_coef", "did_se",
                "log_vol_0_p20", "log_vol_0_p20_se", "log_turn_0_p20", "log_turn_0_p20_se"]
        diffs = {k: (m.get(k), exp.get(k)) for k in keys
                 if not (isinstance(m.get(k), (int, float)) and abs(float(m[k]) - float(exp[k])) <= 1e-9)}
        check(f"{name}: default (-1,+20) att/DID/log_vol/log_turn and SE match extra_results (<=1e-9)",
              not diffs, f"diffs={diffs}")
        print(f"  {name}: {elapsed:.2f}s")
    # docs and C non-auto-registration
    tools = TOOLS_MD.read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    init = AGENTS_INIT.read_text(encoding="utf-8")
    check("TOOLS/README state registry 24 and 7 E analysis Agents; list all 5 names",
          "TOOL_REGISTRY` 当前 24 项" in tools and "17 数据工具 + 7 分析 Agent" in tools
          and "TOOL_REGISTRY" in readme and "24" in readme and "7 分析 Agent" in readme
          and all(n in tools for n in TOOLS) and all(n in readme for n in TOOLS),
          "docs")
    check("C agents are not auto-imported: agents/__init__.py has no analysis_agents_c / c_analysis",
          "analysis_agents_c" not in init and "c_analysis" not in init,
          "C explicit import only")
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = len(CHECKS) - passed
    print("\n" + "=" * 76)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(CHECKS)} checks")
    print("timings:", " ".join(f"{k}={v:.2f}s" for k, v in TIMINGS.items()))
    if failed:
        for n, ok, detail in CHECKS:
            if not ok:
                print(f"  FAIL {n}: {detail[:700]}")
    print("=" * 76)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
