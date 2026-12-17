#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent acceptance verification for the five t38 supplementary-event @tool agents.

Covers default (-1,+20) outputs vs e_analysis/results/extra_results.json,
real recomputation for windows (0,5)/(0,20)/(1,20), equal/include flags,
error paths, registry/docs/C non-auto-registration.

Run with MARKET_DB pointing to workspace market.duckdb:
    python agents/checks/verify_extra_agents.py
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

TOOLS = {
    "suspend_resume_study": "suspend_resume",
    "limit_up_study": "limit_up",
    "limit_down_study": "limit_down",
    "extreme_up_study": "extreme_move_pos",
    "extreme_down_study": "extreme_move_neg",
}
DEFAULT_FILES = {
    "suspend_resume_study": ("suspend_resume", "suspend_resume"),
    "limit_up_study": ("limit_up", "limit_up"),
    "limit_down_study": ("limit_down", "limit_down"),
    "extreme_up_study": ("extreme_move_pos", "extreme_move_pos"),
    "extreme_down_study": ("extreme_move_neg", "extreme_move_neg"),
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


def call(name: str, **kw):
    t0 = time.perf_counter()
    raw = TOOL_REGISTRY[name](**kw)
    dt = time.perf_counter() - t0
    TIMINGS[f"{name}{kw if kw else ''}"] = dt
    return json.loads(raw), dt


def close(a, b) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(float(a) - float(b)) <= 1e-9


def main() -> int:
    print("verify_extra_agents.py — t38 supplementary event analysis Agents")
    if not os.environ.get("MARKET_DB"):
        os.environ["MARKET_DB"] = str(PROJECT_ROOT.parents[1] / "market.duckdb")
    ref = json.loads(EXTRA_RESULTS.read_text(encoding="utf-8"))["metrics"]
    names = set(TOOLS)
    check("TOOL_REGISTRY == 24; 5 supplementary tools present; no C agents auto-registered",
          len(TOOL_REGISTRY) == 24 and names <= set(TOOL_REGISTRY)
          and not any(k in TOOL_REGISTRY for k in ("c_ma_backtest", "c_ml_predict", "c_baseline_market")),
          f"n={len(TOOL_REGISTRY)} missing={sorted(names - set(TOOL_REGISTRY))}")

    defaults = {}
    for name, group in TOOLS.items():
        obj, dt = call(name)
        defaults[name] = obj
        m = obj.get("metrics", {})
        p = obj.get("params", {})
        check(f"{name}: 7 fields; finite metrics; universe list[str]; params/default files/event_group",
              set(obj) == {"agent", "as_of", "universe", "params", "metrics", "conclusion", "risk"}
              and obj.get("agent") == name and obj.get("as_of") == "2026-12-11"
              and isinstance(obj.get("universe"), list) and len(obj["universe"]) > 0
              and all(isinstance(x, str) for x in obj["universe"])
              and finite(m) and p.get("event_group") == group
              and p.get("events_file") == f"e_analysis/data/extra_events_{DEFAULT_FILES[name][0]}.csv"
              and p.get("matched_file") == f"e_analysis/data/extra_matched_{DEFAULT_FILES[name][1]}.csv",
              f"dt={dt:.2f}s metrics={len(m)} universe={len(obj.get('universe', []))} files={p.get('events_file')}")
        check(f"{name}: conclusion/risk nonempty; risk states event-study/non-causal limits",
              isinstance(obj.get("conclusion"), str) and len(obj["conclusion"]) > 80
              and isinstance(obj.get("risk"), list) and len(obj["risk"]) >= 5
              and any("因果" in x for x in obj["risk"]),
              f"risk={len(obj.get('risk', []))}")
        exp = ref[group]
        keys = ["att_car_m1_p20", "att_car_m1_p20_se", "att_car_m1_p20_t", "att_car_m1_p20_p",
                "did_coef", "did_se", "did_t", "did_p", "did_n_obs",
                "log_vol_0_p20", "log_vol_0_p20_se", "log_vol_0_p20_t",
                "log_turn_0_p20", "log_turn_0_p20_se", "log_turn_0_p20_t"]
        diffs = {k: (m.get(k), exp.get(k)) for k in keys if not close(m.get(k), exp.get(k))}
        check(f"{name}: default (-1,+20) ATT/SE/t/p, DID, log_vol/log_turn match extra_results (<=1e-9)",
              not diffs, f"diffs={diffs}")
        print(f"  {name}: default {dt:.2f}s")

    # Real window recomputation: 2 groups, (0,5)/(0,20)/(1,20)
    windows = {
        "suspend_resume_study": [(0, 5), (0, 20), (1, 20)],
        "limit_up_study": [(0, 5), (0, 20), (1, 20)],
    }
    for name, wins in windows.items():
        group = TOOLS[name]
        for lo, hi in wins:
            obj, dt = call(name, window=(lo, hi))
            m = obj["metrics"]
            key = f"att_car_{'m1' if lo == -1 else lo}_p{hi}"
            exp = ref[group]
            check(f"{name} window=({lo},{hi}): real recompute att/SE/t match extra_results {key}",
                  close(m.get(key), exp[key])
                  and close(m.get(f"{key}_se"), exp[f"{key}_se"])
                  and close(m.get(f"{key}_t"), exp[f"{key}_t"]),
                  f"dt={dt:.2f}s got={m.get(key)} exp={exp[key]}")
            print(f"  {name} ({lo},{hi}): {dt:.2f}s")

    # equal weighting: compare to extra_results equal ATT
    obj, dt = call("suspend_resume_study", weighting="equal")
    m = obj["metrics"]
    exp = ref["suspend_resume"]
    check("suspend_resume weighting=equal: ATT equals extra_results att_car_m1_p20_equal; equal keys present",
          close(m.get("att_car_20"), exp["att_car_m1_p20_equal"])
          and close(m.get("att_car_20_equal"), exp["att_car_m1_p20_equal"]),
          f"dt={dt:.2f}s got={m.get('att_car_20')} exp={exp['att_car_m1_p20_equal']}")

    # include flags
    obj, dt = call("suspend_resume_study", include_did=False)
    m = obj["metrics"]
    check("include_did=False: did_* metrics absent and ATT unchanged",
          "did_coef" not in m and "did_se" not in m
          and close(m.get("att_car_m1_p20"), ref["suspend_resume"]["att_car_m1_p20"]),
          f"dt={dt:.2f}s metrics={len(m)}")
    obj, dt = call("suspend_resume_study", include_volume=False)
    m = obj["metrics"]
    check("include_volume=False: log_vol/log_turn metrics absent and ATT unchanged",
          all(k not in m for k in ("log_vol_0_p20", "log_vol_0_p20_inv_k",
                                   "log_turn_0_p20", "log_turn_0_p20_inv_k"))
          and close(m.get("att_car_m1_p20"), ref["suspend_resume"]["att_car_m1_p20"]),
          f"dt={dt:.2f}s metrics={len(m)}")

    # error paths (must return error JSON, not raise)
    bad_cases = [
        ("suspend_resume_study", {"weighting": "nope"}),
        ("suspend_resume_study", {"window": (5, -1)}),
        ("suspend_resume_study", {"window": (0, 61)}),
        ("suspend_resume_study", {"events_file": "e_analysis/data/__no_such_extra_events__.csv"}),
        ("suspend_resume_study", {"matched_file": "e_analysis/data/__no_such_extra_matched__.csv"}),
        ("limit_up_study", {"window": "bad"}),
    ]
    failures = []
    for name, kw in bad_cases:
        try:
            o = json.loads(TOOL_REGISTRY[name](**kw))
            if "error" not in o:
                failures.append((name, kw, list(o)[:4]))
        except Exception as exc:  # noqa: BLE001
            failures.append((name, kw, f"raised {type(exc).__name__}: {exc}"))
    check("errors: invalid weighting/window/missing files return {'error':...} without raising", not failures, f"failures={failures}")

    # docs + C not auto-registered
    tools = TOOLS_MD.read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    init = AGENTS_INIT.read_text(encoding="utf-8")
    check("TOOLS/README document 7 E Agents / 24 tools and all 5 default files",
          "TOOL_REGISTRY` 当前 24 项" in tools and "17 数据工具 + 7 分析 Agent" in tools
          and "7 分析 Agent" in readme and "TOOL_REGISTRY=24" in readme
          and all(n in tools for n in TOOLS) and all(n in readme for n in TOOLS)
          and all(f"extra_events_{DEFAULT_FILES[n][0]}.csv" in tools for n in TOOLS)
          and all(f"extra_matched_{DEFAULT_FILES[n][1]}.csv" in tools for n in TOOLS),
          "docs")
    check("C agents are not auto-imported: agents/__init__.py has no analysis_agents_c / c_analysis",
          "analysis_agents_c" not in init and "c_analysis" not in init, "C explicit import only")

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = len(CHECKS) - passed
    print("\n" + "=" * 76)
    print(f"SUMMARY: {passed} PASS / {failed} FAIL / {len(CHECKS)} checks")
    print("timings:", " ".join(f"{k}={v:.2f}s" for k, v in TIMINGS.items()))
    if failed:
        for n, ok, detail in CHECKS:
            if not ok:
                print(f"  FAIL {n}: {detail[:900]}")
    print("=" * 76)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
