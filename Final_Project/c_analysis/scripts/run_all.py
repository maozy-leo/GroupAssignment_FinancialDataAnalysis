#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""一键按顺序运行 C 选题分析的全部脚本。"""
from __future__ import annotations

import subprocess
import sys

from _common import ROOT

STEPS = [
    "build_data.py",
    "run_baseline.py",
    "run_ma_backtest.py",
    "run_ml_predict.py",
    "ma_param_sensitivity.py",
    "plot_figures.py",
    "verify_c_analysis.py",
    "make_report.py",
]


def main() -> int:
    for step in STEPS:
        script = ROOT / "scripts" / step
        print(f"\n===== {step} =====")
        result = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
        if result.returncode != 0:
            print(f"{step} 失败，退出码 {result.returncode}")
            return result.returncode
    print("\n全部脚本完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
