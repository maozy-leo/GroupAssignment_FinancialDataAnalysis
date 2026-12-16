#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""运行基线 Agent，保存 results/baseline_results.json 与基线表。"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS_DIR, save_json
import c_core


def main() -> None:
    payload = c_core.compute_baseline()
    save_json(RESULTS_DIR / "baseline_results.json", payload)
    table = pd.DataFrame(
        [{"metric": key, "value": value} for key, value in payload["metrics"].items()]
    )
    table.insert(0, "topic", "C")
    table.to_csv(RESULTS_DIR / "baseline_table.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(payload["conclusion"])
    print("已保存 results/baseline_results.json、results/baseline_table.csv")


if __name__ == "__main__":
    main()
