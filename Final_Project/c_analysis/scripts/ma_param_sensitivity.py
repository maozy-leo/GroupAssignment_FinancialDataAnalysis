#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""双均线参数敏感性：在网格上比较样本内/样本外 Sharpe，辅助判断过拟合。"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS_DIR, save_json
import c_core

FAST_GRID = [5, 10, 20, 30, 40]
SLOW_GRID = [60, 90, 120, 180, 240]


def main() -> None:
    records = []
    for fast in FAST_GRID:
        for slow in SLOW_GRID:
            if slow <= fast:
                continue
            try:
                payload, _ = c_core.compute_ma_backtest(fast=fast, slow=slow)
            except c_core.ToolInputError as exc:
                records.append({"fast": fast, "slow": slow, "error": str(exc)})
                continue
            metrics = payload["metrics"]
            records.append(
                {
                    "fast": fast,
                    "slow": slow,
                    "is_sharpe": metrics["is_sharpe"],
                    "oos_sharpe": metrics["oos_sharpe"],
                    "sharpe_decay": metrics["sharpe_decay"],
                    "cagr": metrics["cagr"],
                    "max_drawdown": metrics["max_drawdown"],
                    "calmar": metrics["calmar"],
                    "n_days": metrics["n_days"],
                }
            )
    table = pd.DataFrame(records)
    table.insert(0, "topic", "C")
    table.to_csv(
        RESULTS_DIR / "ma_param_sensitivity.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    valid = table[table.get("error").isna()] if "error" in table.columns else table
    summary = {"topic": "C", "fast_grid": FAST_GRID, "slow_grid": SLOW_GRID, "n_pairs": int(len(valid))}
    if len(valid) and "is_sharpe" in valid.columns:
        best = valid.loc[valid["is_sharpe"].idxmax()]
        summary["best_is_pair"] = {"fast": int(best["fast"]), "slow": int(best["slow"])}
        summary["best_is_sharpe"] = float(best["is_sharpe"])
        summary["best_is_pair_oos_sharpe"] = (
            float(best["oos_sharpe"]) if pd.notna(best["oos_sharpe"]) else None
        )
    save_json(RESULTS_DIR / "ma_param_sensitivity.json", summary)
    print(f"参数敏感性完成：{len(valid)} 个有效组合，已保存 results/ma_param_sensitivity.csv")
    if "best_is_sharpe" in summary:
        print(
            f"样本内最优组合 {summary['best_is_pair']}：IS Sharpe={summary['best_is_sharpe']:.3f}，"
            f"OOS Sharpe={summary['best_is_pair_oos_sharpe']}"
        )


if __name__ == "__main__":
    main()
