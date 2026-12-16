#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""运行 20/120 双均线回测，保存结果 JSON、净值/回撤/交易/IS-OOS 明细。"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS_DIR, save_json
import c_core


def _write_dates(frame: pd.DataFrame, path) -> None:
    out = frame.copy()
    out.insert(0, "topic", "C")
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def main() -> None:
    payload, detail = c_core.compute_ma_backtest()
    save_json(RESULTS_DIR / "ma_results.json", payload)

    _write_dates(detail["equity_frame"], RESULTS_DIR / "ma_equity_curve.csv")
    _write_dates(detail["trade_frame"], RESULTS_DIR / "ma_trades.csv")
    _write_dates(detail["is_oos_frame"], RESULTS_DIR / "ma_is_oos.csv")

    metrics_table = pd.DataFrame(
        [{"metric": key, "value": value} for key, value in payload["metrics"].items()]
    )
    metrics_table.insert(0, "topic", "C")
    metrics_table.to_csv(
        RESULTS_DIR / "ma_metrics_table.csv", index=False, encoding="utf-8", lineterminator="\n"
    )

    print(payload["conclusion"])
    print(
        "已保存 results/ma_results.json、ma_equity_curve.csv、ma_trades.csv、"
        "ma_is_oos.csv、ma_metrics_table.csv"
    )


if __name__ == "__main__":
    main()
