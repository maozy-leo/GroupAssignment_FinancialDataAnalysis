#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""把 50ETF 原始课程的日线快照清洗为分析用 CSV。

输入：data/etf_510050_daily.csv（课程真实数据快照；前复权）
输出：data/price_510050.csv、data/data_summary.json
"""
from __future__ import annotations

import pandas as pd

from _common import DATA_DIR, save_json
import c_core


def main() -> None:
    raw_path = DATA_DIR / "etf_510050_daily.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"找不到原始数据：{raw_path}")

    frame = pd.read_csv(raw_path, encoding="utf-8-sig")
    frame = c_core.map_csv_columns(frame)

    required = ["date", "open", "high", "low", "close", "volume", "amount"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise ValueError(f"原始 CSV 缺列：{missing}；实际列={list(frame.columns)}")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame[frame["date"].notna()].copy()
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    frame["symbol"] = "510050.SH"
    frame["adj_close"] = frame["close"]  # 课程说明：该 ETF 日线为前复权行情
    frame["tradable"] = True
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    if frame["close"].isna().any() or (frame["close"] <= 0).any():
        raise ValueError("清洗后 close 存在空值或非正值")

    out = frame[
        [
            "date",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
            "amount",
            "tradable",
        ]
    ].copy()
    out["topic"] = "C"
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out_path = DATA_DIR / "price_510050.csv"
    out.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")

    summary = {
        "topic": "C",
        "symbol": "510050.SH",
        "name": "华夏上证50ETF（50ETF）",
        "data_state": "真实（课程真实数据快照，前复权日线）",
        "source": "课程作业数据 hw3_data/etf_510050_daily.csv（附 source_README.md）",
        "raw_file": "data/etf_510050_daily.csv",
        "clean_file": "data/price_510050.csv",
        "rows": int(len(out)),
        "date_start": out["date"].iloc[0],
        "date_end": out["date"].iloc[-1],
        "fields": list(out.columns),
        "null_counts": {col: int(out[col].isna().sum()) for col in out.columns},
        "note": (
            "ETF 日线为前复权行情，adj_close=close；"
            "20/120 双均线与 5 日方向 ML 均使用该数据。"
        ),
    }
    save_json(DATA_DIR / "data_summary.json", summary)
    print(f"已生成 {out_path}（{len(out)} 行，{summary['date_start']}~{summary['date_end']}）")
    print(f"已生成 {DATA_DIR / 'data_summary.json'}")


if __name__ == "__main__":
    main()
