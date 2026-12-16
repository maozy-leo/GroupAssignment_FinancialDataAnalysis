#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""运行未来 5 日方向预测，保存结果 JSON、逐折指标、逐折预测与特征面板。"""
from __future__ import annotations

import pandas as pd

from _common import RESULTS_DIR, save_json
import c_core


def _write_dates(frame: pd.DataFrame, path) -> None:
    out = frame.copy()
    out.insert(0, "topic", "C")
    for col in ("date", "train_end_date", "test_start_date", "test_end_date"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def main() -> None:
    payload, detail = c_core.compute_ml_predict()
    save_json(RESULTS_DIR / "ml_results.json", payload)
    save_json(RESULTS_DIR / "ml_latest.json", {
        "topic": "C",
        **detail["latest"],
        "metrics": payload["metrics"],
        "params": payload["params"],
        "conclusion": payload["conclusion"],
    })

    _write_dates(detail["fold_metrics"], RESULTS_DIR / "ml_fold_metrics.csv")
    _write_dates(detail["fold_predictions"], RESULTS_DIR / "ml_fold_predictions.csv")
    _write_dates(detail["feature_panel"], RESULTS_DIR / "ml_features.csv")

    metrics_table = pd.DataFrame(
        [{"metric": key, "value": value} for key, value in payload["metrics"].items()]
    )
    metrics_table.insert(0, "topic", "C")
    metrics_table.to_csv(
        RESULTS_DIR / "ml_metrics_table.csv", index=False, encoding="utf-8", lineterminator="\n"
    )

    print(payload["conclusion"])
    print(
        "已保存 results/ml_results.json、ml_latest.json、ml_fold_metrics.csv、"
        "ml_fold_predictions.csv、ml_features.csv、ml_metrics_table.csv"
    )


if __name__ == "__main__":
    main()
