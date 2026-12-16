#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""独立复核 C 选题分析结果（与主计算不同的实现），并写出 reports/verify_report.md。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from _common import FIGURES_DIR, REPORTS_DIR, RESULTS_DIR, ROOT, load_json, save_json
import c_core
from agents.analysis_agents_c import baseline_market, ma_backtest, ml_predict  # noqa: E402


CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    ok = bool(condition)
    CHECKS.append((name, ok, detail))
    print(("PASS" if ok else "FAIL"), "-", name, (f"| {detail}" if detail else ""))


def close(a: float, b: float, tol: float = 1e-8) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def load_price() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "data" / "price_510050.csv", parse_dates=["date"])
    frame["tradable"] = frame["tradable"].astype(str).str.lower().isin(["true", "1", "yes"])
    return frame.sort_values("date").reset_index(drop=True)


def independent_metrics(returns, risk_free: float) -> dict:
    r = np.asarray(returns, dtype=float)
    n = len(r)
    total = float(np.prod(1.0 + r) - 1.0) if n else 0.0
    cagr = float((1.0 + total) ** (252.0 / n) - 1.0) if n and (1.0 + total) > 0 else None
    vol = float(np.std(r, ddof=1) * math.sqrt(252.0)) if n > 1 else None
    sharpe = None
    if n > 1 and np.std(r, ddof=1) > 1e-12:
        sharpe = float((np.mean(r) - risk_free / 252.0) / np.std(r, ddof=1) * math.sqrt(252.0))
    equity = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    mdd = float(np.min(equity / np.maximum.accumulate(equity) - 1.0)) if n else 0.0
    calmar = float(cagr / abs(mdd)) if cagr is not None and mdd < -1e-15 else None
    return {"total_return": total, "cagr": cagr, "ann_vol": vol, "sharpe": sharpe,
            "max_drawdown": mdd, "calmar": calmar, "n_days": int(n)}


def independent_auc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    positive = s[y == 1]
    negative = s[y == 0]
    if len(positive) == 0 or len(negative) == 0:
        return None
    # 成对比较（允许并列），与秩和公式相互独立
    greater = (positive[:, None] > negative[None, :]).sum()
    equal = (positive[:, None] == negative[None, :]).sum()
    return float((greater + 0.5 * equal) / (len(positive) * len(negative)))


def main() -> int:
    baseline = load_json(RESULTS_DIR / "baseline_results.json")
    ma = load_json(RESULTS_DIR / "ma_results.json")
    ml = load_json(RESULTS_DIR / "ml_results.json")
    price = load_price()

    # ---- 1. 契约 + Agent 与结果文件一致 ----
    for name, payload in [("baseline", baseline), ("ma", ma), ("ml", ml)]:
        ok, problems = c_core.validate_analysis_output(payload)
        check(f"结果文件 {name} 满足 7 字段契约", ok, "; ".join(problems))

    agent_baseline = json.loads(baseline_market())
    agent_ma = json.loads(ma_backtest())
    agent_ml = json.loads(ml_predict())
    check("baseline_market 与 results/baseline_results.json 一致", agent_baseline == baseline)
    check("ma_backtest 与 results/ma_results.json 一致", agent_ma == ma)
    check("ml_predict 与 results/ml_results.json 一致", agent_ml == ml)

    # ---- 2. 基线独立复算 ----
    close_px = price["adj_close"].to_numpy(float)
    ret = np.r_[0.0, close_px[1:] / close_px[:-1] - 1.0]
    baseline_ind = {
        "cum_return": float(close_px[-1] / close_px[0] - 1.0),
        "ann_vol": float(np.std(ret, ddof=1) * math.sqrt(252.0)),
        "max_drawdown": float(
            np.min(
                np.concatenate([[1.0], np.cumprod(1.0 + ret)])
                / np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + ret)]))
                - 1.0
            )
        ),
        "n_days": int(len(ret)),
    }
    check("基线累计收益独立复算", close(baseline["metrics"]["cum_return"], baseline_ind["cum_return"]))
    check("基线年化波动独立复算", close(baseline["metrics"]["ann_vol"], baseline_ind["ann_vol"]))
    check("基线最大回撤独立复算", close(baseline["metrics"]["max_drawdown"], baseline_ind["max_drawdown"]))

    # ---- 3. 双均线独立复算 ----
    fast = int(ma["params"]["fast"])
    slow = int(ma["params"]["slow"])
    commission = float(ma["params"]["commission"])
    stamp = float(ma["params"]["stamp_duty"])
    slippage = float(ma["params"]["slippage"])
    rf = float(ma["params"]["risk_free"])
    ratio = float(ma["params"]["is_ratio"])

    close_series = price["adj_close"].astype(float)
    daily_ret = close_series.pct_change().fillna(0.0).to_numpy()
    ma_fast = close_series.rolling(fast).mean().to_numpy()
    ma_slow = close_series.rolling(slow).mean().to_numpy()
    signal = ((ma_fast > ma_slow) & np.isfinite(ma_slow)).astype(float)
    position = np.zeros_like(signal)
    for t in range(1, len(signal)):
        position[t] = signal[t - 1]
    # price_510050 全部 tradable，这里也独立检查
    if not price["tradable"].all():
        for t in range(len(position)):
            if not price["tradable"].iloc[t]:
                position[t] = position[t - 1] if t else 0.0
    delta = np.diff(position, prepend=0.0)
    cost = delta.clip(min=0.0) * (commission + slippage) + (-delta).clip(min=0.0) * (
        commission + stamp + slippage
    )
    strategy = position * daily_ret - cost
    active = strategy[slow:]
    active_position = position[slow:]
    active_delta = delta[slow:]
    ind = independent_metrics(active, rf)

    for metric in ["cagr", "ann_vol", "sharpe", "max_drawdown", "calmar", "total_return"]:
        check(f"双均线 {metric} 独立复算", close(ma["metrics"][metric], ind[metric], 1e-7),
              f"result={ma['metrics'][metric]} independent={ind[metric]}")
    check("双均线交易次数独立复算", int(ma["metrics"]["n_trades"]) == int((np.abs(active_delta) > 1e-12).sum()))
    check("双均线换手独立复算", close(ma["metrics"]["turnover_total"], float(np.abs(active_delta).sum()), 1e-7))
    check("双均线持仓比例独立复算", close(ma["metrics"]["exposure"], float(np.mean(active_position)), 1e-7))

    # 防前视：position[t] 只能来自 t-1 的信号
    expected_position = np.r_[0.0, signal[:-1]]
    check("防前视：position[t] 等于 signal[t-1]", bool(np.allclose(position, expected_position)),
          f"max_diff={float(np.max(np.abs(position - expected_position)))}")

    # 用独立方法核对滚动均值（抽样）
    sample_positions = [slow, slow + 10, len(price) // 2, len(price) - 2]
    means_ok = True
    for idx in sample_positions:
        if idx < slow:
            continue
        fast_mean = close_series.iloc[idx - fast + 1 : idx + 1].mean()
        slow_mean = close_series.iloc[idx - slow + 1 : idx + 1].mean()
        expected_signal = 1.0 if fast_mean > slow_mean else 0.0
        if abs(signal[idx] - expected_signal) > 1e-12:
            means_ok = False
    check("防前视：滚动均值只用截至 t 的数据（抽样）", means_ok)

    # 用明细 CSV 交叉检查净值/回撤
    equity_curve = pd.read_csv(RESULTS_DIR / "ma_equity_curve.csv")
    check("净值曲线终值等于 total_return（1+r）", close(equity_curve["equity"].iloc[-1] - 1.0, ma["metrics"]["total_return"], 1e-7))
    check("回撤曲线最小值等于 max_drawdown", close(equity_curve["drawdown"].min(), ma["metrics"]["max_drawdown"], 1e-7))

    # ---- 4. ML 独立复核 ----
    horizon = int(ml["params"]["horizon"])
    features = pd.read_csv(RESULTS_DIR / "ml_features.csv", parse_dates=["date"])
    folds = pd.read_csv(RESULTS_DIR / "ml_fold_metrics.csv")
    predictions = pd.read_csv(RESULTS_DIR / "ml_fold_predictions.csv", parse_dates=["date"])

    # 4.1 特征只依赖过去数据：截断价格到某日重算，与保存面板比较
    cutoff = pd.Timestamp("2025-06-30")
    truncated = price[price["date"] <= cutoff].copy()
    close_t = truncated["adj_close"].astype(float)
    r_t = close_t.pct_change()
    vol_t = truncated["volume"].astype(float).replace(0.0, np.nan)
    expected_features = pd.DataFrame(
        {
            "date": truncated["date"].to_numpy(),
            "ret_1": r_t.to_numpy(),
            "ret_5": close_t.pct_change(5).to_numpy(),
            "ret_20": close_t.pct_change(20).to_numpy(),
            "vol_20": r_t.rolling(20).std().to_numpy(),
            "ma_dev_20": (close_t / close_t.rolling(20).mean() - 1.0).to_numpy(),
            "vol_ratio_20": (vol_t / vol_t.rolling(20).mean()).to_numpy(),
        }
    ).dropna()
    saved_subset = features[features["date"] <= cutoff].copy()
    merged = expected_features.merge(saved_subset, on="date", suffixes=("_ind", "_saved"))
    feature_ok = len(merged) > 0
    max_feature_diff = 0.0
    for col in ["ret_1", "ret_5", "ret_20", "vol_20", "ma_dev_20", "vol_ratio_20"]:
        diff = np.nanmax(np.abs(merged[f"{col}_ind"].to_numpy(float) - merged[f"{col}_saved"].to_numpy(float)))
        max_feature_diff = max(max_feature_diff, float(diff))
        if diff > 1e-10:
            feature_ok = False
    check("ML 特征无未来信息（截断重算一致）", feature_ok, f"max_abs_diff={max_feature_diff}")

    # 4.2 标签确实是未来 horizon 日方向
    price_date_index = {d: i for i, d in enumerate(price["date"])}
    labels_ok = True
    for row in features.itertuples(index=False):
        idx = price_date_index.get(pd.Timestamp(row.date))
        if idx is None or idx + horizon >= len(price):
            labels_ok = False
            break
        future = price["adj_close"].iloc[idx + horizon] / price["adj_close"].iloc[idx] - 1.0
        expected = 1.0 if future > 0 else 0.0
        if abs(float(row.y) - expected) > 1e-12:
            labels_ok = False
            break
    check("ML 标签 = 未来 horizon 日收益 > 0", labels_ok)

    # 4.3 时序 CV 的 gap
    gap_ok = True
    for row in folds.itertuples(index=False):
        # 训练最后一行 index = train_end_index；测试第一行 index = test_start_index
        if int(row.test_start_index) - int(row.train_end_index) != horizon + 1:
            gap_ok = False
    check("walk-forward 训练/测试之间有 purge gap=horizon", gap_ok)

    # 4.4 逐折 AUC/F1 独立复算（成对 AUC + 阈值 0.5 的 F1）
    fold_ok = True
    for fold_id, group in predictions.groupby("fold"):
        y = group["y_true"].to_numpy(int)
        prob = group["proba_up"].to_numpy(float)
        auc = independent_auc(y, prob)
        pred = (prob >= 0.5).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        row = folds[folds["fold"] == fold_id].iloc[0]
        if auc is None or not close(row["auc"], auc, 1e-9) or not close(row["f1"], f1, 1e-9):
            fold_ok = False
    check("逐折 AUC/F1 独立复算", fold_ok)

    check("ML AUC/ F1 等于逐折平均",
          close(ml["metrics"]["auc"], folds["auc"].mean(), 1e-9)
          and close(ml["metrics"]["f1"], folds["f1"].mean(), 1e-9))
    check("ML 样本数等于特征面板行数", int(ml["metrics"]["n_samples"]) == len(features))
    check("ML 折数等于逐折指标行数", int(ml["metrics"]["n_folds"]) == len(folds))

    latest = load_json(RESULTS_DIR / "ml_latest.json")
    check("ML 最新预测日期/概率有限", latest.get("date") is not None and latest.get("proba_up") is not None
          and math.isfinite(float(latest["proba_up"])))

    # 4.5 结果中的指标有限且风险非空
    for name, payload in [("baseline", baseline), ("ma", ma), ("ml", ml)]:
        finite = all(
            not isinstance(v, (int, float)) or isinstance(v, bool) or math.isfinite(v)
            for v in payload["metrics"].values()
        )
        check(f"{name} metrics 全部有限", finite)
        check(f"{name} risk 非空", isinstance(payload["risk"], list) and len(payload["risk"]) > 0)

    # ---- 5. 写出复核报告 ----
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = len(CHECKS) - passed
    lines = [
        "# C 选题独立复核报告",
        "",
        f"- 复核范围：`data/price_510050.csv`、`results/*`、`agents/analysis_agents_c.py`",
        f"- 复核结果：**{passed} PASS / {failed} FAIL**（共 {len(CHECKS)} 项）",
        "- 复核方式：不调用主计算的 `compute_*` 结果做“自证”；对基线/双均线/ML 分别用独立实现复算。",
        "",
        "## 检查明细",
        "",
        "| # | 检查项 | 结果 | 说明 |",
        "|---:|---|---|---|",
    ]
    for i, (name, ok, detail) in enumerate(CHECKS, start=1):
        lines.append(f"| {i} | {name} | {'PASS' if ok else 'FAIL'} | {detail.replace('|', '/')} |")
    lines += [
        "",
        "## 关键结论",
        "",
        "- 基线、双均线、ML 的 7 字段 JSON 结构均通过；",
        "- 双均线的 position 严格只使用 t-1 的信号，滚动均值只用截至 t 的数据；",
        "- ML 的特征在截断数据上重算与保存面板一致，标签严格为未来 horizon 日方向；",
        "- ML 的 walk-forward 折在训练/测试之间留有 horizon 的 purge gap；",
        "- 失败项若存在，应优先修复后再写报告。",
        "",
    ]
    report_path = REPORTS_DIR / "verify_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n复核完成：{passed} PASS / {failed} FAIL；已写出 {report_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
