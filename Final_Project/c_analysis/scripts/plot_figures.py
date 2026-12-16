#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""生成 C 选题分析图（matplotlib，Agg 后端）。

图：
  ma_equity_vs_buyhold.png       20/120 双均线净值 vs 买入持有
  ma_drawdown.png                双均线策略回撤
  ma_is_oos_comparison.png       样本内/样本外 Sharpe、CAGR、MDD 对比
  ma_param_sensitivity_heatmap.png 参数敏感性热力图（IS/OOS Sharpe）
  ml_auc_f1_by_fold.png          逐折 AUC / F1
  ml_metrics_vs_baseline.png     ML 指标与简单基准对比
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from _common import FIGURES_DIR, RESULTS_DIR, load_json

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def _save(fig, name: str) -> None:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"已生成 {path.name}")


def plot_equity() -> None:
    curve = pd.read_csv(RESULTS_DIR / "ma_equity_curve.csv", parse_dates=["date"])
    metrics = load_json(RESULTS_DIR / "ma_results.json")["metrics"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(curve["date"], curve["equity"], label="20/120 双均线（含成本）", linewidth=1.6)
    ax.plot(curve["date"], curve["buy_hold_equity"], label="买入持有", linewidth=1.2, alpha=0.85)
    oos = curve[curve["segment"] == "OOS"]
    if len(oos):
        split = oos["date"].iloc[0]
        ax.axvline(split, color="gray", linestyle="--", linewidth=1)
        ax.text(split, ax.get_ylim()[1], " 样本外起点", va="top", ha="left", fontsize=9, color="gray")
    ax.set_title(
        f"C 选题 · 50ETF 20/120 双均线净值 vs 买入持有（"
        f"IS Sharpe {metrics['is_sharpe']:.2f} → OOS {metrics['oos_sharpe']:.2f}）"
    )
    ax.set_ylabel("净值（起点=1）")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    _save(fig, "ma_equity_vs_buyhold.png")


def plot_drawdown() -> None:
    curve = pd.read_csv(RESULTS_DIR / "ma_equity_curve.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(curve["date"], curve["drawdown"] * 100, 0, color="#c0392b", alpha=0.35)
    ax.plot(curve["date"], curve["drawdown"] * 100, color="#c0392b", linewidth=1.1)
    ax.set_title("C 选题 · 20/120 双均线策略回撤（%）")
    ax.set_ylabel("回撤（%）")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    _save(fig, "ma_drawdown.png")


def plot_is_oos() -> None:
    metrics = load_json(RESULTS_DIR / "ma_results.json")["metrics"]
    labels = ["Sharpe", "CAGR", "最大回撤"]
    is_values = [metrics["is_sharpe"], metrics["is_cagr"], metrics["is_max_drawdown"]]
    oos_values = [metrics["oos_sharpe"], metrics["oos_cagr"], metrics["oos_max_drawdown"]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, title, is_v, oos_v in zip(axes, labels, is_values, oos_values):
        ax.bar(["样本内", "样本外"], [is_v, oos_v], color=["#2e86c1", "#e67e22"])
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(title)
        ax.grid(alpha=0.25, axis="y")
        for i, value in enumerate((is_v, oos_v)):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=9)
    fig.suptitle("C 选题 · 双均线样本内 vs 样本外")
    fig.tight_layout()
    _save(fig, "ma_is_oos_comparison.png")


def plot_param_heatmap() -> None:
    path = RESULTS_DIR / "ma_param_sensitivity.csv"
    if not path.exists():
        print("未找到 ma_param_sensitivity.csv，跳过参数热力图")
        return
    table = pd.read_csv(path)
    table = table[table.get("error").isna()] if "error" in table.columns else table
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, column, title in zip(
        axes,
        ["is_sharpe", "oos_sharpe"],
        ["样本内 Sharpe", "样本外 Sharpe"],
    ):
        pivot = table.pivot(index="fast", columns="slow", values=column)
        image = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="RdYlGn", vmin=-2, vmax=2)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(i) for i in pivot.index])
        ax.set_xlabel("slow")
        ax.set_ylabel("fast")
        ax.set_title(title)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = pivot.iloc[i, j]
                if pd.notna(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Sharpe")
    fig.suptitle("C 选题 · 20/120 双均线参数敏感性（IS vs OOS Sharpe）")
    _save(fig, "ma_param_sensitivity_heatmap.png")


def plot_ml_folds() -> None:
    folds = pd.read_csv(RESULTS_DIR / "ml_fold_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = folds["fold"].astype(str)
    axes[0].bar(x, folds["auc"], color="#2e86c1")
    axes[0].axhline(0.5, color="red", linestyle="--", linewidth=1, label="随机 AUC=0.5")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("逐折 AUC")
    axes[0].set_xlabel("fold")
    axes[0].legend(frameon=False)
    axes[1].bar(x, folds["f1"], color="#27ae60")
    baseline_f1 = load_json(RESULTS_DIR / "ml_results.json")["metrics"]["baseline_f1"]
    axes[1].axhline(baseline_f1, color="red", linestyle="--", linewidth=1, label="全猜涨 F1")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("逐折 F1")
    axes[1].set_xlabel("fold")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
    fig.suptitle("C 选题 · ML 逐折时序交叉验证指标")
    fig.tight_layout()
    _save(fig, "ml_auc_f1_by_fold.png")


def plot_ml_metrics() -> None:
    metrics = load_json(RESULTS_DIR / "ml_results.json")["metrics"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].bar(["AUC"], [metrics["auc"]], color="#2e86c1")
    axes[0].axhline(0.5, color="red", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("AUC（红线=0.5 随机）")
    axes[1].bar(["模型 F1", "基准 F1"], [metrics["f1"], metrics["baseline_f1"]], color=["#27ae60", "#95a5a6"])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("F1 vs 全猜涨")
    axes[2].bar(
        ["模型准确率", "基准准确率"],
        [metrics["accuracy"], metrics["baseline_accuracy"]],
        color=["#27ae60", "#95a5a6"],
    )
    axes[2].set_ylim(0, 1)
    axes[2].set_title("准确率 vs 多数类")
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
    fig.suptitle("C 选题 · ML 聚合指标与简单基准")
    fig.tight_layout()
    _save(fig, "ml_metrics_vs_baseline.png")


def main() -> None:
    plot_equity()
    plot_drawdown()
    plot_is_oos()
    plot_param_heatmap()
    plot_ml_folds()
    plot_ml_metrics()


if __name__ == "__main__":
    main()
