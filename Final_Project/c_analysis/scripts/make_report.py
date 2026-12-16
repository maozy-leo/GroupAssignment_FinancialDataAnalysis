#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 【C 选题】量化策略与机器学习 —— 本文件属于 C 选题，不是 E 选题
"""根据 results/* 与 data/* 生成 Markdown 报告（数字全部来自结果文件）。"""
from __future__ import annotations

import re

import pandas as pd

from _common import REPORTS_DIR, RESULTS_DIR, load_json


def P(value, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}%}"


def N(value, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def metric_table(rows: list[tuple[str, str]]) -> str:
    lines = ["| 指标 | 数值 |", "|---|---:|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


def main() -> None:
    summary = load_json(REPORTS_DIR.parent / "data" / "data_summary.json")
    baseline = load_json(RESULTS_DIR / "baseline_results.json")
    ma = load_json(RESULTS_DIR / "ma_results.json")
    ml = load_json(RESULTS_DIR / "ml_results.json")
    latest = load_json(RESULTS_DIR / "ml_latest.json")
    sensitivity = pd.read_csv(RESULTS_DIR / "ma_param_sensitivity.csv")
    sensitivity_summary = load_json(RESULTS_DIR / "ma_param_sensitivity.json")

    bm = baseline["metrics"]
    mm = ma["metrics"]
    lm = ml["metrics"]

    valid = sensitivity[sensitivity.get("error").isna()] if "error" in sensitivity.columns else sensitivity
    oos_positive = int((valid["oos_sharpe"] > 0).sum()) if "oos_sharpe" in valid.columns else 0
    n_pairs = int(len(valid))
    best_is = valid.loc[valid["is_sharpe"].idxmax()] if n_pairs else None
    best_oos = valid.loc[valid["oos_sharpe"].idxmax()] if n_pairs else None

    verify_text = ""
    verify_path = REPORTS_DIR / "verify_report.md"
    if verify_path.exists():
        verify_text = verify_path.read_text(encoding="utf-8")
    match = re.search(r"复核结果：\*\*(\d+) PASS / (\d+) FAIL\*\*", verify_text)
    verify_line = (
        f"{match.group(1)} PASS / {match.group(2)} FAIL（详见 `verify_report.md`）"
        if match
        else "见 `verify_report.md`"
    )

    # ---------------- 主报告 ----------------
    main = f"""# C 选题：量化策略与机器学习——50ETF 双均线回测与方向预测

- **选题**：C 量化策略与机器学习（专题 10、11）
- **标的**：`510050.SH`（上证 50ETF）
- **数据**：`data/price_510050.csv`（由课程真实快照 `data/etf_510050_daily.csv` 清洗；前复权；真实数据，非模拟）
- **区间**：{summary['date_start']} ~ {summary['date_end']}，共 {summary['rows']} 个交易日
- **报告生成**：`scripts/make_report.py`；以下数字均来自 `results/*.json` / `results/*.csv`

## 摘要

本报告完成 C 选题的两项核心分析：**20/120 双均线策略回测**（含佣金、印花税、滑点）与**未来 5 日涨跌方向预测**（walk-forward 时序交叉验证）。另外提供通用基线（区间收益、年化波动、最大回撤）与双均线参数敏感性分析。

{summary['date_start']}~{summary['date_end']} 期间，50ETF 买入持有累计收益 **{P(bm['cum_return'])}**、年化波动 **{P(bm['ann_vol'])}**、最大回撤 **{P(bm['max_drawdown'])}**。20/120 双均线在全样本上 CAGR **{P(mm['cagr'])}**、Sharpe **{N(mm['sharpe'])}**、最大回撤 **{P(mm['max_drawdown'])}**、Calmar **{N(mm['calmar'])}**；样本内 Sharpe **{N(mm['is_sharpe'])}**，样本外 Sharpe **{N(mm['oos_sharpe'])}**，样本外明显转负，**提示存在过拟合/不稳健**。参数网格 {n_pairs} 组中仅 {oos_positive} 组样本外 Sharpe 为正；样本内最优组合 {int(best_is['fast'])}/{int(best_is['slow'])} 的样本外 Sharpe 为 {N(best_is['oos_sharpe'])}，进一步不支持“样本内有效即样本外有效”的判断。

ML 方向预测在 {lm['n_folds']} 折 walk-forward 中 AUC = **{N(lm['auc'])} ± {N(lm['auc_std'])}**、F1 = **{N(lm['f1'])}**、准确率 = **{N(lm['accuracy'])}**；F1/准确率低于“全猜涨/永远猜多数类”的简单基准（F1 {N(lm['baseline_f1'])}、准确率 {N(lm['baseline_accuracy'])}）。AUC 略高于 0.5，但阈值分类没有超过基准，**不能把 AUC 的统计区分度直接当作可交易信号**。

## 1. 数据说明

{metric_table([
    ("标的", "510050.SH（50ETF）"),
    ("数据来源", "课程真实数据快照 `data/etf_510050_daily.csv`"),
    ("数据状态", "真实（前复权日线），非模拟"),
    ("区间 / 行数", f"{summary['date_start']} ~ {summary['date_end']} / {summary['rows']}"),
    ("字段", ", ".join(summary['fields'])),
    ("缺失值", "见 `data/data_summary.json`；各字段空值计数均为 0"),
])}

- 原始数据为 50ETF 日线（日期、开高低收、成交量、成交额），课程 README 写明为**真实数据快照**，ETF 日线为**前复权**行情；
- `adj_close` 取 `close`（前复权），收益、波动与回测均使用 `adj_close`；
- 数据清洗由 `scripts/build_data.py` 完成，输出 `data/price_510050.csv`；
- 数据截止 2026-10-26；C 部分不修改 E 的 `e_analysis/` 与 `agents/analysis_agents.py`。

## 2. 方法

### 2.1 通用基线

直接基于 `adj_close` 计算：区间累计收益、年化波动（日收益标准差 × √252）、最大回撤（净值/历史峰值 − 1）。停牌日按 0 收益处理。

### 2.2 20/120 双均线策略

- 信号：快线 `MA20` 高于慢线 `MA120` 时持有（1），否则空仓（0）；
- **防止前视**：t 日的持仓严格使用 t−1 日收盘产生的信号（`shift(1)`）；
- 交易成本：买入/卖出均计佣金 {P(ma['params']['commission'], 4)} 与滑点 {P(ma['params']['slippage'], 4)}，卖出另计印花税 {P(ma['params']['stamp_duty'], 4)}；调仓成本计入发生调仓的当日；
- 预热：慢线 120 天预热，预热后开始计算净值与指标；
- 指标：CAGR、年化波动、Sharpe（年化无风险利率 {P(ma['params']['risk_free'], 1)}）、最大回撤、Calmar、换手率与持仓比例；
- 过拟合检验：按时间前 {P(ma['params']['is_ratio'], 0)} / 后 {(1-ma['params']['is_ratio']):.0%} 切分样本内外，比较 Sharpe、CAGR、最大回撤；并做参数敏感性网格。

### 2.3 时序交叉验证的涨跌预测

- 特征（仅使用 t 日及之前）：`ret_1`、`ret_5`、`ret_20`、`vol_20`、`ma_dev_20`、`vol_ratio_20`；
- 标签：未来 {ml['params']['horizon']} 个交易日收益 > 0 记为 1；
- 模型：L2 逻辑回归（numpy 自实现 IRLS/Newton，确定性、可复算）；
- 时序 CV：扩张窗口 walk-forward，{ml['params']['n_splits']} 折；每折训练最后一日与测试第一日之间留出 `horizon` 天的 purge gap，防止重叠标签泄漏；
- 指标：AUC、F1（阈值 0.5）、准确率，并与“全猜涨 / 永远猜多数类”的简单基准比较；
- 最新预测：用全部有标签样本重训模型，对 {latest['date']} 给出未来 {ml['params']['horizon']} 日上涨概率 {P(latest['proba_up'], 1)}；该预测未经样本外验证。

### 2.4 参数敏感性（稳健性）

对 fast ∈ {sensitivity_summary['fast_grid']}、slow ∈ {sensitivity_summary['slow_grid']} 做网格，共 {n_pairs} 个有效组合，比较样本内/样本外 Sharpe。参数网格仅用于稳健性说明，**不是**用来在全样本上挑选“最优参数”。

## 3. 结果

### 3.1 50ETF 基线

{metric_table([
    ("区间累计收益", P(bm['cum_return'])),
    ("年化波动", P(bm['ann_vol'])),
    ("最大回撤", P(bm['max_drawdown'])),
    ("交易日数", str(bm['n_days'])),
])}

### 3.2 20/120 双均线回测

{metric_table([
    ("全样本 CAGR", P(mm['cagr'])),
    ("年化波动", P(mm['ann_vol'])),
    ("Sharpe", N(mm['sharpe'])),
    ("最大回撤", P(mm['max_drawdown'])),
    ("Calmar", N(mm['calmar'])),
    ("累计换手（仓位单位）", N(mm['turnover_total'])),
    ("年化换手", N(mm['turnover_annual'])),
    ("交易次数", str(mm['n_trades'])),
    ("平均持仓比例", P(mm['exposure'])),
    ("样本内 Sharpe", N(mm['is_sharpe'])),
    ("样本外 Sharpe", N(mm['oos_sharpe'])),
    ("样本内 / 样本外交易日", f"{mm['is_days']} / {mm['oos_days']}"),
    ("买入持有 CAGR", P(mm['buy_hold_cagr'])),
    ("买入持有 Sharpe", N(mm['buy_hold_sharpe'])),
    ("相对买入持有超额 CAGR", P(mm['excess_cagr'])),
])}

![双均线净值 vs 买入持有](../figures/ma_equity_vs_buyhold.png)

![双均线回撤](../figures/ma_drawdown.png)

![样本内 vs 样本外](../figures/ma_is_oos_comparison.png)

### 3.3 涨跌预测

{metric_table([
    ("AUC", f"{N(lm['auc'])} ± {N(lm['auc_std'])}"),
    ("F1", f"{N(lm['f1'])} ± {N(lm['f1_std'])}"),
    ("准确率", N(lm['accuracy'])),
    ("上涨样本占比", N(lm['base_rate'])),
    ("多数类基准准确率", N(lm['baseline_accuracy'])),
    ("全猜涨基准 F1", N(lm['baseline_f1'])),
    ("有效样本数", str(lm['n_samples'])),
    ("折数", str(lm['n_folds'])),
    (f"最新 5 日上涨概率（{latest['date']}）", P(latest['proba_up'], 1)),
])}

![逐折 AUC/F1](../figures/ml_auc_f1_by_fold.png)

![ML 指标 vs 基准](../figures/ml_metrics_vs_baseline.png)

### 3.4 参数敏感性

- 有效组合：{n_pairs} 组；
- 样本内 Sharpe 范围：{N(valid['is_sharpe'].min())} ~ {N(valid['is_sharpe'].max())}；
- 样本外 Sharpe 范围：{N(valid['oos_sharpe'].min())} ~ {N(valid['oos_sharpe'].max())}；
- 样本外 Sharpe 为正的组合：{oos_positive} / {n_pairs}；
- 样本内最优组合 **{int(best_is['fast'])}/{int(best_is['slow'])}**：IS Sharpe **{N(best_is['is_sharpe'])}**，OOS Sharpe **{N(best_is['oos_sharpe'])}**；
- 样本外最优组合 **{int(best_oos['fast'])}/{int(best_oos['slow'])}**：IS Sharpe **{N(best_oos['is_sharpe'])}**，OOS Sharpe **{N(best_oos['oos_sharpe'])}**。

![参数敏感性热力图](../figures/ma_param_sensitivity_heatmap.png)

## 4. 过拟合与稳健性判断

**双均线**：20/120 的样本内 Sharpe {N(mm['is_sharpe'])}，样本外 Sharpe {N(mm['oos_sharpe'])}，衰减 {N(mm['sharpe_decay'])}；参数网格中仅 {oos_positive}/{n_pairs} 组样本外 Sharpe 为正，且样本内最优组合的样本外 Sharpe 为 {N(best_is['oos_sharpe'])}。因此，**不能认为 20/120 双均线在样本外仍然有效；结果更像参数/样本依赖，存在过拟合或不稳健的风险**。同时，全样本 Sharpe {N(mm['sharpe'])} 本身也不高于 0，策略没有明显优势。

**ML**：walk-forward AUC {N(lm['auc'])} 高于 0.5，说明特征对“未来 5 日涨跌排序”有一定区分度；但 F1 {N(lm['f1'])}、准确率 {N(lm['accuracy'])} 均低于简单基准（F1 {N(lm['baseline_f1'])}、准确率 {N(lm['baseline_accuracy'])}），0.5 阈值下没有可用分类优势。应把 AUC 看作“统计区分度”，不能直接换算为可盈利交易信号。

**样本量限制**：总数据仅 {summary['rows']} 个交易日（2024-01-02 ~ 2026-10-26），慢线预热后用于双均线的有效样本为 {mm['n_days']} 天；样本外仅 {mm['oos_days']} 天；ML 有效样本 {lm['n_samples']} 条。**所有结论都受短样本限制。**

## 5. 风险与局限

1. **单一标的、短样本**：仅 50ETF 的 {summary['rows']} 个交易日；无法代表其他资产或其他市场阶段。
2. **参数未优化**：20/120 是题目示例固定值，不是在全样本上优化得到的；即便如此样本外也明显衰减，说明策略本身不稳健。
3. **交易成本简化**：仅使用固定费率（佣金/印花税/滑点），未模拟冲击成本、买卖价差、最小交易单位、涨跌停与流动性约束。
4. **停牌与复牌**：本数据为 ETF 日线，停牌日按 0 收益、不调仓处理；预热期空仓，指标从预热后起算。
5. **ML 标签重叠**：5 日标签在时间上重叠；已使用 purge gap，但相邻样本仍高度相关，AUC/F1 可能有较大波动。
6. **ML 特征有限**：仅价量特征，无基本面、行业、市场状态、公告、期权隐含波动率等信息；未考虑交易成本与做空约束。
7. **最新预测未经样本外验证**：{latest['date']} 的 {P(latest['proba_up'], 1)} 上涨概率来自全样本重训模型，只能作为参考。
8. **数据状态**：使用课程真实数据快照，数据截止 2026-10-26；若换用其他数据源，需重新核对真实/缓存/模拟状态与口径。

## 6. 可复现说明

- 数据：`data/etf_510050_daily.csv`（原始快照）→ `data/price_510050.csv`（清洗后）；
- 运行顺序：

```bash
cd <项目根>/c_analysis            # 例如 Final_Project/c_analysis
python scripts/build_data.py
python scripts/run_baseline.py
python scripts/run_ma_backtest.py
python scripts/run_ml_predict.py
python scripts/ma_param_sensitivity.py
python scripts/plot_figures.py
python scripts/verify_c_analysis.py
python scripts/make_report.py
```

- 脚本：`scripts/c_core.py`（计算核心）、`scripts/run_*.py`（运行入口）、`scripts/plot_figures.py`（图）、`scripts/verify_c_analysis.py`（独立复核）、`scripts/make_report.py`（本报告）；
- Agent：`agents/analysis_agents_c.py`，依赖 `scripts/c_core.py`，输出 7 个必需字段 + `topic: C`；
- 独立复核：{verify_line}；
- 环境：Python 3.13，`duckdb / numpy / pandas / matplotlib`（见 `requirements.txt`）。

## 7. 文件清单

| 目录 | 内容 |
|---|---|
| `data/` | 原始 50ETF 快照、清洗后数据、数据摘要 |
| `results/` | 基线/双均线/ML 结果 JSON、净值/交易/逐折指标/预测/参数敏感性 CSV |
| `reports/` | 本报告、双均线摘要、ML 摘要、稳健性、数据说明、复核报告 |
| `figures/` | 6 张分析图 |
| `scripts/` | 数据构建、运行、绘图、复核、报告脚本 |
| `agents/` | 3 个 @tool 分析 Agent |

## 8. 参考

- 课程《金融数据分析导论》期末综合项目（2026 版）选题 C；
- 课程作业数据 `hw3_data/README.md`（50ETF 日线真实数据说明）。
"""

    main_path = REPORTS_DIR / "C_报告.md"
    main_path.write_text(main, encoding="utf-8")

    # ---------------- 双均线摘要 ----------------
    ma_report = f"""# C 选题：20/120 双均线回测摘要

- 标的：`{ma['params']['symbol']}`（50ETF）
- 数据：{summary['date_start']} ~ {summary['date_end']}，{summary['rows']} 个交易日
- 参数：fast={ma['params']['fast']}, slow={ma['params']['slow']}
- 成本：佣金 {P(ma['params']['commission'], 4)}、卖出印花税 {P(ma['params']['stamp_duty'], 4)}、滑点 {P(ma['params']['slippage'], 4)}
- 防前视：`position[t] = signal[t-1]`

{metric_table([
    ("全样本 CAGR", P(mm['cagr'])),
    ("年化波动", P(mm['ann_vol'])),
    ("Sharpe", N(mm['sharpe'])),
    ("最大回撤", P(mm['max_drawdown'])),
    ("Calmar", N(mm['calmar'])),
    ("样本内 Sharpe", N(mm['is_sharpe'])),
    ("样本外 Sharpe", N(mm['oos_sharpe'])),
    ("买入持有 CAGR", P(mm['buy_hold_cagr'])),
    ("买入持有 Sharpe", N(mm['buy_hold_sharpe'])),
])}

**过拟合判断**：样本内 Sharpe {N(mm['is_sharpe'])} → 样本外 {N(mm['oos_sharpe'])}，衰减 {N(mm['sharpe_decay'])}；参数网格 {n_pairs} 组中仅 {oos_positive} 组样本外 Sharpe 为正。结论：**该策略样本外不稳健，存在过拟合/参数依赖风险**。

图：`../figures/ma_equity_vs_buyhold.png`、`../figures/ma_drawdown.png`、`../figures/ma_is_oos_comparison.png`

数据源：`results/ma_results.json`、`results/ma_equity_curve.csv`、`results/ma_trades.csv`、`results/ma_is_oos.csv`。
"""
    (REPORTS_DIR / "ma_backtest_summary.md").write_text(ma_report, encoding="utf-8")

    # ---------------- ML 摘要 ----------------
    ml_report = f"""# C 选题：未来 5 日方向预测摘要

- 标的：`{ml['params']['symbol']}`（50ETF）
- 特征：{', '.join(ml['params']['features'])}
- 标签：{ml['params']['label']}
- 模型：{ml['params']['model']}
- 时序 CV：{ml['params']['cv']}；{ml['params']['n_splits']} 折，每折测试块 {ml['params']['test_block_rows']} 条
- 有效样本：{lm['n_samples']} 条；折内跳过：{lm['n_skipped']}

{metric_table([
    ("AUC", f"{N(lm['auc'])} ± {N(lm['auc_std'])}"),
    ("F1", f"{N(lm['f1'])} ± {N(lm['f1_std'])}"),
    ("准确率", N(lm['accuracy'])),
    ("上涨样本占比", N(lm['base_rate'])),
    ("多数类基准准确率", N(lm['baseline_accuracy'])),
    ("全猜涨基准 F1", N(lm['baseline_f1'])),
    ("最新预测日期", latest['date']),
    ("最新 5 日上涨概率", P(latest['proba_up'], 1)),
])}

**判断**：AUC 高于 0.5，但 F1/准确率低于简单基准；0.5 阈值下没有可用分类优势，不能直接作为交易信号。最新预测未经样本外验证。

图：`../figures/ml_auc_f1_by_fold.png`、`../figures/ml_metrics_vs_baseline.png`

数据源：`results/ml_results.json`、`results/ml_latest.json`、`results/ml_fold_metrics.csv`、`results/ml_fold_predictions.csv`。
"""
    (REPORTS_DIR / "ml_predict_summary.md").write_text(ml_report, encoding="utf-8")

    # ---------------- 稳健性摘要 ----------------
    robust = f"""# C 选题：稳健性——样本内外与参数敏感性

## 1. 样本内 / 样本外（20/120，时间 70/30）

| 区间 | 交易日 | CAGR | Sharpe | 最大回撤 |
|---|---:|---:|---:|---:|
| 样本内 | {mm['is_days']} | {P(mm['is_cagr'])} | {N(mm['is_sharpe'])} | {P(mm['is_max_drawdown'])} |
| 样本外 | {mm['oos_days']} | {P(mm['oos_cagr'])} | {N(mm['oos_sharpe'])} | {P(mm['oos_max_drawdown'])} |

样本外 Sharpe 相对样本内变化：{N(mm['sharpe_decay'])}。

## 2. 参数敏感性

- fast ∈ {sensitivity_summary['fast_grid']}
- slow ∈ {sensitivity_summary['slow_grid']}
- 有效组合：{n_pairs}
- 样本外 Sharpe 为正：{oos_positive}/{n_pairs}
- 样本内最优：{int(best_is['fast'])}/{int(best_is['slow'])}，IS Sharpe {N(best_is['is_sharpe'])}，OOS Sharpe {N(best_is['oos_sharpe'])}
- 样本外最优：{int(best_oos['fast'])}/{int(best_oos['slow'])}，IS Sharpe {N(best_oos['is_sharpe'])}，OOS Sharpe {N(best_oos['oos_sharpe'])}

![参数敏感性](../figures/ma_param_sensitivity_heatmap.png)

**判断**：样本内排序在样本外不能稳定复现；参数网格中多数组合样本外为负。**20/120 的结果不稳健，存在过拟合/参数依赖风险。**
"""
    (REPORTS_DIR / "robustness.md").write_text(robust, encoding="utf-8")

    # ---------------- 数据说明 ----------------
    data_report = f"""# C 选题：数据说明

| 项 | 内容 |
|---|---|
| 标的 | {summary['symbol']}（{summary['name']}） |
| 数据状态 | {summary['data_state']} |
| 来源 | {summary['source']} |
| 原始文件 | `{summary['raw_file']}` |
| 清洗文件 | `{summary['clean_file']}` |
| 区间 / 行数 | {summary['date_start']} ~ {summary['date_end']} / {summary['rows']} |
| 字段 | {', '.join(summary['fields'])} |

## 清洗口径

- 原始数据列：日期、开盘、最高、最低、收盘、成交量、成交额；
- `adj_close` 取 `close`；课程 README 说明该 ETF 日线为前复权行情；
- `tradable` 设为 True；`symbol` 设为 `510050.SH`；
- 删除日期缺失、按日期去重、按日期升序；
- 无空值、无非正收盘价。

## 来源说明

原始文件随课程作业数据提供，配套 `source_README.md` 写明：该文件是 50ETF 日线的**真实数据快照**（2024-01-02 ~ 2026-10-26，679 个交易日，前复权）。本文件夹复制了该原始文件与说明，未修改原文件。
"""
    (REPORTS_DIR / "data_summary.md").write_text(data_report, encoding="utf-8")

    print("已生成：")
    for name in [
        "C_报告.md",
        "ma_backtest_summary.md",
        "ml_predict_summary.md",
        "robustness.md",
        "data_summary.md",
    ]:
        print(" -", REPORTS_DIR / name)


if __name__ == "__main__":
    main()
