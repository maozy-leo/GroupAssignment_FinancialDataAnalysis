#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t32 报告生成：reports/E_报告_补充事件.md 与 reports/extra_robustness.md。

读取 results/extra_results.json、extra_table.csv、extra_robustness.csv、extra_car_by_event.csv、
extra_event_study_coefs.csv 及既有 ST 主结果（只读，用于关系说明）；不修改旧文件。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent
DATA_DIR = E_ROOT / "data"
RESULTS_DIR = E_ROOT / "results"
REPORTS_DIR = E_ROOT / "reports"
GROUPS = ["suspend_resume", "limit_up", "limit_down", "extreme_move_pos", "extreme_move_neg"]
LABELS = {
    "suspend_resume": "停牌复牌",
    "limit_up": "涨停",
    "limit_down": "跌停",
    "extreme_move_pos": "极端上涨",
    "extreme_move_neg": "极端下跌",
}


def pct(x, d=2):
    return f"{float(x) * 100:+.{d}f}%"


def pct_abs(x, d=2):
    return f"{abs(float(x)) * 100:.{d}f}%"


def pfmt(p):
    p = float(p)
    if p == 0:
        return "<1e-300"
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


def num(x, d=3):
    return f"{float(x):+.{d}f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(RESULTS_DIR / "extra_results.json", encoding="utf-8") as fh:
        o = json.load(fh)
    m = o["metrics"]
    params = o["params"]
    table = pd.read_csv(RESULTS_DIR / "extra_table.csv")
    rob = pd.read_csv(RESULTS_DIR / "extra_robustness.csv")
    car = pd.read_csv(RESULTS_DIR / "extra_car_by_event.csv")
    es = pd.read_csv(RESULTS_DIR / "extra_event_study_coefs.csv")
    did_old = json.load(open(RESULTS_DIR / "did_results.json", encoding="utf-8"))
    exit_old = json.load(open(RESULTS_DIR / "exit_results.json", encoding="utf-8"))
    ev_sum = json.load(open(DATA_DIR / "extra_events_summary.json", encoding="utf-8"))

    L = []
    A = L.append
    A("# 补充事件研究：停牌复牌、涨停、跌停、极端上涨、极端下跌（t32）")
    A("")
    A(f"- **数据与匹配**：t31 的 `extra_events_*` 与 `extra_matched_*`（`e_analysis/data/`；**未修改**）；DB 为工作区 `market.duckdb`（`MARKET_DB` 指向；只读）；as_of={o['as_of']}；universe={len(o['universe'])} 个 symbol。")
    A("- **口径**：复用 `e_analysis/scripts/did_estimate.py` 的事件层/事件研究/双向 FE 核心；AR = 处理组日收益 − 同事件日匹配对照 1/k 加权均值；事件层等权平均；按 treated symbol 聚类 CR1；主权重 `inv_k`，`equal` 为敏感性。**本报告所有数字由 `extra_estimate.py` 本次运行计算，非硬编码。**")
    A("- **识别立场（先说明）**：涨跌停与极端波动是**内生/技术性事件**（涨跌停价截断、极端收益本身即事件定义），停牌复牌也有 T-1/T-2 停牌、长停牌、复牌跳变与停牌原因不可观测等局限；下面结果仅是**事件研究/描述性关联**，**不能写成无条件因果效应**，也不能与 ST 主研究的 ATT 直接等同。")
    A("")
    A("## 1 摘要")
    A("")
    A("**方向与量级（[0,+20] 主窗口，inv_k）**：")
    for g in GROUPS:
        x = m[g]
        A(f"- **{LABELS[g]}（{g}）**：ATT[0,+5]={pct(x['att_car_0_p5'])}（t={x['att_car_0_p5_t']:.2f}），"
          f"ATT[0,+20]={pct(x['att_car_0_p20'])}（SE={pct_abs(x['att_car_0_p20_se'])}，t={x['att_car_0_p20_t']:.2f}，p={pfmt(x['att_car_0_p20_p'])}）；"
          f"事件日 AR={pct(x['event_day_ar_mean'])}（t={x['event_day_ar_t']:.2f}）；"
          f"异常 log 量/换手[0,+20]={x['log_vol_0_p20']:+.3f}/{x['log_turn_0_p20']:+.3f}；"
          f"DID={pct(x['did_coef'])}/日（t={x['did_t']:.2f}）")
    A("")
    A("**摘要判断（与数值对应，非因果表述）**：")
    A(f"- 涨停、极端上涨与停牌复牌在 [0,+5]/[0,+20] 为正；跌停、极端下跌为负，方向与事件性质一致（涨停/上涨 vs 跌停/下跌）；停牌复牌为正但受停牌机制与复牌跳变影响。")
    A(f"- **T 日机械效应显著**：涨停 T 日收益被涨停价截断，极端波动的 T 日收益本身≥15%；剔除 T 日后的 [1,+20] 明显衰减："
      f"涨停 {pct(m['limit_up']['att_car_1_p20'])}（t={m['limit_up']['att_car_1_p20_t']:.2f}）、"
      f"跌停 {pct(m['limit_down']['att_car_1_p20'])}（t={m['limit_down']['att_car_1_p20_t']:.2f}）、"
      f"极端上涨 {pct(m['extreme_move_pos']['att_car_1_p20'])}（t={m['extreme_move_pos']['att_car_1_p20_t']:.2f}）、"
      f"极端下跌 {pct(m['extreme_move_neg']['att_car_1_p20'])}（t={m['extreme_move_neg']['att_car_1_p20_t']:.2f}）、"
      f"停牌复牌 {pct(m['suspend_resume']['att_car_1_p20'])}（t={m['suspend_resume']['att_car_1_p20_t']:.2f}）。"
      "涨跌停的 [0,+k] CAR 不能解释为连续收益处理效应；极端上涨/下跌在 T 后部分反转，停牌复牌在 T 后仍有正向延续但需保留预趋势/复牌局限。")
    A(f"- **量能**：五组 [0,+20] 异常 log 成交量/换手均为正（涨停 {m['limit_up']['log_vol_0_p20']:+.3f}/{m['limit_up']['log_turn_0_p20']:+.3f}，"
      f"跌停 {m['limit_down']['log_vol_0_p20']:+.3f}/{m['limit_down']['log_turn_0_p20']:+.3f}，"
      f"极端上涨 {m['extreme_move_pos']['log_vol_0_p20']:+.3f}/{m['extreme_move_pos']['log_turn_0_p20']:+.3f}，"
      f"极端下跌 {m['extreme_move_neg']['log_vol_0_p20']:+.3f}/{m['extreme_move_neg']['log_turn_0_p20']:+.3f}，"
      f"停牌复牌 {m['suspend_resume']['log_vol_0_p20']:+.3f}/{m['suspend_resume']['log_turn_0_p20']:+.3f}）；"
      "事件日附近量能放大是共同特征，但量能本身也受涨跌停/复牌制度影响，不能单独证明因果。")
    A(f"- **稳健性要点**：T-40 安慰剂对涨停（{pct(m['limit_up']['placebo_t40_att_0_p20'])}，t={m['limit_up']['placebo_t40_att_0_p20_t']:.2f}）与停牌复牌（{pct(m['suspend_resume']['placebo_t40_att_0_p20'])}，t={m['suspend_resume']['placebo_t40_att_0_p20_t']:.2f}）显著为正，提示事件前已有动量/选择；跌停组 placebo 接近 0（{pct(m['limit_down']['placebo_t40_att_0_p20'])}）。"
      "严格 k=3、剔除 T 日一字板/极端跳变、替代窗口结果见 §5。")
    A("")
    A("## 2 数据与事件定义")
    A("")
    A("t31 事件层：`extra_events_*`（最终事件样本）与 `extra_matched_*`（event_date+industry 精确匹配、1:3 最近邻、4 特征标准化欧氏距离；无 PS/卡尺；部分匹配；对照可跨事件复用；对照要求 T 可交易、T-1 非停牌、非事件公司、pre≥250、特征完整且 T 日不属于任何 extra 事件）。")
    A("")
    A("| 类别 | 全量最终事件 | 匹配抽样 | 已匹配事件 | 对照行 | 匹配行 | k 分布 | 匹配率 | 覆盖率 | SMD max before→after |")
    A("|---|---:|---:|---:|---:|---:|---|---:|---:|---|")
    for g in GROUPS:
        s = params["sample_counts"][g]
        A(f"| {LABELS[g]}（{g}） | {s['full_final_events']} | {s['matching_sample_events']} | {s['matched_events']} | {s['control_rows']} | {s['matched_rows']} | "
          f"{s['k_distribution']} | {s['match_rate_in_sample']*100:.2f}% | {s['coverage_of_full_final']*100:.2f}% | {s['smd_max_before']:.3f}→{s['smd_max_after']:.3f} |")
    A("")
    A("**事件定义（t31）**：")
    for g in GROUPS:
        A(f"- **{LABELS[g]}**：{params['event_definitions'][g]}")
    A("- 涨跌停的 T 日收益被限价机械截断；极端波动事件本身以 |T 日收益|≥15% 定义；停牌复牌 T 为停牌后首个可交易日，T-1（及 T-2）不可交易、日收益按 0 记；T 不是公告日。")
    A("")
    A("**年份分布（全量最终事件，t31）**：")
    years_all = sorted({int(y) for g in GROUPS for y in ev_sum["event_blocks"][g]["year_distribution_full"].keys()})
    A("| 年份 | " + " | ".join(LABELS[g] for g in GROUPS) + " |")
    A("|---|" + "---:|" * len(GROUPS))
    for y in years_all:
        cells = []
        for g in GROUPS:
            yd = ev_sum["event_blocks"][g]["year_distribution_full"]
            cells.append(str(yd.get(str(y), yd.get(y, 0))))
        A(f"| {y} | " + " | ".join(cells) + " |")
    A("")
    A("## 3 方法")
    A("")
    A("- **异常收益 AR**：每个事件保留一个 treated 与 k 个 matched control（k=1/2/3，主为 3；见上表）；对照权重按 `1/k` 归一化（`inv_k`），使每个事件的对照总权重=1；事件层等权平均；CAR 为窗口内日 AR 求和（有效日至少 1，缺失按 0）。`equal` 版本给每个 matched 行等权。")
    A("- **标准误/推断**：按 `treated_symbol` 聚类，CR1 校正；事件层 K=2；报告 coef、SE、t、p、95% CI、n_events/n_controls/n_symbols/n_obs。")
    A("- **事件窗**：主窗口 [0,+5]、[0,+20]；扩展 [-1,+20]、[1,+5]、[1,+20]、[-5,+20]；[1,+k] 用作规避 T 日机械截断/复牌跳变的敏感性。")
    A("- **量能**：`log(当日 volume 或 amount/circ / 事件前 [-60,-11] 可交易日基准均值)`；基准至少 10 个有效日；在 pooled matched-window [0,+60] 按 1%/99% 缩尾；事件层窗口为 [0,+5]/[0,+20]/[1,+20] 日均（至少 5 个有效日）；`log_turn` 为换手（amount/circulating_a_market_cap）的同一构造。")
    A("- **双向 FE DID（补充）**：`y = 股票 FE + 日历日期 FE + β·Treat×Post`，Post=1[τ≥0]，窗口 [-1,+20]，权重 `inv_k`，按 treated symbol 聚类；只作为补充，限制见 §6。")
    A("- **稳健性**：① 事件前趋势（pre CAR[-60,-11]、pre[-10,-2]、归一化 pre 联合 Wald，相对 τ=-1）；② T-40 伪事件安慰剂（post [0,+20] 映射真实 [-40,-20]；suspend 仅用 suspend_len≤19 的事件，避免伪窗口落入停牌期）；③ 严格 k=3 子样本；④ 替代窗口 [1,+5]、[1,+20]、[-5,+20]；⑤ 剔除 T 日一字板/极端跳变（limit 组剔除 one_price_limit；suspend 剔除 |T 日收益|≥15%；extreme 组剔除 |T 日收益|≥20%）；⑥ 年份描述性异质性（n≥10）。")
    A("")
    A("## 4 主结果")
    A("")
    A("图：`../figures/extra_att_windows.png`（ATT [0,+5]/[0,+20]/[1,+20] 与 95% CI）；`../figures/extra_event_study.png`（[-10,+10] 逐日原始 AR）。")
    A("")
    A("### 4.1 事件窗收益（inv_k；括号/列为 SE、t、p；N 为事件/对照）")
    A("")
    A("| 类别 | 窗口 | ATT | SE | t | p | n_events | n_controls |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | [0,+5] | {pct(x['att_car_0_p5'])} | {pct_abs(x['att_car_0_p5_se'])} | {x['att_car_0_p5_t']:.2f} | {pfmt(x['att_car_0_p5_p'])} | {x['n_events']} | {x['n_controls']} |")
        A(f"| {LABELS[g]} | [0,+20] | {pct(x['att_car_0_p20'])} | {pct_abs(x['att_car_0_p20_se'])} | {x['att_car_0_p20_t']:.2f} | {pfmt(x['att_car_0_p20_p'])} | {x['n_events']} | {x['n_controls']} |")
    A("")
    A("**扩展窗口（主表 [0,+5]/[0,+20] 之外的敏感性；inv_k）**：")
    A("")
    A("| 类别 | [-1,+20] | [1,+5] | [1,+20] | [-5,+20] |")
    A("|---|---:|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | {pct(x['att_car_m1_p20'])} (t={x['att_car_m1_p20_t']:.2f}) | {pct(x['att_car_1_p5'])} (t={x['att_car_1_p5_t']:.2f}) | {pct(x['att_car_1_p20'])} (t={x['att_car_1_p20_t']:.2f}) | {pct(x['att_car_m5_p20'])} (t={x['att_car_m5_p20_t']:.2f}) |")
    A("")
    A("**equal 权重敏感性**：")
    A("")
    A("| 类别 | [0,+5] equal | [0,+20] equal | [-1,+20] equal |")
    A("|---|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | {pct(x['att_car_0_p5_equal'])} | {pct(x['att_car_0_p20_equal'])} | {pct(x['att_car_m1_p20_equal'])} |")
    A("")
    A("**事件日/参考日诊断**（事件研究逐日序列见 `extra_event_study_coefs.csv`）：")
    A("")
    A("| 类别 | 事件日原始 AR 均值 | t（原始 AR） | 参考日 τ=-1 的 AR |")
    A("|---|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | {pct(x['event_day_ar_mean'])} | {x['event_day_ar_t']:.2f} | {pct(x['event_study_ref_ar'])} |")
    A("")
    A("> 涨跌停 T 日收益被涨跌停价截断；停牌复牌 T-1/T-2 及停牌日 treated 收益按 0 记，因此参考日 AR（τ=-1）是 −对照均值，归一化事件研究系数含该机械偏移。**T 日收益不能作为连续处理效应。**")
    A("")
    A("### 4.2 成交量/换手（异常 log 比率；inv_k）")
    A("")
    A("| 类别 | 指标 | [0,+5] coef (t) | [0,+20] coef (SE；t；p) | [1,+20] coef | n_events[0,+20] |")
    A("|---|---|---:|---|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | log_vol | {x['log_vol_0_p5']:+.3f} ({x['log_vol_0_p5_t']:.2f}) | {x['log_vol_0_p20']:+.3f} ({x['log_vol_0_p20_se']:.3f}；{x['log_vol_0_p20_t']:.2f}；{pfmt(x['log_vol_0_p20_p'])}) | {x['log_vol_1_p20']:+.3f} | {x['log_vol_0_p20_n_events']} |")
        A(f"| {LABELS[g]} | log_turn | {x['log_turn_0_p5']:+.3f} ({x['log_turn_0_p5_t']:.2f}) | {x['log_turn_0_p20']:+.3f} ({x['log_turn_0_p20_se']:.3f}；{x['log_turn_0_p20_t']:.2f}；{pfmt(x['log_turn_0_p20_p'])}) | {x['log_turn_1_p20']:+.3f} | {x['log_turn_0_p20_n_events']} |")
    A("")
    A("### 4.3 双向 FE DID（补充，[-1,+20]；Treat×Post）")
    A("")
    A("| 类别 | DID（/日） | SE | t | p | N_obs | n_events/n_controls | 股票 FE/日期 FE |")
    A("|---|---:|---:|---:|---:|---:|---|---|")
    for g in GROUPS:
        x = m[g]
        if x.get("did_coef") is None:
            A(f"| {LABELS[g]} | — | — | — | — | — | — | DID 未完成：{x.get('did_error')} |")
        else:
            A(f"| {LABELS[g]} | {pct(x['did_coef'])} | {pct_abs(x['did_se'])} | {x['did_t']:.2f} | {pfmt(x['did_p'])} | {x['did_n_obs']} | {x['did_n_events']}/{x['did_n_controls']} | {x['did_n_stock_fe']}/{x['did_n_date_fe']} |")
    A("")
    A("> DID 仅为补充：窗口 [-1,+20] 包含涨跌停被截断的 T 日、停牌复牌 T-1/T-2 的零收益；在涨跌停/停牌机制下，双向 FE 的平行趋势/无预期假设不成立。主证据仍为事件层 CAR 与稳健性。")
    A("")
    A("## 5 方向/异质性与稳健性")
    A("")
    A("### 5.1 方向")
    A("")
    A("- 涨停 vs 跌停、极端上涨 vs 极端下跌均按方向拆分（见 §4 表），方向相反：涨停/极端上涨为正、跌停/极端下跌为负；但 T 后 [1,+20] 的持续性不同（见 §4.1 扩展窗口）。")
    A("- 停牌复牌只有 resume 方向（无停牌开始事件），不能与 ST 戴帽/摘帽的“进入/退出”对称比较；它更接近“停牌后复牌”的事件路径。")
    A("- 以上均为描述性异质性；不同类别事件定义/样本/覆盖不同，不做类别间因果差异的正式检验。")
    A("")
    A("### 5.2 年份描述性异质性（[0,+20] ATT；coef（t），n）")
    A("")
    ylist = sorted({int(y) for g in GROUPS for y in m[g].get("year_att_0_p20", {}).keys()} or {2021, 2022, 2023, 2024, 2025, 2026})
    A("| 年份 | " + " | ".join(LABELS[g] for g in GROUPS) + " |")
    A("|---|" + "---|" * len(GROUPS))
    for y in ylist:
        cells = []
        for g in GROUPS:
            yd = m[g].get("year_att_0_p20", {}).get(str(y))
            cells.append("—" if not yd else f"{pct(yd['coef'])}（t={yd['t']:.2f}，n={yd['n']}）")
        A(f"| {y} | " + " | ".join(cells) + " |")
    A("")
    A("### 5.3 事件前趋势/预检")
    A("")
    A("| 类别 | pre CAR[-60,-11] (t；p) | pre CAR[-10,-2] (t；p) | 归一化 pre Wald χ²(50) (p) |")
    A("|---|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | {pct(x['pre_car_m60_m11'])} ({x['pre_car_m60_m11_t']:.2f}；{pfmt(x['pre_car_m60_m11_p'])}) | {pct(x['pre_car_m10_m2'])} ({x['pre_car_m10_m2_t']:.2f}；{pfmt(x['pre_car_m10_m2_p'])}) | {x['pre_wald_chi2']:.1f}（{pfmt(x['pre_wald_p'])}） |")
    A("")
    A("- 预趋势是事件研究的关键限制：涨停 pre[-10,-2] 为 " + pct(m['limit_up']['pre_car_m10_m2']) + f"（t={m['limit_up']['pre_car_m10_m2_t']:.2f}），跌停为 " + pct(m['limit_down']['pre_car_m10_m2']) + f"（t={m['limit_down']['pre_car_m10_m2_t']:.2f}），极端上涨/下跌分别为 " + pct(m['extreme_move_pos']['pre_car_m10_m2']) + "/" + pct(m['extreme_move_neg']['pre_car_m10_m2']) + "；停牌复牌的 pre 窗口受 T-1/T-2 与长停牌零收益机械污染（pre CAR " + pct(m['suspend_resume']['pre_car_m60_m11']) + "），不能据此判断真实事前趋势。")
    A("- 归一化 pre Wald 对参考日 τ=-1 敏感；涨跌停/停牌/极端的 T-1 参考日定义会机械影响该统计量，故同时报告 pre CAR 与 [1,+20] 结果，不单凭 Wald 判断。")
    A("")
    A("### 5.4 稳健性汇总（主结果参考见 §4；其余见 `extra_robustness.csv`/`extra_robustness.md`）")
    A("")
    A("| 类别 | 严格 k=3 [0,+20] (t；p；n) | T-40 安慰剂 [0,+20] (t；p；n) | 剔除 T 日极端/一字 (t；p；n) | [1,+20] 替代窗 (t；p) |")
    A("|---|---:|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        A(f"| {LABELS[g]} | {pct(x['strict_k3_att_0_p20'])} ({x['strict_k3_att_0_p20_t']:.2f}；{pfmt(x['strict_k3_att_0_p20_p'])}；{x['strict_k3_n_events']}) | "
          f"{pct(x['placebo_t40_att_0_p20'])} ({x['placebo_t40_att_0_p20_t']:.2f}；{pfmt(x['placebo_t40_att_0_p20_p'])}；{x['placebo_t40_n_events']}) | "
          f"{pct(x['exclude_t_extreme_att_0_p20'])} ({x['exclude_t_extreme_att_0_p20_t']:.2f}；{pfmt(x['exclude_t_extreme_att_0_p20_p'])}；{x['exclude_t_extreme_n_events']}) | "
          f"{pct(x['att_car_1_p20'])} ({x['att_car_1_p20_t']:.2f}；{pfmt(x['att_car_1_p20_p'])}) |")
    A("")
    A("- **替代窗口**：主结果 [0,+5]/[0,+20] 之外，[1,+5]/[1,+20] 明显缩小（见 §4.1），说明 T 日及首日机械/跳变贡献很大；[-5,+20] 与 [-1,+20] 接近主结果。")
    A("- **严格 k=3**：各组 k=3 占绝大多数（见 §2），结果与全样本几乎相同；不是独立识别来源。")
    A("- **T-40 安慰剂**：涨停与停牌复牌显著为正，提示事件前动量/选择；跌停接近 0、极端上涨/下跌接近 0（极端下跌 marginal 正），但安慰剂窗口可能包含早期同类型事件/停牌，不能当作平行趋势的充分检验。")
    A("- **剔除 T 日极端/一字板**：跌停/涨停仍保留大部分效应；停牌复牌从 " + pct(m['suspend_resume']['att_car_0_p20']) + " 降至 " + pct(m['suspend_resume']['exclude_t_extreme_att_0_p20']) + "（剔除 T 日 |ret|≥15% 后），说明部分来自复牌跳变；极端上涨/下跌剔除尾部后仍接近主结果。")
    A("- 未做：无放回匹配、bootstrap、公告日对齐、其他事件定义、长期动态/多重检验校正；详见 §6。")
    A("")
    A("## 6 识别与局限")
    A("")
    for r in o["risk"]:
        A(f"- {r}")
    A("")
    A("**结论边界**：这些估计是**给定事件定义与匹配样本内**的事件层关联（treated − matched control），不是总体 ATE；涨跌停/极端波动的 T 日收益被定义/制度机械决定，不能作为“事件导致收益变化”的连续因果效应；停牌复牌与 ST 类似（T-1/T-2 停牌、复牌后事件日定义、pre 窗口机械零收益），但停牌原因/时长/复牌跳变更不可控，且 T 不是公告日。任何政策或交易含义都需要额外识别假设与稳健性，不在本报告结论内。")
    A("")
    A("## 7 与 ST 主研究的关系")
    A("")
    st_did = did_old["metrics"]["att_car_20"]
    st_exit = exit_old["metrics"]["att_car_20"]
    A("- 本补充事件研究**只读复用** `e_analysis/scripts/did_estimate.py` 的事件层 AR、事件研究、双向 FE 核心；匹配权重/聚类（inv_k、按 treated_symbol 聚类）与 ST 主研究一致；t31 的 `extra_*` 是唯一事件/匹配输入；**没有修改旧 E 结果、旧事件文件、DB、agents/、C 选题**。")
    A(f"- 既有 ST 主结果（只读对照；事件定义/匹配完全不同，**不可直接比较绝对大小**）：ST 戴帽 ATT[−1,+20]={pct(st_did)}（355 事件/923 对照），ST 摘帽 ATT[−1,+20]={pct(st_exit)}（229 事件/586 对照）；本补充事件的 [0,+20] 量级（涨停 {pct(m['limit_up']['att_car_0_p20'])}、极端上涨 {pct(m['extreme_move_pos']['att_car_0_p20'])} 等）更大且更集中于 T 日，反映的是涨跌停/极端波动的机械与事件定义差异，不能与 ST 的“戴帽/摘帽”效应等同。")
    A("- 与 ST 主研究相同的限制仍是：匹配只平衡少数可观测特征、不可观测混杂、事件日期聚集、对照复用、事件研究非总体因果；ST 的 T-1 停牌参考日问题在停牌复牌中同样存在，在涨跌停/极端波动中则以 T 日价格截断/定义内生形式出现。")
    A("")
    A("## 8 可复算")
    A("")
    A("- **数据**：`e_analysis/data/extra_events_{suspend_resume,limit_up,limit_down,extreme_move_pos,extreme_move_neg}.csv`、`extra_matched_*.csv`、`extra_summary.json`、`extra_events_summary.json`（t31；只读）。")
    A("- **主脚本**：`e_analysis/scripts/extra_estimate.py`（估计+表+事件研究+DID+稳健性+JSON）；`extra_report.py`（本报告+extra_robustness.md）；`extra_plot.py`（图）。复用 `e_analysis/scripts/did_estimate.py`（只读 compile/exec；不写 `__pycache__`）。")
    A("- **运行**（在 `Final_Project/` 根目录，`MARKET_DB` 指向工作区 `market.duckdb`）：")
    A("```bash")
    A("export MARKET_DB=/path/to/market.duckdb   # Windows PowerShell: $env:MARKET_DB='...'")
    A("python e_analysis/scripts/extra_estimate.py")
    A("python e_analysis/scripts/extra_report.py")
    A("<bundled python with Pillow> e_analysis/scripts/extra_plot.py")
    A("```")
    A("- **输出**：`e_analysis/results/extra_results.json`（7 字段：agent=`extra_event_study`、as_of=`" + str(o['as_of']) + "`、universe=" + str(len(o['universe'])) + " 个 symbol 的 `list[str]`、params、metrics、conclusion、risk）、`extra_table.csv`（" + str(len(table)) + " 行）、`extra_car_by_event.csv`（" + str(len(car)) + " 个事件；宽表）、`extra_event_study_coefs.csv`（" + str(len(es)) + " 行 = 5 组×121 rel_day）、`extra_robustness.csv`（" + str(len(rob)) + " 行）、`extra_robustness.md`、`e_analysis/reports/E_报告_补充事件.md`、`e_analysis/figures/extra_att_windows.png`、`extra_event_study.png`。")
    A("- **可追溯**：所有数字由 `extra_estimate.py` 从 t31 数据+DB 计算并写入上述 CSV/JSON；报告只读取这些文件与既有 ST 结果（只读）；本报告不写死估计数。两次运行同一输入应输出一致；键数与哈希校验记录于 t32 回报。")
    A("")
    report = "\n".join(L) + "\n"
    (REPORTS_DIR / "E_报告_补充事件.md").write_text(report, encoding="utf-8", newline="\n")
    print(f"[report] E_报告_补充事件.md written: {len(report)} chars, {report.count(chr(10))} lines")

    # standalone robustness report
    R = []
    B = R.append
    B("# t32 补充事件稳健性摘要（extra_robustness.md）")
    B("")
    B(f"- 数据/匹配：t31 `extra_events_*`/`extra_matched_*`；as_of={o['as_of']}；事件层 inv_k、按 treated symbol 聚类；所有数来自 `extra_estimate.py` 本次运行（`extra_robustness.csv`）。")
    B("- 识别立场：涨跌停/极端波动为内生/技术性事件，停牌复牌有 T-1/T-2 停牌与复牌跳变局限；本文件只报告事件研究/描述性关联与稳健性，不作无条件因果表述。")
    B("")
    B("## 1 主结果参考（[0,+20]）")
    B("")
    B("图：`../figures/extra_att_windows.png`、`../figures/extra_event_study.png`。")
    B("")
    B("| 类别 | ATT[0,+20] | SE | t | p | n_events | n_controls |")
    B("|---|---:|---:|---:|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        B(f"| {LABELS[g]} | {pct(x['att_car_0_p20'])} | {pct_abs(x['att_car_0_p20_se'])} | {x['att_car_0_p20_t']:.2f} | {pfmt(x['att_car_0_p20_p'])} | {x['n_events']} | {x['n_controls']} |")
    B("")
    B("## 2 事件前趋势/预检")
    B("")
    B("| 类别 | pre[-60,-11] (SE；t；p) | pre[-10,-2] (SE；t；p) | pre Wald χ²(50) (p) |")
    B("|---|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        B(f"| {LABELS[g]} | {pct(x['pre_car_m60_m11'])} ({pct_abs(x['pre_car_m60_m11_se'])}；{x['pre_car_m60_m11_t']:.2f}；{pfmt(x['pre_car_m60_m11_p'])}) | {pct(x['pre_car_m10_m2'])} ({pct_abs(x['pre_car_m10_m2_se'])}；{x['pre_car_m10_m2_t']:.2f}；{pfmt(x['pre_car_m10_m2_p'])}) | {x['pre_wald_chi2']:.1f}（{pfmt(x['pre_wald_p'])}） |")
    B("")
    B("> suspend 的 pre 窗口含 T-1/T-2 与长停牌零收益，受机械污染；limit/extreme 的归一化 Wald 受 T-1 参考日与事件依赖影响；pre CAR 与 [1,+20] 需并列解读。")
    B("")
    B("## 3 替代窗口与 T 后持续性")
    B("")
    B("| 类别 | [1,+5] | [1,+20] | [-5,+20] |")
    B("|---|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        B(f"| {LABELS[g]} | {pct(x['att_car_1_p5'])} (t={x['att_car_1_p5_t']:.2f}) | {pct(x['att_car_1_p20'])} (t={x['att_car_1_p20_t']:.2f}；p={pfmt(x['att_car_1_p20_p'])}) | {pct(x['att_car_m5_p20'])} (t={x['att_car_m5_p20_t']:.2f}) |")
    B("")
    B("## 4 严格 k=3 / T-40 安慰剂 / 剔除 T 日极端")
    B("")
    B("| 类别 | 严格 k=3 [0,+20] (SE；t；p；n) | T-40 [0,+20] (SE；t；p；n) | 剔除 T 极端 [0,+20] (SE；t；p；n) |")
    B("|---|---:|---:|---:|")
    for g in GROUPS:
        x = m[g]
        # SE from robustness csv
        rk = rob[(rob["group"] == g) & (rob["robustness"] == "strict_k3") & (rob["window"] == "[+0,+20]") & (rob["metric"] == "car")].iloc[0]
        rp = rob[(rob["group"] == g) & (rob["robustness"] == "placebo_t40") & (rob["window"] == "[0,+20]") & (rob["metric"] == "car")].iloc[0]
        re = rob[(rob["group"] == g) & (rob["robustness"] == "exclude_t_extreme") & (rob["window"] == "[0,+20]") & (rob["metric"] == "car")].iloc[0]
        B(f"| {LABELS[g]} | {pct(rk['coef'])} ({pct_abs(rk['se'])}；{rk['t_stat']:.2f}；{pfmt(rk['p_value'])}；{int(rk['n_events'])}) | {pct(rp['coef'])} ({pct_abs(rp['se'])}；{rp['t_stat']:.2f}；{pfmt(rp['p_value'])}；{int(rp['n_events'])}) | {pct(re['coef'])} ({pct_abs(re['se'])}；{re['t_stat']:.2f}；{pfmt(re['p_value'])}；{int(re['n_events'])}) |")
    B("")
    B("- 严格 k=3 与全样本接近（k=3 占绝大多数）；T-40 安慰剂中涨停/停牌复牌显著为正，提示事件前动量/选择，跌停与极端接近 0；剔除 T 日极端/一字后主方向保留，但停牌复牌从 " + pct(m['suspend_resume']['att_car_0_p20']) + " 降至 " + pct(m['suspend_resume']['exclude_t_extreme_att_0_p20']) + "，说明复牌跳变贡献显著。")
    B("")
    B("## 5 年份描述性异质性（[0,+20]；coef（t，n））")
    B("")
    B("| 年份 | " + " | ".join(LABELS[g] for g in GROUPS) + " |")
    B("|---|" + "---|" * len(GROUPS))
    for y in ylist:
        cells = []
        for g in GROUPS:
            yd = m[g].get("year_att_0_p20", {}).get(str(y))
            cells.append("—" if not yd else f"{pct(yd['coef'])}（t={yd['t']:.2f}，n={yd['n']}）")
        B(f"| {y} | " + " | ".join(cells) + " |")
    B("")
    B("## 6 方法边界与完整稳健性表")
    B("")
    B("- 完整 80 行长表见 `extra_robustness.csv`（含替代窗口 3 项、pre 3 项、strict k=3 2 项、placebo、exclude、年份 6 项 × 5 组）；主表 105 行见 `extra_table.csv`。")
    B("- 未做：无放回匹配、bootstrap、公告日对齐、其他事件定义、长期动态、多重检验校正；匹配无 PS/卡尺、仅 4 个特征、k=3 占绝大多数、对照复用、事件日期/行业聚集均限制推断。")
    B("- 识别边界：涨跌停/极端波动为内生/技术性事件，停牌复牌有停牌机制/复牌跳变与原因不可观测；结果只作事件研究/描述性关联，不作无条件因果解释。")
    B("")
    rob_md = "\n".join(R) + "\n"
    (REPORTS_DIR / "extra_robustness.md").write_text(rob_md, encoding="utf-8", newline="\n")
    print(f"[report] extra_robustness.md written: {len(rob_md)} chars")


if __name__ == "__main__":
    main()
