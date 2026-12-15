#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t20：生成 exit_st_summary.md，并向 E_报告_摘帽.md 追加“仍 ST 对照组”章节（幂等）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent  # .../Final_Project/e_analysis
DATA_DIR = E_ROOT / "data"
RESULTS_DIR = E_ROOT / "results"
REPORTS_DIR = E_ROOT / "reports"
FIGURES_DIR = E_ROOT / "figures"
sys.stdout.reconfigure(encoding="utf-8")

MARKER = "\n## 8 仍 ST 对照组的稳健性（t20 追加）"
REPORT = REPORTS_DIR / "E_报告_摘帽.md"
SUMMARY = REPORTS_DIR / "exit_st_summary.md"
OUT = RESULTS_DIR / "exit_st_compare.csv"


def pct(x, d=3):
    return f"{float(x) * 100:+.{d}f}%"


def pfmt(p):
    p = float(p)
    if p == 0:
        return "<1e-300"
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


def load_json(name):
    for _d in (RESULTS_DIR, DATA_DIR):
        _p = _d / name
        if _p.exists():
            with open(_p, encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError(f"JSON not found in results/data: {name}")


def main():
    o = load_json("exit_st_results.json")
    m = o["metrics"]
    params = o["params"]
    psm_bal = load_json("psm_exit_st_bal_summary.json")
    psm_st = load_json("psm_exit_st_summary.json")
    sel = psm_bal["selected"]
    bal = sel["balance_metrics"]
    comp = pd.read_csv(OUT)
    table = pd.read_csv(RESULTS_DIR / "exit_st_table.csv")
    car = pd.read_csv(RESULTS_DIR / "exit_st_car_by_event.csv")
    exit_main = load_json("exit_results.json")
    enter = load_json("did_results.json")

    def comp_row(design):
        r = comp[comp["design"] == design].iloc[0]
        return r

    rows_main = comp_row("still_ST_control_t21_V4")
    rows_m = comp_row("main_nonST_control_t16")
    rows_e = comp_row("enter_control_t16")
    rows_os = comp_row("overlap111_still_ST")
    rows_om = comp_row("overlap111_main_nonST")

    def note_line(design, label):
        r = comp_row(design)
        return r

    # SMD table
    smd_rows = []
    for var, v in bal["by_variable"].items():
        smd_rows.append((var, float(v["smd_before"]), float(v["smd_after"])))
    L = []
    A = L.append
    A("## 8 仍 ST 对照组的稳健性（t20 追加）")
    A("")
    A("### 8.1 设计、样本选择与平衡性")
    A("")
    A("**设计**：主方案（t15/t16）对照是事件日同事件日、同行业、**非 ST** 的匹配股；本节改用 **仍 ST（still-ST）对照组**：")
    A("对照在事件日 `is_st=true`、`tradable=true`，且要求 `[T,T+20]` 共 21 行全部 `is_st=true`（即未来 21 个交易日仍 ST）的候选；"
      "其余匹配条件与主方案一致（同事件日+同行业、事件前 ≥250 个价格观测、6 个 T−1 及之前特征完整）。")
    A("")
    A(f"**样本选择**：优先使用 t21 平衡版 `matched_exit_st_bal.csv`。t21 在 13 种匹配变体中选择 "
      f"**{psm_bal['selected_variant']}**：`{sel['rule']}`，"
      f"events={sel['counts']['n_events_matched']}、controls={sel['counts']['n_control_rows']}、rows={sel['counts']['n_matched_rows_total']}、"
      f"k 分布 `{sel['counts']['k_distribution']}`，"
      f"匹配后 6 个可观测特征 **after max|SMD|={bal['max_abs_smd_after']:.6f}（<0.1，达标）**；"
      f"匹配率 {sel['counts']['match_success_rate']*100:.2f}%（{sel['counts']['n_events_matched']}/{sel['counts']['n_events_input']}），"
      f"未匹配 {sel['counts']['n_events_unmatched_total']}（no_control_within_caliper={sel['unmatched_by_reason']['no_control_within_caliper']}、"
      f"no_eligible_control_candidates={sel['unmatched_by_reason']['no_eligible_control_candidates']}）。")
    A("")
    A(f"**t19 strict 基线（未达标，仅背景）**：{psm_st['counts']['n_events_matched']} events / {psm_st['counts']['n_control_rows']} controls / "
      f"{psm_st['counts']['n_matched_rows_total']} rows，k 分布 {psm_st['counts']['k_distribution']}，"
      f"after max|SMD|={psm_st['balance']['max_abs_smd_after']:.6f}（>0.1，未达标；残差最大变量 "
      f"{max(psm_st['balance']['by_variable'].items(), key=lambda kv: abs(kv[1]['smd_after']))[0]}）；"
      "按任务优先级采用 t21 达标版，不采用 t19 strict；t19 broad 变体（173/347/520，after max 0.171436）也不采用。")
    A("")
    A(f"**本样本规模与构成**：events={int(m['n_events'])}、controls={int(m['n_controls'])}、rows={int(m['n_obs'])}、"
      f"treated symbols={int(m['n_symbols'])}、control symbols={int(m['n_control_symbols'])}（存在跨事件复用）、universe={m['n_unique_symbols']}、industries={int(m['n_industries'])}、"
      f"event dates={int(m['n_event_dates'])}、k 分布 1:{int(m['n_k1_events'])}、2:{int(m['n_k2_events'])}、3:{int(m['n_k3_events'])}；"
      f"事件年份 {params['sample_counts']['event_years']}；区间 {params['sample_counts']['event_date_range'][0]}—{params['sample_counts']['event_date_range'][1]}。")
    A(f"全部事件 k=1（1:1），因此 `inv_k` 与 `equal` 权重在本样本中**完全相同**（同为 157 个对照）；"
      f"T−1 停牌 {int(m['n_events_t_minus_1_suspended'])}/{int(m['n_events'])}、T 日可交易 {int(m['n_events_t_tradable'])}/{int(m['n_events'])}；"
      f"T 日一字/接近涨停 {int(m['n_oneprice_limit_T'])} 个、|ret|≥15% 极端 {int(m['n_extreme_T_15'])} 个；匹配窗口缺失收益单元 {int(m['n_missing_return_cells'])} 个。")
    A("")
    A("| 协变量 | SMD before | SMD after |")
    A("|---|---:|---:|")
    for v, b, a in smd_rows:
        A(f"| {v} | {b:+.3f} | {a:+.3f} |")
    A("")
    A("### 8.2 估计结果（默认 [-1,+20]、inv_k、按 treated symbol 聚类 CR1）")
    A("")
    A("| 指标 | 估计 | SE | t | p | n_events/n_controls/n_symbols/n_obs |")
    A("|---|---:|---:|---:|---:|---|")
    A(f"| ATT CAR[-1,+20] inv_k | **{pct(m['att_car_20'])}** | {pct(m['att_car_20_se'])} | {m['t_stat']:.2f} | {pfmt(m['p_value'])} | {int(m['n_events'])}/{int(m['n_controls'])}/{int(m['n_symbols'])}/{int(m['n_obs'])} |")
    A(f"| equal 权重 ATT | {pct(m['att_car_20_equal'])} | {pct(m['att_car_20_equal_se'])} | {m['att_car_20_equal_t']:.2f} | {pfmt(m['att_car_20_equal_p'])} | 同上（k=1，完全一致） |")
    A(f"| pre CAR[-60,-11] | {pct(m['pre_car_m60_m11'])} | {pct(m['pre_car_m60_m11_se'])} | {m['pre_car_m60_m11_t']:.2f} | {pfmt(m['pre_car_m60_m11_p'])} | 同上 |")
    A(f"| pre 归一化 Wald | χ²({int(m['pre_wald_df'])})={m['pre_wald_chi2']:.2f} | — | — | {pfmt(m['pre_wald_p'])} | — |")
    A(f"| pre raw AR 水平 Wald | χ²({int(m['pre_wald_df'])})={m['pre_wald_raw_chi2']:.2f} | — | — | {pfmt(m['pre_wald_raw_p'])} | — |")
    A(f"| 参考日 AR（τ=−1） / 对照 T−1 加权均值 | {pct(m['ar_at_reference_day'])} / {pct(m['control_mean_return_T_minus_1'])} | {pct(m['ar_at_reference_day_se'])} | {m['ar_at_reference_day_t']:.2f} | {pfmt(m['ar_at_reference_day_p'])} | — |")
    A(f"| 临近 pre [-10,-2] 日均原始 AR | {pct(m['near_pre_mean_ar'])} | {pct(m['near_pre_mean_ar_se'])} | {m['near_pre_mean_ar_t']:.2f} | — | — |")
    A(f"| DID 日均效应 inv_k | **{pct(m['did_coef'])}/日** | {pct(m['did_se'])} | {m['did_t']:.2f} | {pfmt(m['did_p'])} | N={int(m['did_n_obs'])}；事件/对照 {int(m['did_n_events'])}/{int(m['did_n_controls'])} |")
    A(f"| equal DID | {pct(m['did_coef_equal'])}/日 | {pct(m['did_se_equal'])} | {m['did_t_equal']:.2f} | {pfmt(m['did_p_equal'])} | 同上（k=1） |")
    A(f"| 异常 log 成交量 [0,+20] | **{m['log_vol_0_p20_inv_k']:+.3f}** | {m['log_vol_0_p20_inv_k_se']:.3f} | {m['log_vol_0_p20_inv_k_t']:.2f} | {pfmt(m['log_vol_0_p20_inv_k_p'])} | n_events={int(m['log_vol_0_p20_inv_k_n_events'])} |")
    A(f"| 异常 log 换手 [0,+20] | **{m['log_turn_0_p20_inv_k']:+.3f}** | {m['log_turn_0_p20_inv_k_se']:.3f} | {m['log_turn_0_p20_inv_k_t']:.2f} | {pfmt(m['log_turn_0_p20_inv_k_p'])} | n_events={int(m['log_turn_0_p20_inv_k_n_events'])} |")
    A(f"| 事件日原始 AR | {pct(m['event_day_ar_mean'])} | {pct(m['event_day_ar_se'])} | {m['event_day_ar_t']:.2f} | {pfmt(m['event_day_ar_p'])} | 归一化系数 {pct(m['event_day_coef'])}（t={m['event_day_coef_t']:.2f}） |")
    A("")
    A("**替代窗口（inv_k；equal 完全相同）**：")
    A("")
    A("| 窗口 | ATT | SE | t | p |")
    A("|---|---:|---:|---:|---:|")
    alt = table[table["section"] == "att_window"]
    for _, r in alt.iterrows():
        if r["weighting"] == "inv_k":
            A(f"| {r['window']} | {pct(r['coef'])} | {pct(r['se'])} | {r['t_stat']:.2f} | {pfmt(r['p_value'])} |")
    A("")
    A("**与主方案/戴帽对比（同一张表）**：")
    A("")
    A("| 设计 | ATT CAR[-1,+20] | SE | t | p | n_events/n_controls/treated symbol | pre CAR (t) | DID/日 (t, p) | 异常 log 量/换手 | 事件日 AR (t) | 来源 |")
    A("|---|---:|---:|---:|---:|---|---:|---|---:|---:|---|")
    for design, lab, src in [
        ("still_ST_control_t21_V4", "仍 ST 对照（t21 V4，主）", "exit_st_results.json"),
        ("main_nonST_control_t16", "非 ST 对照（t16 主方案）", "exit_results.json"),
        ("enter_control_t16", "戴帽（对照为非 ST；t16 戴帽）", "did_results.json"),
        ("overlap111_still_ST", "重叠 111 事件：仍 ST 对照", "exit_st_results.json"),
        ("overlap111_main_nonST", "重叠 111 事件：非 ST 主样本对照", "exit_st_results.json / exit_st_compare.csv（overlap 111 行）"),
    ]:
        r = comp[comp["design"] == design].iloc[0]
        ev = "—" if pd.isna(r["log_vol"]) else f"{r['log_vol']:+.3f}/{r['log_turn']:+.3f}"
        ed = "—" if pd.isna(r["event_day_ar"]) else f"{pct(r['event_day_ar'])} ({r['event_day_t']:.2f})"
        A(f"| {lab} | {pct(r['att_20'])} | {pct(r['att_se'])} | {r['att_t']:.2f} | {pfmt(r['att_p'])} | "
          f"{int(r['n_events'])}/{int(r['n_controls'])}/{int(r['n_symbols'])} | {pct(r['pre_car'])} ({r['pre_t']:.2f}) | "
          f"{pct(r['did_coef'])} ({r['did_t']:.2f}, {pfmt(r['did_p'])}) | {ev} | {ed} | {src} |")
    A("")
    A("### 8.3 对比与解释：两种对照设计各自识别的量")
    A("")
    A("- **仍 ST 对照（本节）**识别的是：摘帽公司相对“同事件日、同行业、事件后 21 个交易日仍 ST 的匹配公司”的差异，即 "
      "**摘帽相对于继续 ST 的效应**。它把“仍 ST”公司的共同冲击/制度状态作为反事实的一部分，但也按未来 21 日是否仍 ST 选择对照，"
      "带有后处理选择/存活偏差；对照不是正常非 ST 公司。")
    A("- **非 ST 对照（t15/t16 主方案）**识别的是：摘帽公司相对“同事件日、同行业、非 ST 匹配股”的差异，即 "
      "**摘帽相对于正常非 ST 匹配股的效应**。这是更常见的“摘帽 vs 非 ST”对比，但对照没有经历 ST 状态/复牌过程。")
    A("- **与戴帽对比**：戴帽研究的对照为非 ST 匹配股，事件是反向状态切换（非 ST→ST）；其 ATT −23.70%、DID −1.207%/日、量能 −0.282/−0.251，"
      "说明戴帽显著负向、缩量。")
    A("")
    A(f"**一致性**：仍 ST 对照与主方案在 **DID 方向/显著性**（{pct(m['did_coef'])}/日，t={m['did_t']:.2f} vs {pct(rows_m['did_coef'])}/日，t={rows_m['did_t']:.2f}）"
      f"和 **量能放大**（{m['log_vol_0_p20_inv_k']:+.3f}/{m['log_turn_0_p20_inv_k']:+.3f} vs {rows_m['log_vol']:+.3f}/{rows_m['log_turn']:+.3f}）上一致；"
      f"event-day AR 也同为正（{pct(m['event_day_ar_mean'])} vs {pct(rows_m['event_day_ar'])}）。")
    A(f"**差异**：累计 CAR 在仍 ST 对照下为 {pct(m['att_car_20'])}（t={m['t_stat']:.2f}，p={m['p_value']:.3f}），明显小于主方案的 {pct(rows_m['att_20'])}（t={rows_m['att_t']:.2f}，p={rows_m['att_p']:.3f}）且不显著。"
      f"原因至少有三层：① **事件样本不同**：t21 只匹配 157/350 个事件，与主样本 229 个事件仅 {int(m['overlap_events_common'])} 个共同事件（仍 ST 样本另有 46 个不在主样本、主样本另有 118 个不在仍 ST 样本）；"
      f"② **对照不同**：在同一 {int(m['overlap_events_common'])} 个事件上，仍 ST 对照 ATT={pct(rows_os['att_20'])}（t={rows_os['att_t']:.2f}，p={rows_os['att_p']:.3f}），"
      f"非 ST 主样本对照 ATT={pct(rows_om['att_20'])}（t={rows_om['att_t']:.2f}，p={rows_om['att_p']:.3f}），二者均不显著，仍 ST 对照略小；"
      "③ **匹配结构/权重**：仍 ST 样本全部 1:1（157 对照、k=1），主方案为 1/k 混合（586 对照、k=36/29/164），加权事件组合不同。"
      "因此不能把主方案 ATT 直接当作“摘帽对任意对照的固定效应”；它依赖对照池与事件样本。")
    A("")
    A("**结论性判断**：仍 ST 对照进一步削弱了“摘帽后短期累计 CAR 为正”的证据（本节 ATT 不显著），但再次确认 DID 为正且显著、量能与换手大幅放大；"
      "与 t16 主方案“CAR 对一字涨停/极端复牌事件敏感、DID/量能更稳健”的结论一致。仍 ST 对照也存在预测未来 ST 状态的选择偏差、仅 6 个可观测协变量平衡、样本覆盖 44.9%、"
      "预趋势 raw/normalized Wald 均拒绝等局限，不能作为更强的因果识别。")
    A("")
    A("### 8.4 局限")
    A("")
    A("- **对照按未来状态选择**：要求对照 [T,T+20] 仍 ST，等价于按未来 21 日状态筛选对照，存在后处理选择/存活偏差；仍 ST 公司的收益/流动性/退市风险与正常非 ST 公司不同，"
      "估计的是“摘帽 vs 仍 ST”，不是总体摘帽效应或“摘帽 vs 正常公司”的唯一反事实。")
    A(f"- **平衡性**：t21 V4 的 6 个协变量 after max|SMD|={bal['max_abs_smd_after']:.3f} 达标，但 t19 strict 基线 after max|SMD|={psm_st['balance']['max_abs_smd_after']:.3f} 未达 0.1"
      f"（最大残差 {max(psm_st['balance']['by_variable'].items(), key=lambda kv: abs(kv[1]['smd_after']))[0]}）；本样本只匹配 {int(m['n_events'])}/{int(m['n_events_file'])}（44.9%），"
      f"未匹配 {int(m['n_unmatched'])} 个；平衡只覆盖 6 个可观测特征，不可观测混杂（盈利趋势、治理、退市/重整、信息泄露）仍在。")
    A(f"- **预趋势/参考日**：pre CAR={pct(m['pre_car_m60_m11'])}（t={m['pre_car_m60_m11_t']:.2f}，p={m['pre_car_m60_m11_p']:.3f}）看似不显著，"
      f"但归一化 pre Wald χ²={m['pre_wald_chi2']:.2f}（p={m['pre_wald_p']:.2e}）与 raw AR 水平 Wald χ²={m['pre_wald_raw_chi2']:.2f}（p={m['pre_wald_raw_p']:.4f}）均拒绝；"
      f"T−1 停牌使参考日 AR={pct(m['ar_at_reference_day'])}（对照 T−1 加权均值 {pct(m['control_mean_return_T_minus_1'])}），near pre 日均 {pct(m['near_pre_mean_ar'])}（t={m['near_pre_mean_ar_t']:.2f}）。"
      "仍 ST 对照的预趋势问题比主方案更强，不能用“pre CAR 不显著”来主张平行趋势成立。")
    A(f"- **CAR 的脆弱性**：本节 CAR 不显著，主方案 CAR 只在 5% 边缘显著且对一字涨停/极端事件（本节 T 日一字/接近涨停 {int(m['n_oneprice_limit_T'])} 个、极端 {int(m['n_extreme_T_15'])} 个）与对照选择敏感；"
      "DID 与量能更稳健，但量能也受 ST/摘帽制度、涨跌停与复牌效应影响，不能单独作为因果证据。")
    A(f"- **其他**：当前样本 {int(m['n_events'])} 事件、{int(m['n_controls'])} 对照、覆盖 {int(m['n_industries'])} 个行业/{int(m['n_event_dates'])} 个事件日，"
      f"事件日期聚集、对照可跨事件复用，日度横截面相关仍可能；匹配窗口缺失收益单元 {int(m['n_missing_return_cells'])} 个；全部事件 k=1 使 equal/inv_k 无法互相验证；"
      "估计为匹配样本内 ATT，不是总体 ATE，不主张绝对因果。")
    A("- **未做/不适用的稳健性**：严格 1:3 子样本不适用（仍 ST 样本全部事件 k=1，已用 equal=inv_k 与替代窗口/111 共同事件敏感性替代）；"
      "未做伪事件日安慰剂（时间有限，alt window 与共同事件重叠分析作为快速敏感性与解释依据）；t19 strict/broad 仅作背景，未作为主样本。")
    A("")
    A("### 8.5 复算与文件")
    A("")
    A("- 脚本：`exit_st_estimate.py`（估计+表+对比+JSON）、`exit_st_report.py`（本摘要与报告追加）、`exit_st_plot.py`（图）；"
      "均只读 `market.duckdb`、`matched_exit_st_bal.csv`、`events_exit.csv`、`exit_results.json`、`did_results.json`、t19/t21 summary；不改既有 E 结果/agents/DB。")
    A("- 输出：`exit_st_results.json`（7 字段；agent=`st_exit_study_st_control`；as_of=2026-12-11；universe=222 个 symbol 的 `list[str]`）、"
      "`exit_st_table.csv`、`exit_st_car_by_event.csv`、`exit_st_event_study_coefs.csv`、`exit_st_compare.csv`、"
      "`exit_st_summary.md`、`../figures/exit_st_parallel_trend.png`；本文件追加于 `E_报告_摘帽.md` 末尾（未改前文）。")
    A("- 两次运行：对同一输入重复运行输出逐字节一致（结果/图/报告由脚本确定型生成；时间不写入结果）。")
    A("")
    section = "\n".join(L) + "\n"
    SUMMARY.write_text(section, encoding="utf-8", newline="\n")
    text = REPORT.read_text(encoding="utf-8")
    if MARKER in text:
        text = text.split(MARKER)[0].rstrip() + "\n\n" + section.lstrip()
    else:
        text = text.rstrip() + "\n\n" + section.lstrip()
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    print(f"[report] exit_st_summary.md written ({len(section)} chars); E_报告_摘帽.md appended (total {len(text)} chars)")


if __name__ == "__main__":
    main()
