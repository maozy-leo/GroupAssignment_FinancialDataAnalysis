#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 E_报告_摘帽.md（只读 exit_*.csv/json 与 t15 产物；不改既有 E 文件）。"""
from __future__ import annotations

import json
import math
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


def load_json(name):
    for _d in (RESULTS_DIR, DATA_DIR):
        _p = _d / name
        if _p.exists():
            with open(_p, encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError(f"JSON not found in results/data: {name}")


def pct(x, d=3, plus=True, scale=100.0):
    s = f"{x * scale:+.{d}f}%" if plus else f"{x * scale:.{d}f}%"
    return s


def num(x, d=3, plus=False):
    return f"{x:+.{d}f}" if plus else f"{x:.{d}f}"


def pfmt(p):
    if p == 0:
        return "<1e-300"
    if p < 1e-3:
        return f"{p:.3e}"
    return f"{p:.4f}"


o = load_json("exit_results.json")
m = o["metrics"]
params = o["params"]
key = pd.read_csv(RESULTS_DIR / "exit_key_numbers.csv")
rob = pd.read_csv(RESULTS_DIR / "exit_robustness.csv")
het = pd.read_csv(RESULTS_DIR / "exit_heterogeneity.csv")
cmp = pd.read_csv(RESULTS_DIR / "exit_compare_enter_exit.csv")
es = pd.read_csv(RESULTS_DIR / "exit_event_study_coefs.csv")
car_ev = pd.read_csv(RESULTS_DIR / "exit_car_by_event.csv")
ev_sum = load_json("events_exit_summary.json")
psm = load_json("psm_exit_summary.json")
bal = pd.read_csv(DATA_DIR / "balance_exit.csv")
unmatched = pd.read_csv(DATA_DIR / "unmatched_exit.csv")
matched = pd.read_csv(DATA_DIR / "matched_exit.csv")
events = pd.read_csv(DATA_DIR / "events_exit.csv")
lt = psm["counts"]
bc = psm["balance"]

# --- helper lookups ---
def rob_row(section, outcome, weighting=None, sample=None):
    q = rob[(rob["section"] == section) & (rob["outcome"] == outcome)]
    if weighting is not None:
        q = q[q["weighting"] == weighting]
    if sample is not None:
        q = q[q["sample"] == sample]
    return q.iloc[0]


def rob_set(section, outcome, weighting=None):
    q = rob[(rob["section"] == section) & (rob["outcome"] == outcome)]
    if weighting is not None:
        q = q[q["weighting"] == weighting]
    return q


def key_w(lo, hi, w):
    lab = f"[{lo:+d},{hi:+d}]"
    q = key[(key["section"] == "att_window") & (key["window"] == lab) & (key["weighting"] == w)]
    return q.iloc[0]


# pre-trend from event study series
es_inv = es[es["spec"] == "ar_inv_k"].set_index("rel_day")
es_eq = es[es["spec"] == "ar_equal"].set_index("rel_day")
pre_inv = es_inv.loc[-60:-11]
pre_eq = es_eq.loc[-60:-11]
pre_p_lt = int((pre_inv["p_value"] < 0.05).sum())
pre_max_t = float(pre_inv["t_stat"].abs().max())
pre_mean_abs = float(pre_inv["coef"].abs().mean())
pre_eq_p_lt = int((pre_eq["p_value"] < 0.05).sum())

# extreme events details
ext = car_ev[car_ev["extreme_T_15"] == 1].sort_values("ret_day0", ascending=False)
one = car_ev[car_ev["one_price_limit_T"] == 1]
ext_ids = "、".join(f"{r.event_id}（{r.treated_symbol}，T 日 {r.ret_day0*100:+.1f}%）" for r in ext.itertuples())

# event study day 0 from series
d0 = es_inv.loc[0]
d0eq = es_eq.loc[0]

# strict/exclusion rows
strict_att = rob_row("strict_1to3", "car_matched", "inv_k")
strict_pre = rob_row("strict_1to3", "pre_car_m60_m11", "inv_k")
strict_did = rob_row("strict_1to3", "ret", "inv_k")
strict_did_eq = rob_row("strict_1to3", "ret", "equal")

exc = {name: rob_row("exclusion", "car_matched", "inv_k", f"excl_{name}")
       for name in ["extreme_T_15", "oneprice_T", "extreme_or_oneprice_T", "any_susp_post", "ctl_susp_window",
                    "treated_susp_post", "treated_susp_pre", "any_missing_window", "extreme_or_oneprice_or_susp"]}
exc_did = {}
for name in ["extreme_T_15", "oneprice_T", "extreme_or_oneprice_T", "any_susp_post"]:
    exc_did[name] = rob_row("exclusion", "ret", "inv_k", f"excl_{name}")
exc_vol = {}
for name in ["extreme_or_oneprice_T"]:
    for oc in ["log_vol_0_p20", "log_turn_0_p20"]:
        exc_vol[(name, oc)] = rob_row("exclusion", oc, "inv_k", f"excl_{name}")

placebo = rob[rob["section"] == "placebo"].copy()
strict_rows = rob[rob["section"] == "strict_1to3"]
par = rob[rob["section"] == "parallel_trend"]

# === markdown ===
L = []
A = L.append
A("# E 报告（摘帽加分项）：ST 摘帽事件的匹配样本估计、稳健性与戴帽对比")
A("")
A(f"- **数据截止**：{o['as_of']}；**事件**：ST 摘帽（`is_st` 由 true → false 的首个可交易日）；"
  f"**样本**：t15 的 `events_exit.csv`（{len(events)} 个事件）与 `matched_exit.csv`（{m['n_events']} 个匹配事件、"
  f"{m['n_controls']} 个对照、{m['n_obs']} 行、{m['n_symbols']} 个 treated symbol 聚类、universe {len(o['universe'])} 个 symbol）。")
A(f"- **主估计**：事件前 1 日至事件后 20 日（[-1,+20]）匹配超额收益 ATT = **{pct(m['att_car_20'])}**"
  f"（SE={pct(m['att_car_20_se'], 3, False)}，t={m['t_stat']:.2f}，p={pfmt(m['p_value'])}；inv_k）。"
  f"equal 权重 ATT = {pct(m['att_car_20_equal'])}（p={pfmt(m['att_car_20_equal_p'])}）。")
A(f"- 本文所有主结果与 `exit_results.json` 一致；稳健性/异质性/对比数字分别见 `exit_robustness.csv`、`exit_heterogeneity.csv`、`exit_compare_enter_exit.csv`；戴帽对比数字来自既有 `did_results.json`（口径一致、来源已注明）。")
A("")
A("## 摘要")
A("")
A("1. **事件与样本**：按 t15 口径，摘帽事件定义为 `is_st` 由 true 变 false 的首个交易日；事件资格为事件前 ≥250 个交易日、"
  "事件后 ≥60 个交易日、事件日可交易，得到 350 个事件（330 只股票、227 个事件日、64 个行业，2021-03-01 至 2026-08-31）。"
  f"以同事件日、同行业、非 ST 且可交易的股票为对照，按 1:3 最近邻倾向得分匹配（卡尺 0.2×SD(logit PS)），"
  f"{lt['n_events_eligible']} 个 eligible 事件中匹配 {lt['n_events_matched']} 个（{lt['match_success_rate_eligible']*100:.2f}%），"
  f"得到 {lt['n_treated_rows']} 个 treated + {lt['n_control_rows']} 个 control 行（{lt['n_control_rows']/lt['n_treated_rows']:.3f}:1）；"
  f"匹配后 6 个协变量 |SMD| 最大值 {bc['max_abs_smd_after']:.3f}（匹配前 {bc['max_abs_smd_before']:.3f}）。")
A(f"2. **主结果**：窗口 [-1,+20] 的匹配超额收益为 **{pct(m['att_car_20'])}**（SE {pct(m['att_car_20_se'],3,False)}，t={m['t_stat']:.2f}，"
  f"p={pfmt(m['p_value'])}，n={m['n_events']} 事件/{m['n_controls']} 对照/{m['n_symbols']} treated symbol），在 5% 水平边际显著；"
  f"equal 权重为 {pct(m['att_car_20_equal'])}（p={pfmt(m['att_car_20_equal_p'])}）。"
  f"股票 FE + 日历日期 FE 的 DID 日均效应为 {pct(m['did_coef'])}/日（SE {pct(m['did_se'],3,False)}，t={m['did_t']:.2f}，p={pfmt(m['did_p'])}，N={m['did_n_obs']}）。"
  f"异常 log 成交量/换手（[0,+20]）分别为 **{m['log_vol_0_p20_inv_k']:+.3f}**（t={m['log_vol_0_p20_inv_k_t']:.2f}）与 "
  f"**{m['log_turn_0_p20_inv_k']:+.3f}**（t={m['log_turn_0_p20_inv_k_t']:.2f}），量能显著放大。")
A(f"3. **事件日与参考日**：T 日原始异常收益（AR）为 {pct(m['event_day_ar_mean'])}（SE {pct(m['event_day_ar_se'],3,False)}，t={m['event_day_ar_t']:.2f}，"
  f"p={pfmt(m['event_day_ar_p'])}）；相对 τ=-1 的归一化系数为 {pct(m['event_day_coef'])}（t={m['event_day_coef_t']:.2f}，p={pfmt(m['event_day_coef_p'])}）。"
  f"T-1 全部停牌（{m['n_events_t_minus_1_suspended']}/{m['n_events']}），treated 收益记 0；事件前匹配对照在 T-1 的加权均值收益为 "
  f"{pct(m['control_mean_return_T_minus_1'])}，因此参考日 AR = {pct(m['ar_at_reference_day'])}。这会使相对 τ=-1 的系数整体偏移，"
  "解释事件研究时需同时看原始 AR。")
A(f"4. **平行趋势**：事件前 [-60,-11] 匹配 CAR = {pct(m['pre_car_m60_m11'])}（SE {pct(m['pre_car_m60_m11_se'],3,False)}，t={m['pre_car_m60_m11_t']:.2f}，"
  f"p={pfmt(m['pre_car_m60_m11_p'])}）；raw 水平联合 Wald χ²({m['pre_wald_df']})={m['pre_wald_raw_chi2']:.2f}（p={pfmt(m['pre_wald_raw_p'])}），"
  f"不拒绝“事件前逐日原始 AR 均为 0”；但相对 τ=-1 的归一化系数联合 Wald χ²({m['pre_wald_df']})={m['pre_wald_chi2']:.2f}（p={pfmt(m['pre_wald_p'])}）强烈拒绝，"
  f"主要来自参考日 {pct(m['ar_at_reference_day'])} 的偏移（50 个 pre 归一化系数全部 p<0.05，{pre_p_lt}/50）。"
  "结论：**原始 AR 的 pre CAR 不支持明显事前趋势，但参考日偏移使归一化事件研究呈现显著 pre 系数，不能简单宣称平行趋势成立**。")
A(f"5. **稳健性要点**：替代窗口 [-1,+10]、[-5,+20]、[-1,+30] 的 ATT 分别为 "
  f"{pct(key_w(-1,10,'inv_k')['coef'])}、{pct(key_w(-5,20,'inv_k')['coef'])}、{pct(key_w(-1,30,'inv_k')['coef'])}；"
  f"严格 1:3 子样本 ATT={pct(strict_att['coef'])}（p={pfmt(strict_att['p_value'])}），但 DID={pct(strict_did['coef'])}/日（t={strict_did['t_stat']:.2f}，p={pfmt(strict_did['p_value'])}）。"
  f"剔除 T 日 5 个极端事件（|ret|≥15%）后 ATT={pct(exc['extreme_T_15']['coef'])}（p={pfmt(exc['extreme_T_15']['p_value'])}）；"
  f"剔除 32 个一字/接近涨停事件后 ATT={pct(exc['oneprice_T']['coef'])}（p={pfmt(exc['oneprice_T']['p_value'])}）；"
  f"两者都剔除后 ATT={pct(exc['extreme_or_oneprice_T']['coef'])}（p={pfmt(exc['extreme_or_oneprice_T']['p_value'])}），"
  f"但 DID 仍为 {pct(exc_did['extreme_or_oneprice_T']['coef'])}/日（t={exc_did['extreme_or_oneprice_T']['t_stat']:.2f}，p={pfmt(exc_did['extreme_or_oneprice_T']['p_value'])}），"
  f"异常 log 成交量/换手仍为 {exc_vol[('extreme_or_oneprice_T','log_vol_0_p20')]['coef']:+.3f} / {exc_vol[('extreme_or_oneprice_T','log_turn_0_p20')]['coef']:+.3f}。"
  "**摘帽的累计 CAR 结论对一字涨停/极端复牌事件敏感，但日度 DID 与量能放大更稳健。**")
enter_att = float(cmp.loc[cmp.metric == "att_car_m1_p20", "enter_value"].iloc[0])
enter_did = float(cmp.loc[cmp.metric == "did_coef", "enter_value"].iloc[0])
enter_lv = float(cmp.loc[cmp.metric == "log_vol", "enter_value"].iloc[0])
A(f"6. **与戴帽对比**：戴帽（既有 `did_results.json`，355 事件/923 对照）ATT={pct(enter_att)}、"
  f"DID={pct(enter_did)}/日、异常 log 成交量={enter_lv:+.3f}；"
  f"摘帽 ATT={pct(m['att_car_20'])}、DID={pct(m['did_coef'])}/日、异常 log 成交量={m['log_vol_0_p20_inv_k']:+.3f}。"
  "方向相反：戴帽显著负面、摘帽为正但幅度较小且对涨跌停事件敏感；两者量能均发生显著变化（戴帽缩量、摘帽放量）。")
A("")
A("## 1 事件与识别策略")
A("")
A("### 1.1 摘帽事件的定义（t15）")
A("")
A("- 在每只股票的日度记录中按日期升序，`is_st` 由 `true` 变为 `false` 的首个交易日为事件日 T；"
  "要求 `LAG(is_st)=true` 且当前 `is_st=false`，仅保留非首条记录（首条即 ST 的记录不作为摘帽事件）。")
A("- **事件日 T 是停牌后复牌、且首个 `is_st=false` 的可交易日，不是摘帽公告日**（数据不含公告日，公告日可能早于 T）。")
A("- 事件资格：事件前该股票价格表观测数 n_pre≥250（含停牌日）、事件后 n_post≥60、事件日 `tradable=true`；"
  "由 512 个 raw 事件筛选得到 350 个最终事件（330 只股票、227 个事件日、64 个行业；2021-03-01—2026-08-31）。")
A(f"- 事件日诊断（t15，350 个最终事件）：T-1 全部 `tradable=false`（{ev_sum['counts']['n_events_t_minus_1_untradable']}/350），"
  f"T 日全部可交易（{ev_sum['counts']['n_events_event_day_tradable']}/350）；T-1 为停牌开始（T-2 可交易、T-1 停牌）的 348 个，"
  "另有 2 个在 T-2 已停牌。匹配样本 229 个事件同样满足 T-1 停牌与 T 日可交易（见 `exit_results.json` 的 metrics 与 params）。")
A("- 由于 T-1 停牌，事件前一日 treated 收益按 0 记录；这会给相对 τ=-1 的事件研究系数与 [-1,+20] CAR 带来一个机械的“参考日”成分"
  f"（见 §3.4）：当前样本 T-1 对照加权均值收益 {pct(m['control_mean_return_T_minus_1'])}，参考日 AR={pct(m['ar_at_reference_day'])}。")
A("")
A("### 1.2 对照设计与估计口径")
A("")
A("- 对照：与事件公司**同事件日、同行业**、事件日 `is_st=false` 且 `tradable=true`、事件前 ≥250 个价格观测、"
  "6 个事件前特征完整的非 ST 股票；不包含事件公司自身；同一事件内对照不重复，跨事件允许复用（t15 与戴帽 t2 同条件）。")
A("- 倾向得分模型：条件 Logit（事件固定效应），6 个事件前特征 `log_mktcap`、`pe_ttm`、`pb_mrq`、`ret_60`、`vol_60`、`turnover_20`；"
  "特征 1%/99% 缩尾后标准化；1:3 最近邻（按 |logit PS 差|）；卡尺 0.2×SD(logit PS)（t15：SD=3.6183，卡尺值 0.7237）；"
  "卡尺内不足 3 个对照时保留可得对照（部分匹配）。")
A("- 估计核心：复用 `../scripts/did_estimate.py`（按文件路径只读加载并 exec；不修改既有 E 文件、不写 `e_analysis/__pycache__`）。"
  "事件层 AR = treated 日收益 − 匹配对照加权均值（inv_k：每个事件内对照总权重=1；equal：每个 matched 观测等权），事件层等权平均；"
  "标准误按 treated symbol 聚类（CR1）。DID 为股票 FE + 日历日期 FE，post=τ≥0，inv_k/equal 权重，聚类 treated symbol。")
A("- 量能：异常 log 成交量/换手 = log(当日值 / 该股事件前 [-60,-11] 可交易日基准均值)，基准至少 10 个有效日，[0,+20] 日均、1%/99% 缩尾、至少 5 个有效日。")
A("- 事件研究：逐日 AR/系数（τ∈[-60,+60]），同时报告相对 τ=-1 的归一化系数与原始 AR；联合 Wald 分别检验"
  "（i）pre 归一化系数联合为 0（依赖参考日），（ii）pre 原始 AR 联合为 0（不依赖参考日）。")
A("")
A("## 2 数据与样本")
A("")
A("### 2.1 摘帽事件筛选（t15）")
A("")
A("| 步骤 | 事件数 | 累计/说明 |")
A("|---|---:|---|")
A(f"| raw 摘帽事件 | {ev_sum['counts']['n_events_raw']} | {ev_sum['counts']['n_symbols_with_raw_events']} 只股票 |")
A(f"| 事件前 ≥250 个观测 | {ev_sum['counts']['n_events_after_pre250']} | 剔除 {ev_sum['counts']['n_events_dropped_pre_lt_250']} |")
A(f"| 事件后 ≥60 个观测 | {ev_sum['counts']['n_events_after_pre250_post60']} | 剔除 {ev_sum['counts']['n_events_dropped_post_lt_60']} |")
A(f"| 事件日可交易 | {ev_sum['counts']['n_events_final']} | 剔除 {ev_sum['counts']['n_events_dropped_tradable_false']}；最终 {ev_sum['counts']['n_symbols_with_final_events']} 只股票、{ev_sum['counts']['n_event_dates_final']} 个事件日、{ev_sum['counts']['n_industries_final']} 个行业 |")
A("")
by_year_ev = ev_sum["by_year"]
A("按事件年份：")
A("")
A("| 年份 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |")
A("|---|---:|---:|---:|---:|---:|---:|---:|")
A("| 事件数 | " + " | ".join(str(by_year_ev.get(str(y), by_year_ev.get(y, 0))) for y in range(2020, 2027)) + " |")
A("")
A("### 2.2 PSM 匹配结果（t15）")
A("")
A(f"- 输入/eligible：{lt['n_events_input']} / {lt['n_events_eligible']}（无特征或事件日市值缺失事件 0）；匹配成功 {lt['n_events_matched']}，"
  f"未匹配 {lt['n_events_unmatched_total']}（成功率为 eligible 的 {lt['match_success_rate_eligible']*100:.2f}%）。")
A(f"- 未匹配原因：{psm['unmatched_by_reason']['no_control_within_caliper']} 个无卡尺内对照、"
  f"{psm['unmatched_by_reason']['no_eligible_control_candidates']} 个无 eligible 对照候选（EV0027、EV0232）。")
A(f"- 匹配样本：treated {lt['n_treated_rows']} 行、control {lt['n_control_rows']} 行，共 {lt['n_matched_rows_total']} 行；"
  f"control/treated={lt['matching_ratio_controls_per_treated']:.3f}；k 分布 1:36、2:29、3:164（full 1:3 事件 {lt['n_events_full_1_to_3']}、"
  f"partial {lt['n_events_partial']}）；匹配事件 {m['n_events']} 个、treated symbol {m['n_symbols']} 个、"
  f"control symbol {m['n_control_symbols']} 个、universe {m['n_unique_symbols']} 个 symbol、行业 {m['n_industries']} 个、事件日 {m['n_event_dates']} 个。")
A(f"- 匹配样本事件年份：" + "、".join(f"{y} 年 {int((matched.loc[matched.is_treated==1,'year']==y).sum())}" for y in range(2021, 2027)) + "。")
A("")
A("**匹配前后平衡性（`balance_exit.csv`，SMD 以合并标准差计）**")
A("")
A("| 变量 | SMD before | SMD after |")
A("|---|---:|---:|")
for r in bal.itertuples():
    A(f"| {r.variable} | {r.smd_before:+.3f} | {r.smd_after:+.3f} |")
A("")
A(f"- 匹配后 6 个变量 |SMD| 最大值 = **{bc['max_abs_smd_after']:.3f}**（<0.1，all_abs_smd_after_lt_0.1={str(bc['all_abs_smd_after_lt_0.1']).lower()}）；匹配前最大 = {bc['max_abs_smd_before']:.3f}。"
  f"winsorize 辅助口径下 after 最大 {bc['max_abs_smd_after_winsor']:.3f}（`pb_mrq`，>0.1），仅作诊断、不作为匹配目标。")
A(f"- 匹配样本窗口 [-60,+60] 内缺失收益单元 {m['n_missing_return_cells']} 个；T-1 停牌 {m['n_events_t_minus_1_suspended']}/{m['n_events']}，T 日可交易 {m['n_events_t_tradable']}/{m['n_events']}，"
  f"T-2 可交易 {m['n_events_t_minus_2_tradable']}/{m['n_events']}，T-1 为停牌开始 {m['n_events_t_minus_1_suspend_start']}/{m['n_events']}。")
A("")
A("## 3 主结果")
A("")
A("### 3.1 匹配超额收益（事件层 ATT）")
A("")
A("| 指标 | 估计 | SE | t | p | 事件/对照/treated symbol/行 |")
A("|---|---:|---:|---:|---:|---|")
A(f"| CAR[-1,+20] inv_k | **{pct(m['att_car_20'])}** | {pct(m['att_car_20_se'],3,False)} | {m['t_stat']:.2f} | {pfmt(m['p_value'])} | {m['n_events']}/{m['n_controls']}/{m['n_symbols']}/{m['n_obs']} |")
A(f"| CAR[-1,+20] equal | {pct(m['att_car_20_equal'])} | {pct(m['att_car_20_equal_se'],3,False)} | {m['att_car_20_equal_t']:.2f} | {pfmt(m['att_car_20_equal_p'])} | {m['n_events']}/{m['n_controls']}/{m['n_symbols']}/{m['n_obs']} |")
A(f"| pre CAR[-60,-11] inv_k | {pct(m['pre_car_m60_m11'])} | {pct(m['pre_car_m60_m11_se'],3,False)} | {m['pre_car_m60_m11_t']:.2f} | {pfmt(m['pre_car_m60_m11_p'])} | {m['n_events']}/{m['n_controls']}/{m['n_symbols']}/{m['n_obs']} |")
A(f"| pre CAR[-60,-11] equal | {pct(m['pre_car_m60_m11_equal'])} | {pct(m['pre_car_m60_m11_equal_se'],3,False)} | {m['pre_car_m60_m11_equal_t']:.2f} | {pfmt(m['pre_car_m60_m11_equal_p'])} | {m['n_events']}/{m['n_controls']}/{m['n_symbols']}/{m['n_obs']} |")
A("")
A(f"inv_k 估计的 95% CI 为 [{pct(m['ci95_low'])}, {pct(m['ci95_high'])}]。等权（equal）ATT 略小且 p={pfmt(m['att_car_20_equal_p'])}，"
  "说明 5% 显著性依赖权重选择且处于边际（inv_k p=0.0488）；两者方向一致。")
A("")
A("### 3.2 替代窗口")
A("")
A("| 窗口 | inv_k ATT | t | p | equal ATT | t | p |")
A("|---|---:|---:|---:|---:|---:|---:|")
for lo, hi in [(-1, 20), (-1, 10), (-5, 20), (-1, 30), (0, 10), (0, 20), (0, 60), (-10, 20), (-60, 60)]:
    a = key_w(lo, hi, "inv_k"); b = key_w(lo, hi, "equal")
    A(f"| [{lo:+d},{hi:+d}] | {pct(a['coef'])} | {a['t_stat']:.2f} | {pfmt(a['p_value'])} | {pct(b['coef'])} | {b['t_stat']:.2f} | {pfmt(b['p_value'])} |")
A("")
A(f"事件日参考日效应：T-1 停牌使 treated 收益为 0，[-1,+20] CAR 包含 {pct(m['ar_at_reference_day'])} 的参考日负向 AR；"
  f"因此剔除 T-1 的 [0,+20] CAR 为 {pct(key_w(0,20,'inv_k')['coef'])}（p={pfmt(key_w(0,20,'inv_k')['p_value'])}），比 [-1,+20] 高约 "
  f"{pct(key_w(0,20,'inv_k')['coef']-m['att_car_20'])}。窗口在 0 附近结果更大、拖到 +30 后减弱（[-1,+30] p={pfmt(key_w(-1,30,'inv_k')['p_value'])}），"
  "显示效应集中在复牌初期，随后衰减。")
A("")
A("### 3.3 双向固定效应 DID")
A("")
A("| 权重 | 日均效应 | SE | t | p | N | 事件/对照 |")
A("|---|---:|---:|---:|---:|---:|---|")
A(f"| inv_k | **{pct(m['did_coef'])}/日** | {pct(m['did_se'],3,False)} | {m['did_t']:.2f} | {pfmt(m['did_p'])} | {m['did_n_obs']} | {m['did_n_events']}/{m['did_n_controls']} |")
A(f"| equal | {pct(m['did_coef_equal'])}/日 | {pct(m['did_se_equal'],3,False)} | {m['did_t_equal']:.2f} | {pfmt(m['did_p_equal'])} | {m['did_n_obs_equal']} | {m['did_n_events']}/{m['did_n_controls']} |")
A("")
A(f"DID 在股票 FE + 日历日期 FE、post=τ≥0 下显著为正（inv_k {pct(m['did_coef'])}/日，t={m['did_t']:.2f}；equal {pct(m['did_coef_equal'])}/日，t={m['did_t_equal']:.2f}），"
  "与事件层 CAR 方向一致，但并非同一估计量：CAR 是 [-1,+20] 累计水平，DID 是事件窗口内日均处理效应；"
  "DID 对窗口边界与参考日不敏感（不依赖 T-1 归一化），在剔除极端/一字涨停后仍显著（见 §4.4）。")
A("")
A("### 3.4 事件研究与平行趋势")
A("")
A(f"- 事件前 [-60,-11] 匹配 CAR：inv_k {pct(m['pre_car_m60_m11'])}（t={m['pre_car_m60_m11_t']:.2f}，p={pfmt(m['pre_car_m60_m11_p'])}）；"
  f"equal {pct(m['pre_car_m60_m11_equal'])}（t={m['pre_car_m60_m11_equal_t']:.2f}，p={pfmt(m['pre_car_m60_m11_equal_p'])}）。"
  "事件前累计原始异常收益接近 0 且不显著。")
A(f"- 但相对 τ=-1 的逐日系数联合 Wald：inv_k χ²(50)={m['pre_wald_chi2']:.2f}（p={pfmt(m['pre_wald_p'])}）、equal χ²(50)={m['pre_wald_equal_chi2']:.2f}（p={pfmt(m['pre_wald_equal_p'])}）；"
  f"而 **原始 AR 水平**的联合 Wald：inv_k χ²(50)={m['pre_wald_raw_chi2']:.2f}（p={pfmt(m['pre_wald_raw_p'])}）、equal χ²(50)={m['pre_wald_raw_equal_chi2']:.2f}（p={pfmt(m['pre_wald_raw_equal_p'])}）。"
  f"两者差异的机械来源是参考日 T-1：treated 停牌收益 0，对照加权均值收益 {pct(m['control_mean_return_T_minus_1'])}，参考日 AR={pct(m['ar_at_reference_day'])}（t={m['ar_at_reference_day_t']:.2f}）；"
  f"归一化 pre 系数全部被整体上移约 1 个百分点（50 个 pre 系数全部 p<0.05，平均绝对值 {pre_mean_abs*100:.3f}%，max|t|={pre_max_t:.2f}）。")
A(f"- 临近事件前 [-10,-2] 日均原始 AR={pct(m['near_pre_mean_ar'])}（t={m['near_pre_mean_ar_t']:.2f}，p={pfmt(m['near_pre_mean_ar_p'])}），"
  "有微弱正向漂移但不显著；事件日原始 AR 与归一化系数见 §3.5。")
A("- **解读**：以 raw AR 的 pre CAR 与 raw-level Wald 看，没有明显事前趋势（p≈0.066）；但以相对 τ=-1 的事件研究系数看，联合检验拒绝，"
  "主要是 T-1 停牌参考日造成的水平偏移。由于事件研究图/表通常以 τ=-1 归一化，必须在图注与报告中明确标注；不能只看归一化系数就断言存在预趋势。"
  "图见 `../figures/exit_parallel_trend.png`（左：原始 AR；右：相对 τ=-1 系数）。")
A("")
A("### 3.5 事件日 AR、量能与换手")
A("")
A("| 指标 | inv_k | 说明 |")
A("|---|---:|---|")
A(f"| T 日原始 AR | **{pct(m['event_day_ar_mean'])}**（SE {pct(m['event_day_ar_se'],3,False)}，t={m['event_day_ar_t']:.2f}，p={pfmt(m['event_day_ar_p'])}） | 事件日当天均值异常收益，不相对参考日归一化 |")
A(f"| T 日归一化系数 | {pct(m['event_day_coef'])}（SE {pct(m['event_day_coef_se'],3,False)}，t={m['event_day_coef_t']:.2f}，p={pfmt(m['event_day_coef_p'])}） | 相对 τ=-1；= AR_T − AR_{{T-1}} |")
A(f"| 异常 log 成交量 [0,+20] | **{m['log_vol_0_p20_inv_k']:+.3f}**（SE {m['log_vol_0_p20_inv_k_se']:.3f}，t={m['log_vol_0_p20_inv_k_t']:.2f}，p={pfmt(m['log_vol_0_p20_inv_k_p'])}；n=227 事件/580 对照） | 基准 [-60,-11]；异常 log 量 |")
A(f"| 异常 log 换手 [0,+20] | **{m['log_turn_0_p20_inv_k']:+.3f}**（SE {m['log_turn_0_p20_inv_k_se']:.3f}，t={m['log_turn_0_p20_inv_k_t']:.2f}，p={pfmt(m['log_turn_0_p20_inv_k_p'])}；n=225 事件/576 对照） | 基准 [-60,-11]；异常 log 换手 |")
A(f"| 异常 log 成交量/换手 equal | {m['log_vol_0_p20_equal']:+.3f} / {m['log_turn_0_p20_equal']:+.3f} | equal 权重 |")
A("")
A("事件日原始 AR 为正但 t≈1.93（p≈0.055）；归一化系数 t=2.33（p≈0.021），差异来自参考日 −1.016% 的偏移。量能/换手在摘帽后显著放大"
  "（+0.78 / +0.80 log 点，t≈16.6 / 17.1），远强于收益结果。")
A("")
A("### 3.6 异质性（加分项）")
A("")
A("仅用 inv_k 估计；分组后样本量小，标准误大，以下为描述性异质性，不作强因果解释。")
A("")
A("| 维度 | 组 | n_events | ATT | SE | t | p | 事件前 CAR |")
A("|---|---|---:|---:|---:|---:|---:|---:|")
for r in het.itertuples():
    A(f"| {r.dimension} | {r.group} | {int(r.n_events)} | {pct(r.att_coef)} | {pct(r.att_se)} | {r.att_t:.2f} | {pfmt(r.att_p)} | {pct(r.pre_coef)} |")
A("")
A("事件年份看，2021（+10.4%，n=56）与 2022（+11.0%，n=41）较大但都不显著；2024（−4.6%，n=27）、2025（−1.1%，n=30）转负；"
  "规模小于中位数的组 +8.0%（p≈0.089），大市值组 +3.3%（p≈0.32）；行业上 C26 化工原料 +15.8%（n=28）、C39 计算机通信电子 +20.8%（n=24）较高但标准误大。"
  "整体上摘帽效应在同组间不稳定，与“部分年份/小市值驱动”的解释一致，不能据此认定特定行业存在稳定因果效应。")
A("")
A("## 4 稳健性")
A("")
A("### 4.1 平行趋势 / 联合 Wald / 参考日")
A("")
A("见 §3.4。要点：pre CAR +0.323%（t=0.27）不显著；raw-level Wald p=0.066；归一化 Wald p<0.001 由参考日 AR −1.016% 主导；"
  "参考日 AR=−1.016%（t=−6.64）显著，等于 T-1 对照加权均值 +1.016% 的负值（treated 停牌收益为 0）。")
A("")
A("### 4.2 安慰剂（伪事件日 T−60 等前移）")
A("")
A("对每个事件把伪事件日设为 T−60（再前移 40/50/70/80/90/100 日作补充），在扩展收益矩阵（τ∈[-140,+60]）上估计伪 [-1,+20] 的匹配 CAR。")
A("")
A("| 前移 s | 真实 τ 窗口 | inv_k ATT | SE | t | p |")
A("|---:|---|---:|---:|---:|---:|")
for r in placebo[placebo["weighting"] == "inv_k"].sort_values("sample").itertuples():
    s = int(str(r.sample).split("=")[1])
    A(f"| {s} | {r.window} | {pct(r.coef)} | {pct(r.se)} | {r.t_stat:.2f} | {pfmt(r.p_value)} |")
A("")
A("**对摘帽是否合适**：T−60 时点远早于摘帽，被处理股票仍处于 ST 状态（5%/20% 涨跌停、投资者适当性/流动性不同），"
  "且不存在“停牌—复牌—摘帽”的时点结构；对照是非 ST 股票。因此 T−60 安慰剂检验的不是“无摘帽的同一状态”，"
  "而是 **ST 期间的异常收益**，只能作为预趋势/ST 制度差异的诊断，不能作为干净的证伪检验。")
A(f"结果：T−60 的 inv_k ATT={pct(placebo.loc[(placebo['weighting']=='inv_k') & (placebo['sample']=='shift=60'),'coef'].iloc[0])}"
  f"（p={pfmt(placebo.loc[(placebo['weighting']=='inv_k') & (placebo['sample']=='shift=60'),'p_value'].iloc[0])}），equal 为 "
  f"{pct(placebo.loc[(placebo['weighting']=='equal') & (placebo['sample']=='shift=60'),'coef'].iloc[0])}"
  f"（p={pfmt(placebo.loc[(placebo['weighting']=='equal') & (placebo['sample']=='shift=60'),'p_value'].iloc[0])}）；"
  "T−40/−50 接近 0，T−60 轻微负；但 T−80 至 T−100 出现 +4%~+5% 的显著“效应”，说明 ST 期间本身存在异常收益/制度差异，"
  "不能把 T−60 的弱结果当作强安慰剂证据。")
A("")
A("### 4.3 替代窗口与严格 1:3 子样本")
A("")
A("替代窗口见 §3.2：[-1,+10] p=0.061、[-5,+20] p=0.035、[-1,+30] p=0.157；[0,+20] p=0.020。窗口拉长到 +30 后减弱。")
A("")
A(f"严格 1:3 子样本（k=3，164 个事件、492 个对照、162 个 treated symbol、656 行）：ATT={pct(strict_att['coef'])}（SE {pct(strict_att['se'])}，t={strict_att['t_stat']:.2f}，p={pfmt(strict_att['p_value'])}），"
  f"pre CAR={pct(strict_pre['coef'])}（t={strict_pre['t_stat']:.2f}），DID={pct(strict_did['coef'])}/日（SE {pct(strict_did['se'])}，t={strict_did['t_stat']:.2f}，p={pfmt(strict_did['p_value'])}，N={int(strict_did['n_obs'])}）；"
  f"equal DID={pct(strict_did_eq['coef'])}/日（t={strict_did_eq['t_stat']:.2f}，p={pfmt(strict_did_eq['p_value'])}）。"
  "严格 1:3 下 CAR 仍正但 t 降至 1.54（不显著，样本/SE 变化），DID 与量能（见 CSV）保持显著。")
A("")
A("### 4.4 剔除极端事件 / 一字涨停 / 停牌样本")
A("")
A(f"- T 日一字/接近涨停（`high==low` 且 |ret|≥4.5%）：**{m['n_oneprice_limit_T']} 个事件**；T 日极端收益（|ret|≥15%）：**{m['n_extreme_T_15']} 个事件**；两者合计 36 个。极端事件为：{ext_ids}。")
A(f"- 事件日 AR 剔除这 36 个事件后为 {pct(float(es[(es['spec']=='ar_inv_k_excl_extreme_or_oneprice') & (es['rel_day']==0)]['ar_mean'].iloc[0]))}"
  f"（SE {pct(float(es[(es['spec']=='ar_inv_k_excl_extreme_or_oneprice') & (es['rel_day']==0)]['ar_mean_se'].iloc[0]))}）；"
  "原始事件日跳升几乎完全来自极端/一字涨停事件。")
A("")
A("| 剔除规则 | 剔除事件数 | ATT | SE | t | p | DID/日 | t(DID) | p(DID) |")
A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for name, label in [("extreme_T_15", "T 日 |ret|≥15%"), ("oneprice_T", "T 日一字/接近涨停"), ("extreme_or_oneprice_T", "两者并集"),
                    ("any_susp_post", "post [0,+20] 任一停牌"), ("ctl_susp_window", "对照 [-1,+20] 任一停牌"),
                    ("treated_susp_post", "treated post 停牌"), ("treated_susp_pre", "treated pre [-60,-11] 停牌"),
                    ("extreme_or_oneprice_or_susp", "极端/一字 ∪ 停牌")]:
    r = exc[name]
    if name in exc_did:
        d = exc_did[name]
        A(f"| {label} | {int(float(r['n_events']))}（剔除{int(m['n_events']-float(r['n_events']))}） | {pct(r['coef'])} | {pct(r['se'])} | {r['t_stat']:.2f} | {pfmt(r['p_value'])} | {pct(d['coef'])} | {d['t_stat']:.2f} | {pfmt(d['p_value'])} |")
    else:
        A(f"| {label} | {int(float(r['n_events']))}（剔除{int(m['n_events']-float(r['n_events']))}） | {pct(r['coef'])} | {pct(r['se'])} | {r['t_stat']:.2f} | {pfmt(r['p_value'])} | — | — | — |")
A("")
A("要点：剔除 5 个极端 T 日事件后 ATT 从 +5.67% 降至 +2.28%（p=0.141），剔除 32 个一字/接近涨停后降至 +3.53%（p=0.274），"
  "两者都剔除后为 −0.38%（p=0.806）；但 DID 仍显著（+0.34%/日，p=0.0025），异常 log 量/换手仍为 +0.739 / +0.746（t≈14.5/14.7）。"
  "停牌剔除对 ATT 影响相对小（停牌事件少；剔除 treated pre 停牌 12 个后 ATT +2.42%，p=0.135）。"
  "**结论：摘帽的累计 CAR 与事件日跳升高度依赖一字涨停/极端复牌事件；DID 与量能放大更稳健。**")
A("")
A("未做项（诚实列出）：本任务未做摘帽的替代匹配（如 1:1/无卡尺）、未做其他匹配估计量（熵平衡/逆概率加权）、未做趋势调整 DID/合成控制、"
  "未做 bootstrap 或随机化推断；也未做更长时间（如 +60 以后）的动态 DID。以上留作后续扩展。")
A("")
A("## 5 局限")
A("")
for i, r in enumerate(o["risk"], 1):
    A(f"{i}. {r}")
A("")
A("补充说明：")
A("- 事件日不是公告日：数据没有摘帽公告日期，T 是复牌后首个非 ST 可交易日；若公告提前泄露，事件日前的原始 AR 可能已包含信息，"
  "但本样本 pre CAR 很小；同时 T-1 停牌使参考日 AR 为 −1.016%，会机械地影响归一化事件研究与 [-1,+20] CAR。")
A("- 350 个摘帽事件中有 121 个未匹配（119 个卡尺内无对照、2 个无候选），本估计仅覆盖 229 个匹配事件；匹配样本的 48 个行业、169 个事件日"
  "可能不代表全部摘帽事件。摘帽公司多为 ST 公司，PS 模型只能平衡 6 个事件前特征，不能消除不可观测的盈利/治理/退市风险差异。")
A("- 累计 CAR 的显著性 (p=0.049) 处于 5% 边缘，且对权重 (equal p=0.067)、窗口、极端/一字涨停事件敏感；DID 与量能更稳健。"
  "事件日/样本内多个检验（异质性、窗口）未做多重检验校正，异质性结果仅作探索。")
A("- 事件日期高度聚集（169 个事件日承载 229 个匹配事件），同一日历日的横截面相关可能使 CR1 标准误偏小；对照跨事件复用进一步放大相关性。")
A("")
A("## 6 与戴帽对比")
A("")
A("戴帽数字来自既有 `../results/did_results.json`（agent=did-analyst；戴帽事件研究，355 事件/923 对照/341 treated symbol），"
  "摘帽数字来自 `exit_results.json`（229/586/224）。两者使用同一 `did_estimate.py` 核心、同一窗口 [-1,+20]、同一权重 inv_k、"
  "按 treated symbol 聚类 CR1；事件 T 都是停牌后复牌的首个状态切换可交易日、T-1 全部停牌；样本与事件定义（摘帽 vs 戴帽）不同。")
A("")
A("| 指标 | 戴帽（enter） | 摘帽（exit） | 摘帽 − 戴帽 |")
A("|---|---:|---:|---:|")
name_map = {
    "att_car_m1_p20": "ATT CAR[-1,+20]", "att_car_m1_p20_se": "ATT SE", "t_stat": "ATT t", "p_value": "ATT p",
    "n_events": "事件数", "n_controls": "对照行", "n_symbols": "treated symbol", "n_obs": "matched 行",
    "att_equal": "equal ATT", "did_coef": "DID 日均效应", "did_se": "DID SE", "did_t": "DID t", "did_p": "DID p",
    "did_n_obs": "DID N", "pre_car_m60_m11": "pre CAR[-60,-11]", "pre_t": "pre t",
    "log_vol": "异常 log 成交量", "log_turn": "异常 log 换手", "event_day_ar": "事件日 AR", "event_day_t": "事件日 AR t",
}
for r in cmp.itertuples():
    nm = name_map.get(r.metric, r.metric)
    if r.metric in ("n_events", "n_controls", "n_symbols", "n_obs", "did_n_obs"):
        A(f"| {nm} | {int(r.enter_value)} | {int(r.exit_value)} | {int(r.difference_exit_minus_enter):+d} |")
    elif r.metric in ("p_value", "did_p"):
        A(f"| {nm} | {pfmt(r.enter_value)} | {pfmt(r.exit_value)} | — |")
    elif r.metric in ("t_stat", "did_t", "pre_t", "event_day_t"):
        A(f"| {nm} | {r.enter_value:.2f} | {r.exit_value:.2f} | {r.difference_exit_minus_enter:+.2f} |")
    elif r.metric in ("log_vol", "log_turn"):
        A(f"| {nm} | {r.enter_value:+.3f} | {r.exit_value:+.3f} | {r.difference_exit_minus_enter:+.3f} |")
    else:
        A(f"| {nm} | {pct(r.enter_value)} | {pct(r.exit_value)} | {pct(r.difference_exit_minus_enter)} |")
A("")
A("**一句话对比**：戴帽在 [-1,+20] 产生显著负向超额收益（ATT −23.70%，t=−13.81）与显著负向 DID（−1.207%/日，t=−10.34）、显著缩量（异常 log 成交量 −0.282）；"
  "摘帽方向相反——ATT +5.67%（t=1.98，边际）、DID +0.539%/日（t=3.52）、显著放量（+0.782）——但摘帽的累计 CAR 明显小于戴帽、且对一字涨停/极端复牌事件敏感；"
  "量能结果在两者都显著、方向相反。事件日 AR 从戴帽的 −8.148%（t=−20.01）转为摘帽的 +4.905%（t=1.93，原始 AR）。"
  "图见 `../figures/exit_compare_enter_exit.png`。")
A("")
A("## 7 可复算")
A("")
A("**脚本与运行顺序**（工作目录 `Final_Project/`）：")
A("")
A("```powershell")
A("python e_analysis/scripts/exit_estimate.py      # 估计 + 稳健性 + 异质性 + 对比 + exit_results.json + exit_*.csv")
A("python e_analysis/scripts/exit_report.py        # 生成 E_报告_摘帽.md（只读上述输出与 t15 结果）")
A("<bundled python> e_analysis/scripts/exit_plot.py  # 生成 ../figures/exit_parallel_trend.png 与 exit_compare_enter_exit.png（Pillow）")
A("python e_analysis/scripts/exit_verify.py        # 独立复核默认结果与关键稳健性/结构/只读检查")
A("```")
A("")
A("- 估计脚本只读 `market.duckdb` 与 `matched_exit.csv`/`events_exit.csv`/`did_results.json`，不写既有 E 文件；"
  "`exit_estimate.py` 通过源码 compile/exec 只读加载 `did_estimate.py`（不生成 `e_analysis/__pycache__`）。"
  "戴帽对比表由 `exit_compare_enter_exit.csv` 给出（`enter_source`/`exit_source` 列）。")
A("- 输出文件：`exit_results.json`（7 字段：agent=`st_exit_study`、as_of=`2026-12-11`、universe=690 个 symbol 的 `list[str]`、params、metrics、conclusion、risk）；"
  "`exit_key_numbers.csv`（30 行：默认/equal/替代窗口/事件前/DID/量能/事件日）；`exit_robustness.csv`（74 行）；"
  "`exit_robustness.md`；`exit_heterogeneity.csv`（15 行）；`exit_compare_enter_exit.csv`（20 行）；"
  "`exit_event_study_coefs.csv`（5 个 spec × 121 rel_day）；`exit_car_by_event.csv`（229 个事件）；"
  "`exit_parallel_trend_summary.csv`；`exit_placebo_series.csv`；`exit_verify.py` 及其报告；"
  "`../figures/exit_parallel_trend.png`、`../figures/exit_compare_enter_exit.png`。")
A("- **关键数值表**（供后续 @tool 复现；全精度以 `exit_results.json` / `exit_key_numbers.csv` 为准）：")
A("")
A("| spec | 窗口 | inv_k ATT | equal ATT | inv_k p | equal p |")
A("|---|---|---:|---:|---:|---:|")
for lo, hi in [(-1, 20), (-1, 10), (-5, 20), (-1, 30), (0, 20), (0, 60), (-10, 20)]:
    a = key_w(lo, hi, "inv_k"); b = key_w(lo, hi, "equal")
    A(f"| 匹配 CAR | [{lo:+d},{hi:+d}] | {pct(a['coef'])} | {pct(b['coef'])} | {pfmt(a['p_value'])} | {pfmt(b['p_value'])} |")
A("")
A("| spec | inv_k | equal | 关键统计 |")
A("|---|---:|---:|---|")
A(f"| DID 日均效应（[-1,+20]） | {pct(m['did_coef'])}/日 | {pct(m['did_coef_equal'])}/日 | t={m['did_t']:.2f} / {m['did_t_equal']:.2f}；N={m['did_n_obs']} |")
A(f"| pre CAR[-60,-11] | {pct(m['pre_car_m60_m11'])} | {pct(m['pre_car_m60_m11_equal'])} | t={m['pre_car_m60_m11_t']:.2f} / {m['pre_car_m60_m11_equal_t']:.2f} |")
A(f"| 异常 log 成交量 [0,+20] | {m['log_vol_0_p20_inv_k']:+.3f} | {m['log_vol_0_p20_equal']:+.3f} | t={m['log_vol_0_p20_inv_k_t']:.2f} |")
A(f"| 异常 log 换手 [0,+20] | {m['log_turn_0_p20_inv_k']:+.3f} | {m['log_turn_0_p20_equal']:+.3f} | t={m['log_turn_0_p20_inv_k_t']:.2f} |")
A(f"| 事件日原始 AR | {pct(m['event_day_ar_mean'])} | {pct(m['event_day_ar_mean_equal'])} | t={m['event_day_ar_t']:.2f} / {m['event_day_ar_t_equal']:.2f} |")
A(f"| 事件日归一化系数 | {pct(m['event_day_coef'])} | {pct(d0eq['coef'])} | 相对 τ=-1 |")
A(f"| T-1 参考日 AR | {pct(m['ar_at_reference_day'])} | {pct(m['ar_at_reference_day_equal'])} | t={m['ar_at_reference_day_t']:.2f} |")
A(f"| 参考日对照加权均值 | {pct(m['control_mean_return_T_minus_1'])} | — | 等于 −AR_ref(inv_k) |")
A(f"| pre 归一化 Wald | χ²={m['pre_wald_chi2']:.2f} | χ²={m['pre_wald_equal_chi2']:.2f} | p={pfmt(m['pre_wald_p'])} / {pfmt(m['pre_wald_equal_p'])} |")
A(f"| pre 原始 AR Wald | χ²={m['pre_wald_raw_chi2']:.2f} | χ²={m['pre_wald_raw_equal_chi2']:.2f} | p={pfmt(m['pre_wald_raw_p'])} / {pfmt(m['pre_wald_raw_equal_p'])} |")
A(f"| 样本 | — | — | 事件 {m['n_events']}；对照 {m['n_controls']}；treated symbol {m['n_symbols']}；行 {m['n_obs']}；universe {len(o['universe'])}；k=1:36、2:29、3:164；T-1 停牌 {m['n_events_t_minus_1_suspended']}/{m['n_events']} |")
A("")
A("- **确定性**：脚本不含随机数、不把运行时间/时间戳写入输出；同一输入重复运行应产生逐字节一致的 `exit_results.json` 与 `exit_*.csv`。"
  "（`exit_estimate.py` 打印的耗时只在标准输出，不进入结果文件。）")
A("- **独立复核**：`python e_analysis/scripts/exit_verify.py` 当前 **180 PASS / 0 FAIL**（从 `market.duckdb` + `matched_exit.csv` 独立重建长表，独立事件层 WLS/双向 FE/AR 影响函数/量能基准，复核主结果、DID、量能、Wald、安慰剂、严格 1:3、剔除、异质性、对比与报告数字；详见 `exit_verification.md`）。")
A("- **运行耗时**：`exit_estimate.py` 单次约 10–14 秒（不含 t15；含加载 DB、主估计、稳健性、异质性、对比与写文件）；"
  "绘图与独立验证为额外步骤。运行时由命令输出记录；本报告不写变动的时间戳。")
A("")
A("---")
A("")
A("*本报告由 `exit_report.py` 从 `exit_results.json` 与 `exit_*.csv`/t15 产物生成；主结果、稳健性、异质性、对比表中的每个数字均可回溯至对应文件。"
  "戴帽对比数字源：`../results/did_results.json`（只读）；摘帽事件/匹配样本源：t15 的 `events_exit.csv`、`matched_exit.csv`、`psm_exit_summary.json`、`balance_exit.csv`。*")

report = "\n".join(L) + "\n"
with open(REPORTS_DIR / "E_报告_摘帽.md", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(report)
print(f"[report] E_报告_摘帽.md written: {len(report)} chars, {report.count(chr(10))} lines")

# ---------------------------------------------------------------------------
# exit_robustness.md
# ---------------------------------------------------------------------------
R = []
B = R.append
B("# ST 摘帽事件稳健性摘要（exit_robustness.md）")
B("")
B(f"- 样本：{m['n_events']} 个匹配摘帽事件、{m['n_controls']} 个对照、{m['n_symbols']} 个 treated symbol；窗口默认 [-1,+20]，"
  f"weighting=inv_k，按 treated symbol 聚类 CR1。完整数值见 `exit_robustness.csv`（74 行）与 `exit_key_numbers.csv`（30 行）；"
  "主结果见 `exit_results.json` / `E_报告_摘帽.md`。")
B("")
B("## 1 事件前平行趋势 / 联合 Wald / 参考日")
B("")
B("| 检验 | inv_k | equal |")
B("|---|---:|---:|")
B(f"| pre CAR[-60,-11] | {pct(m['pre_car_m60_m11'])}（t={m['pre_car_m60_m11_t']:.2f}，p={pfmt(m['pre_car_m60_m11_p'])}） | {pct(m['pre_car_m60_m11_equal'])}（t={m['pre_car_m60_m11_equal_t']:.2f}，p={pfmt(m['pre_car_m60_m11_equal_p'])}） |")
B(f"| pre 归一化系数联合 Wald（相对 τ=-1） | χ²({m['pre_wald_df']})={m['pre_wald_chi2']:.2f}，p={pfmt(m['pre_wald_p'])} | χ²({m['pre_wald_df']})={m['pre_wald_equal_chi2']:.2f}，p={pfmt(m['pre_wald_equal_p'])} |")
B(f"| pre 原始 AR 联合 Wald（不依赖参考日） | χ²({m['pre_wald_df']})={m['pre_wald_raw_chi2']:.2f}，p={pfmt(m['pre_wald_raw_p'])} | χ²({m['pre_wald_df']})={m['pre_wald_raw_equal_chi2']:.2f}，p={pfmt(m['pre_wald_raw_equal_p'])} |")
B(f"| 参考日 τ=-1 原始 AR | {pct(m['ar_at_reference_day'])}（t={m['ar_at_reference_day_t']:.2f}，p={pfmt(m['ar_at_reference_day_p'])}） | {pct(m['ar_at_reference_day_equal'])} |")
B(f"| T-1 对照加权均值 | {pct(m['control_mean_return_T_minus_1'])} | — |")
B(f"| 临近 pre [-10,-2] 日均原始 AR | {pct(m['near_pre_mean_ar'])}（t={m['near_pre_mean_ar_t']:.2f}，p={pfmt(m['near_pre_mean_ar_p'])}） | {pct(m['near_pre_mean_ar_equal'])} |")
B("")
B(f"解释：pre CAR 与 raw-level Wald 不支持明显事前趋势（p={pfmt(m['pre_wald_raw_p'])}）；归一化 Wald 强烈拒绝主要来自 T-1 停牌参考日 AR={pct(m['ar_at_reference_day'])}"
  f"（treated 停牌收益 0，对照均值 {pct(m['control_mean_return_T_minus_1'])}）；{pre_p_lt}/50 个归一化 pre 系数 p<0.05，平均绝对值 {pre_mean_abs*100:.3f}%。"
  "图见 `../figures/exit_parallel_trend.png`（左：原始 AR；右：相对 τ=-1 系数）。")
B("")
B("## 2 安慰剂（伪事件日 T−40..T−100）")
B("")
B("| 前移 s | 真实 τ 窗口 | weighting | ATT | SE | t | p |")
B("|---:|---|---|---:|---:|---:|---:|")
for rr in placebo.sort_values(["sample", "weighting"]).itertuples():
    ss = int(str(rr.sample).split("=")[1])
    B(f"| {ss} | {rr.window} | {rr.weighting} | {pct(rr.coef)} | {pct(rr.se)} | {rr.t_stat:.2f} | {pfmt(rr.p_value)} |")
B("")
B("**对摘帽的适用性**：T−60 及更早时点被处理股票仍处于 ST 期（5%/20% 涨跌停、投资者适当性/流动性差异），没有“停牌→复牌→摘帽”的时点结构，"
  "对照组为非 ST 股票；因此该安慰剂不是“同一状态下无摘帽”的干净反事实，只反映 ST 期间的异常收益/制度差异。"
  f"T−60 inv_k ATT={pct(placebo.loc[(placebo['weighting']=='inv_k') & (placebo['sample']=='shift=60'),'coef'].iloc[0])}"
  f"（p={pfmt(placebo.loc[(placebo['weighting']=='inv_k') & (placebo['sample']=='shift=60'),'p_value'].iloc[0])}）；equal={pct(placebo.loc[(placebo['weighting']=='equal') & (placebo['sample']=='shift=60'),'coef'].iloc[0])}"
  f"（p={pfmt(placebo.loc[(placebo['weighting']=='equal') & (placebo['sample']=='shift=60'),'p_value'].iloc[0])}）；T−40/−50 接近 0，T−60 轻微为负，"
  "T−80..T−100 出现 +4%~+5% 的显著“效应”，说明 ST 期间存在异常收益/制度差异，不能把 T−60 当作强证伪。")
B("")
B("## 3 替代窗口与严格 1:3 子样本")
B("")
B("| 窗口/样本 | inv_k ATT | p | equal ATT | p |")
B("|---|---:|---:|---:|---:|")
for lo, hi in [(-1, 20), (-1, 10), (-5, 20), (-1, 30), (0, 10), (0, 20), (0, 60), (-10, 20), (-60, 60)]:
    a = key_w(lo, hi, "inv_k"); b = key_w(lo, hi, "equal")
    B(f"| [{lo:+d},{hi:+d}] | {pct(a['coef'])} | {pfmt(a['p_value'])} | {pct(b['coef'])} | {pfmt(b['p_value'])} |")
B(f"| 严格 1:3（k=3，164 事件） | {pct(strict_att['coef'])} | {pfmt(strict_att['p_value'])} | {pct(strict_att['coef'])} | {pfmt(strict_att['p_value'])} |")
B("")
B(f"严格 1:3 子样本：pre CAR={pct(strict_pre['coef'])}（t={strict_pre['t_stat']:.2f}），DID inv_k={pct(strict_did['coef'])}/日（SE {pct(strict_did['se'])}，t={strict_did['t_stat']:.2f}，p={pfmt(strict_did['p_value'])}，N={int(strict_did['n_obs'])}）；"
  f"equal DID={pct(strict_did_eq['coef'])}/日（t={strict_did_eq['t_stat']:.2f}，p={pfmt(strict_did_eq['p_value'])}）。"
  "严格 k=3 下 ATT 正值但 p 上升至 0.13（样本/SE 变化），DID 仍显著；剔除极端/一字后（下节）DID 仍显著。")
B("")
B("## 4 剔除极端事件 / 一字涨停 / 停牌样本")
B("")
B(f"- T 日一字/接近涨停（high==low 且 |ret|≥4.5%）：{m['n_oneprice_limit_T']} 个事件；T 日 |ret|≥15%：{m['n_extreme_T_15']} 个事件；并集 36 个。")
B(f"- 极端事件：{ext_ids}。")
B(f"- 剔除并集后事件日原始 AR={pct(float(es[(es['spec']=='ar_inv_k_excl_extreme_or_oneprice') & (es['rel_day']==0)]['ar_mean'].iloc[0]))}；"
  "事件日跳升几乎完全来自这些事件。")
B("")
B("| 规则 | 剔除事件 | ATT | SE | t | p | DID/日 | t(DID) | p(DID) |")
B("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for name, label in [("extreme_T_15", "T 日 |ret|≥15%"), ("oneprice_T", "T 日一字/接近涨停"), ("extreme_or_oneprice_T", "两者并集"),
                    ("any_susp_post", "post 任一停牌"), ("ctl_susp_window", "对照 [-1,+20] 任一停牌"),
                    ("treated_susp_post", "treated post 停牌"), ("treated_susp_pre", "treated pre 停牌"),
                    ("extreme_or_oneprice_or_susp", "极端/一字 ∪ 停牌")]:
    rr = exc[name]
    if name in exc_did:
        dd = exc_did[name]
        B(f"| {label} | {int(m['n_events']-float(rr['n_events']))} | {pct(rr['coef'])} | {pct(rr['se'])} | {rr['t_stat']:.2f} | {pfmt(rr['p_value'])} | {pct(dd['coef'])} | {dd['t_stat']:.2f} | {pfmt(dd['p_value'])} |")
    else:
        B(f"| {label} | {int(m['n_events']-float(rr['n_events']))} | {pct(rr['coef'])} | {pct(rr['se'])} | {rr['t_stat']:.2f} | {pfmt(rr['p_value'])} | — | — | — |")
B("")
B(f"剔除 36 个极端/一字事件后：ATT={pct(exc['extreme_or_oneprice_T']['coef'])}（p={pfmt(exc['extreme_or_oneprice_T']['p_value'])}），"
  f"DID={pct(exc_did['extreme_or_oneprice_T']['coef'])}/日（t={exc_did['extreme_or_oneprice_T']['t_stat']:.2f}，p={pfmt(exc_did['extreme_or_oneprice_T']['p_value'])}），"
  f"异常 log 成交量={exc_vol[('extreme_or_oneprice_T','log_vol_0_p20')]['coef']:+.3f}（t={exc_vol[('extreme_or_oneprice_T','log_vol_0_p20')]['t_stat']:.2f}），"
  f"异常 log 换手={exc_vol[('extreme_or_oneprice_T','log_turn_0_p20')]['coef']:+.3f}（t={exc_vol[('extreme_or_oneprice_T','log_turn_0_p20')]['t_stat']:.2f}）。"
  "**累计 CAR 与事件日跳升对一字涨停/极端复牌事件高度敏感；DID 与量能放大更稳健。**")
B("")
B("## 5 异质性（描述性）")
B("")
B("详见 `exit_heterogeneity.csv`（与 `E_报告_摘帽.md` §3.6）：")
B("")
B("| 维度 | 组 | n | ATT | p |")
B("|---|---|---:|---:|---:|")
for rr in het.itertuples():
    B(f"| {rr.dimension} | {rr.group} | {int(rr.n_events)} | {pct(rr.att_coef)} | {pfmt(rr.att_p)} |")
B("")
B("分组样本小、标准误大，仅作探索；未做多重检验校正。")
B("")
B("## 6 做了哪些 / 没做哪些")
B("")
B("**做了**：① 事件前平行趋势（raw AR 与相对 τ=-1 系数）、联合 Wald（两种口径）、参考日诊断与图；"
  "② 安慰剂 T−40..T−100（T−60 为主，inv_k+equal）；③ 替代窗口（-1/+10、-5/+20、-1/+30、0/+10、0/+20、0/+60、-10/+20、-60/+60，inv_k+equal）"
  "与严格 1:3 子样本（ATT、pre、DID inv_k/equal）；④ 剔除极端 T 日、一字/接近涨停、post/control/pre 停牌、缺失（0）及并集；"
  "⑤ 剔除极端/一字后的事件日 AR 与量能；⑥ 按年份/规模/行业的异质性；⑦ 与戴帽的对比表/图。")
B("")
B("**没做**：摘帽替代匹配（1:1、无卡尺、更多邻居）、熵平衡/逆概率加权、趋势调整 DID/合成控制、bootstrap/随机化推断、"
  "更长期（>+60）动态 DID、与公告日对齐（无公告日数据）。这些不是 t16 的必需项；本文件如实列出。")
B("")
B("## 7 复算与文件")
B("")
B("- 生成：`python e_analysis/scripts/exit_estimate.py` → `exit_robustness.csv`（74 行）、`exit_key_numbers.csv`（30 行）等；"
  "`python e_analysis/scripts/exit_report.py` → 本文件与 `E_报告_摘帽.md`。")
B("- 独立复核：`python e_analysis/scripts/exit_verify.py` → **180 PASS / 0 FAIL**（见 `exit_verification.md`）。")
B("- 数值：全精度见 `exit_results.json` 与 `exit_robustness.csv`；戴帽对比见 `exit_compare_enter_exit.csv`（源 `did_results.json`）。")
B("- 未改既有 E 文件、agents/、market.duckdb；只读加载 `did_estimate.py`（不写 `__pycache__`）。")
rob_md = "\n".join(R) + "\n"
with open(REPORTS_DIR / "exit_robustness.md", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(rob_md)
print(f"[report] exit_robustness.md written: {len(rob_md)} chars, {rob_md.count(chr(10))} lines")
