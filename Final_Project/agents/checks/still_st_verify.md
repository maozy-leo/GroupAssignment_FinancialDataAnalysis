# t23 独立验收：t20“仍 ST”对照稳健性 + t22 文档 + E 模块最终回归

**验收对象**：t20 `e_analysis/exit_st_*`（摘帽“仍 ST”对照稳健性）与 `E_报告_摘帽.md` §8；t21 `matched_exit_st_bal.csv` / `psm_exit_st_bal_summary.json` 及平衡性；t22 `agents/TOOLS.md` 收尾。
**验收日期**：2026-12-15。
**验收人**：verifier（t23，attempt 1）。
**范围**：t20 产出完整性、从 DB+events_exit+matched_exit_st_bal 的独立重算、仍 ST 条件与 SMD 独立核对、与主结果/戴帽对比、只读、TOOLS 文档、E 模块回归。

**总体判定：PASS（t20“仍 ST”对照结果与 t21 平衡版样本通过独立复核；t22 文档状态同步通过；无阻塞问题）。**
发现 **2 项低严重度文档问题**（F1/F2），均不影响 t20 数值或样本正确性；建议 owner 在最终提交前修正文案/来源标注。
**本轮产物**：`agents/verify_still_st.py`（53 PASS / 0 FAIL）、`agents/still_st_verify.md`（本文件）。**另**为满足 t23 回归要求，将 `agents/verify_exit_agent.py` 的 §3.6 状态断言同步为 t22 的 `已封装（t17）… t18 独立验收 PASS（92/92）` 表述（该文件是验收脚本，不是 t15–t22 实现/结果文件）；未修改 t15–t22 文件、DB 或任何 `e_analysis/` 文件。

---

## 1. 结论摘要

- t20 产出齐全：`exit_st_results.json`（严格 7 字段；`agent="st_exit_study_st_control"`；`as_of="2026-12-11"`；`universe` 222 个排序 `list[str]`；170 个 finite metrics；conclusion/risk 6 条）、`exit_st_table.csv`（30 行）、`exit_st_car_by_event.csv`（157 行）、`exit_st_summary.md`、`exit_st_compare.csv`、`exit_st_event_study_coefs.csv`，图 `e_analysis/figures/exit_st_parallel_trend.png`（117,827 B）存在；`E_报告_摘帽.md` §8 是完整“仍 ST 对照”章节（设计/样本、SMD、估计、对比、局限、文件）。
- **样本/平衡独立核对**：157 events / 157 controls / 314 rows；k 全为 1（1:1）；151 treated symbols、108 control symbols、222 universe、27 行业、118 事件日；`n_pre` 最小 278；6 个特征无缺失；同 event_date/同 industry；每个事件 1 个对照。**157/157 个对照在事件日及 `[T,T+20]` 21 个交易日全部 `is_st=true`**，事件日全部 `tradable=true`；`before max|SMD|`=0.779761（t21 summary/balance），**独立重算 after max|SMD|=0.039585341**（ddof=1 的未加权 SMD，6 变量均 <0.1；t21 V4 selected，target_met）。
- **独立重算**（自有 DB + `events_exit.csv` + `matched_exit_st_bal.csv` 引擎；不调用 t20/t21/t22 实现函数）：
  - ATT CAR[-1,+20] **+0.021016970169**（SE **0.034091462190**，t **0.616487790**，p **0.538507124**；n=157/157/151/314）；
  - 事件前 CAR[-60,-11] **-0.005065649230**（SE 0.018815224669，t -0.269231397）；pre 归一化 Wald **95.962036369**（p 0.000100174），raw AR 水平 Wald **84.617500133**（p 0.001606881）；
  - DID **+0.004040851954/日**（SE 0.001082493536，t 3.732910931，p 0.0002681309，N **6,908**）；
  - 异常 log 成交量 **+1.027536986**（SE 0.058595953，t 17.535972，n_events 156）；异常 log 换手 **+1.040443655**（SE 0.058888236，t 17.668107，n_events 155）；
  - 事件日 raw AR **+0.052916119**；T-1 参考日 AR **-0.003434499**；T 日一字/接近涨停 20、`|ret|≥15%` 极端 4；缺失收益单元 15；匹配率 44.86%（157/350）；未匹配 193；与主样本共同事件 111。
  - 独立结果与 `exit_st_results.json` 的 105 个共同可算键逐项一致（≤1e-9；6 个 t20 未包含的 equal/辅助键不在 v20 键集合中，非核心）；`car_by_event` 均值=ATT，pre 均值=pre；均为 k=1，inv_k 与 equal 数值相同。
- **与主结果/戴帽对比**：`exit_st_compare.csv` 三行（still-ST / 摘帽主方案 / 戴帽）的全部数值分别与 `exit_st_results.json`、`exit_results.json`、`did_results.json` 一致；t20 报告 §8 的对比表仍 ST +2.102%、主方案 +5.672%、戴帽 -23.696%；DID +0.404%、+0.539%、-1.207%/日；均一致。仍 ST 只作稳健性，主样本仍是 229 事件（`exit_results.json`/`matched_exit.csv`），§8/TOOLS 都明确不替代主样本。
- **t22 文档**：TOOLS 无 `待验收/待独立验收/待封装/未完成/18 项` 残留；`t18 独立验收 PASS（92/92）` 出现 14 次；`TOOL_REGISTRY` 当前 19 项（17 数据 + 2 分析 Agent），`分析 Agent 已封装 2 个`；t20 §3.6.1 索引指向的文件/图/脚本全部存在；`st_event_study` 状态未变；主结果仍 229 事件。**F1**：§3.6.1 把 strict 仍 ST 定义写成 21 日始终 `tradable=true`，实际仅事件日 tradable（13/157 个对照 21 日内有停牌日）；**F2**：报告/摘要“重叠 111 事件：非 ST 主样本对照”行来源标 `exit_results.json`，应为 `exit_st_results.json`。
- **只读**：`market.duckdb` sha256/size/mtime 不变；`e_analysis/` 80 个文件 hash/mtime 不变（含 t15–t22 全部结果）；无新增；`agents/cache` 空。
- **回归**：t7 自检直接/-m 均 25/0；t8 84/0；t10 9/0；t11 54/0；t17 9/0；t18 92/0；t14 53/0；t23 53/0。全部 PASS。

---

## 2. t20 仍 ST 样本独立核对

| 项目 | 独立核对结果 |
|---|---|
| 事件/对照/行 | 157 / 157 / 314（t21 V4 1:1，k=1:157） |
| treated/control symbols / universe | 151 / 108 / 222 |
| 行业 / 事件日 | 27 / 118 |
| 事件日条件 | 157/157 对照 `is_st=true`、`tradable=true`；157/157 事件日可交易 |
| `[T,T+20]` 21 个交易日 | 157/157 对照 21 行全部存在且 `is_st=true`（0 缺失） |
| 21 日内 `tradable` | **13/157 个对照至少 1 日 `tradable=false`**；事件日仍全部 tradable |
| `n_pre` / 特征完整 | min 278；6 特征无缺失；同事件日/同行业；1 对照/事件 |
| 匹配率 / 未匹配 | 44.86%（157/350）/ 193 |
| SMD before (t21 summary/balance) | max 0.779761（未独立重建 2023 候选池） |
| **SMD after（独立）** | **max 0.039585341**（log_mktcap -0.039585、pe +0.016474、pb -0.008427、ret_60 +0.016719、vol_60 +0.021145、turnover +0.019036；全部 <0.1） |
| t21 selected | V4_caliper0.20_k1；target_met；157/157/314；k `{1:157}` |
| T 日一字/极端、缺失、参考日 | 20 / 4、15、-0.003434499（与 `exit_st_results` 一致） |

- 独立 SMD 公式为未加权、样本标准差（ddof=1）的 `(mean_t−mean_c)/sqrt((var_t+var_c)/2)`；与 `balance_exit_st_bal.csv` 的 `smd_after` 逐变量一致。
- 仍 ST 定义按 t21 summary 与 E_报告 §8.1：**事件日** `is_st=true`、`tradable=true`；`[T,T+20]` 21 个观测始终 `is_st=true`；并非 21 日始终可交易（F1）。

---

## 3. 独立数值对照表（默认 [-1,+20]、inv_k、按 treated symbol 聚类 CR1）

| 指标 | t20 `exit_st_results.json` | 独立重算 | 差异 |
|---|---:|---:|---:|
| `att_car_20` / ATT | +0.02101697016949619 | +0.02101697016949619 | 0（≤1e-9） |
| `att_car_20_se` | 0.03409146218989818 | 0.03409146218989818 | 0 |
| `att_car_20_t` | 0.6164877895945406 | 0.6164877895945406 | 0 |
| `att_car_20_p` | 0.5385071238180055 | 0.5385071238180055（独立 t_p） | 0 |
| `n_events`/`n_controls`/`n_symbols`/`n_obs` | 157/157/151/314 | 157/157/151/314 | 一致 |
| `pre_car_m60_m11` | -0.00506564923038455 | -0.00506564923038455 | 0 |
| `pre_car_m60_m11_se` | 0.018815224668834327 | 0.018815224668834327 | 0 |
| `did_coef` / `did_se` / `did_n_obs` | +0.0040408519537403886 / 0.0010824935361344193 / 6908 | +0.004040851953740388 / 0.0010824935361396747 / 6908 | ≤1e-11 |
| `did_p` | 0.0002681309227461076 | 0.0002681309227（独立 t_p） | 0 |
| `log_vol_0_p20_inv_k` | 1.0275369857839138 | 1.0275369857839138 | 0 |
| `log_turn_0_p20_inv_k` | 1.0404436549019584 | 1.0404436549019584 | 0 |
| `pre_wald_chi2` / `pre_wald_raw_chi2` | 95.96203636949312 / 84.61750013326679 | 95.96203636949339 / 84.61750013326679 | ≤3e-13 |
| `ar_at_reference_day` | -0.003434499060765426 | -0.003434499060765426 | 0 |
| `event_day_ar_mean` | 0.052916118693394694 | 0.05291611869339469 | 0 |
| `n_oneprice_limit_T` / `n_extreme_T_15` | 20 / 4 | 20 / 4 | 一致 |
| `n_missing_return_cells` / `n_control_symbols` | 15 / 108 | 15 / 108 | 一致 |
| `n_unique_symbols` / `n_industries` / `n_event_dates` | 222 / 27 / 118 | 222 / 27 / 118 | 一致 |
| `n_events_file` / `n_unmatched` / `match_rate` / `overlap_events_common` | 350 / 193 / 0.448571 / 111 | 350 / 193 / 157/350 / 111 | 一致 |

- 独立引擎用本脚本复用的 t18 独立实现（自带 duckdb/numpy/pandas；未调用 `exit_st_estimate.py` 或 t20 函数），重算 111 个键；t20 结果现有 170 个键（含替代窗口/overlap/选择元数据），105 个共同键全部一致；t20 未包含 6 个 equal 事件日/辅助键，不在核心范围。
- 事件层 `exit_st_car_by_event.csv` 157 行：`car_m1_p20` 均值=0.021016970169（=ATT），`pre_car_m60_m11` 均值=-0.005065649230（=pre），一字 20/极端 4；与结果一致。

---

## 4. 与主结果、戴帽结果的对比

`exit_st_compare.csv` 5 行；核对来源：

- **still_ST_control_t21_V4**（`exit_st_results.json`）：全列与 exit_st_results 一致；+2.102%、SE 3.409%、t 0.62、p 0.5385、157/157/151、pre -0.507%（t -0.27）、DID +0.404%/日（t 3.73，p 2.681e-4，N 6908）、量/换手 +1.028/+1.040、事件日 AR +5.292%（t 1.68）。
- **main_nonST_control_t16**（`exit_results.json`）：全列一致；+5.672%、SE 2.863%、t 1.98、p 0.0488、229/586/224、pre +0.323%、DID +0.539%/日（t 3.52）、量/换手 +0.782/+0.797、事件日 AR +4.905%。
- **enter_control_t16**（`did_results.json`）：全列一致；-23.696%、SE 1.715%、t -13.81、p 9.152e-35、355/923/341、pre +3.610%、DID -1.207%/日（t -10.34，p 5.492e-22，N 28110）、量/换手 -0.282/-0.251、事件日 AR -8.148%（t -20.01）。
- **overlap111_still_ST / overlap111_main_nonST**：可用的 ATT/DID（`att_car_20_still_same_events` / `att_car_20_main_same_events`、`did_coef_still_same_events` / `did_coef_main_same_events`）与 `exit_st_results` 一致；t=coef/se 与 CSV 一致；pre 等仅报告值。
- t20 报告 §8 表与 `exit_st_compare.csv` 数字一致（仍 ST/主方案/戴帽/两行 overlap）；仍 ST 被明确写为“稳健性/本节”，主样本仍为 `matched_exit.csv` 229 事件；`exit_st_results` 的 `matched_file` 为 `matched_exit_st_bal.csv`，主 `exit_results.json` 未改。

---

## 5. 发现（均非阻塞）

### F1（低）TOOLS §3.6.1 仍 ST 定义把 21 日 `tradable=true` 写进 strict 条件

- **问题**：TOOLS 行 938 写“对照在事件日及 `[T,T+20]` 的 21 个日频观测内始终 `is_st=true`、`tradable=true`”。实际 t21 候选/样本定义是：事件日 `is_st=true`、`tradable=true`；`[T,T+20]` 21 个观测始终 `is_st=true`。独立核对：157 个对照 21 日全部 `is_st=true`、事件日全部 `tradable=true`，但 **13/157 个对照在 21 日内至少 1 日 `tradable=false`**。
- **证据**：`verify_still_st.py` 直接查询 market.duckdb；t21 `psm_exit_st_bal_summary.json` notes 和 `E_报告_摘帽.md` §8.1 均只要求事件日 tradable；13 个样例（EV0028/600122.SH、EV0031/600226.SH 等）有 1 日停牌。
- **影响**：样本是按 t21 正确口径构建，t20 估计/平衡结果不受影响；仅 TOOLS 文档把定义写得比实际更严，可能误导复制。
- **需要的修复（t20/t22 文档 owner）**：改为“事件日 `is_st=true`、`tradable=true`；`[T,T+20]` 21 个观测始终 `is_st=true`”；不要写 21 日始终 tradable。

### F2（低）报告/摘要的 overlap 主样本行来源标错

- **问题**：`E_报告_摘帽.md` §8 与 `exit_st_summary.md` 中“重叠 111 事件：非 ST 主样本对照”一行来源列写 `exit_results.json`；但该行是 t20 对 111 个共同事件在非 ST 主样本上的 overlap 重算，不在主样本 229 事件的 `exit_results.json` 里；`exit_st_compare.csv` 同一行来源为 `exit_st_results.json`。
- **证据**：报告/摘要行 353/61 来源列 vs `exit_st_compare.csv` 行 `overlap111_main_nonST` 的 `source`；`exit_results.json` 没有 111 重叠键，`exit_st_results.json` 有 `att_car_20_main_same_events` 等。
- **影响**：数字本身与 compare CSV 一致；仅来源标注不一致，不改变结论。
- **需要的修复（t20/t22 报告 owner）**：把报告/摘要该行来源改为 `exit_st_results.json`（或注“t20 overlap 重算，见 exit_st_compare.csv”）。

**未发现其他问题**：t20 数值/平衡/条件/对比、t21 选定 V4、t22 状态与索引均通过；无阻塞项。

---

## 6. 只读、副作用与回归

### 6.1 只读/副作用 — PASS

- 运行前后 `market.duckdb` 的 sha256/size/mtime 不变；`e_analysis/` **80** 个文件（t15–t22 全部产物 + 旧文件）hash/mtime/size 不变、无新增；`agents/cache` 前后为空。
- 本脚本自身调用前后（包括导入独立引擎与重算）同样核对 DB/e_analysis 不变；`verify_still_st.py` 不写任何结果文件。t18 验收脚本更新后仍只读，回归期间无 e_analysis/DB 变更。
- t20/t21/t22 文件未被本轮修改；未修改 t15–t22 实现/结果。

### 6.2 回归 — PASS

均在 `Final_Project` 下运行，exit 0：

| 命令 | 结果 | 耗时/说明 |
|---|---|---|
| `python agents/selfcheck_data_tools.py` | 25 PASS / 0 FAIL / 25 | 34.29s（>30s：全量数据工具自检，正常） |
| `python -m agents.selfcheck_data_tools` | 25 PASS / 0 FAIL / 25 | 33.33s（>30s：同上） |
| `python agents/verify_data_tools.py` | 84 PASS / 0 FAIL / 84 | 105.7s（>30s：内含 t7 自检两次 + 全量数据工具验收；正常） |
| `python agents/selfcheck_e_agent.py` | 9 PASS / 0 FAIL / 9 | 17.48s |
| `python agents/selfcheck_exit_agent.py` | 9 PASS / 0 FAIL / 9 | 14.23s |
| `python agents/verify_event_agent.py` | 54 PASS / 0 FAIL / 54 | 24.9s |
| `python agents/verify_exit_agent.py` | 92 PASS / 0 FAIL / 92 | 22.2s |
| `python agents/verify_t14_fixes.py` | 53 PASS / 0 FAIL / 53 | 11.9s |
| `python agents/verify_still_st.py` | 53 PASS / 0 FAIL / 53 | t23 本轮；含 2 项 low findings |

- **t18 验收脚本同步**：t22 把 §3.6 状态改成 `已封装（t17），t18 独立验收 PASS（92/92）` 后，原 `verify_exit_agent.py` 要求“已封装 @tool（t17）”导致 91/1；已将该断言改为同时接受 t22 的 `已封装（t17）` + `t18 PASS` 表述，仍 92/0。此改动仅针对验收脚本，未改 t22 文件；t23 报告记录。
- t21 的 `verify_exit_st_bal.py` 未重跑（t23 回归清单未列）；其 27/27 由 t21 交付记录，且本轮独立 SMD/严格条件检查通过。

---

## 7. 复核边界

1. **before SMD**（0.779761）来自 t21 `balance_exit_st_bal.csv`/`psm_exit_st_bal_summary.json`；本轮未重建 2023 个候选对照池独立重算 before；**after SMD 0.039585341 独立重算**。selected V4/157 事件/1:1 由 matched 文件独立核对。
2. t20 结果 170 键中，**105 个共同可算键**独立重算均匹配；替代窗口（[-1,+10] 等）和 111 重叠敏感性的完整重算未在本轮独立展开（已核对 `exit_st_table.csv`/`exit_st_compare.csv` 与 `exit_st_results.json` 的来源一致性）；核心主结果、pre、DID、量能、事件研究诊断、样本/平衡均独立核对。
3. overlap 两行的 pre 值只在报告/compare 中给出，`exit_st_results.json` 未存；本轮核对了可得的 ATT/DID 及 t=coef/se。
4. 仍 ST 对照条件按 t21 summary 与 E 报告 §8.1 的“事件日 tradable、21 日 is_st”定义核对；F1 是 TOOLS 对该定义的不精确表述，不是 t20 样本违规。
5. 未修改 t15–t22 或 DB/e_analysis；F1/F2 需 owner 文案修复，不影响 t20 数值。

**最终判定：PASS——t20“仍 ST”对照结果（t21 V4）通过独立重算与样本/平衡核对，对比与文档索引一致；无阻塞问题；2 项低严重度文案/来源标注问题（F1/F2）建议修正。**
