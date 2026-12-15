# t26 最终复核：t24 F1 / t25 F2 修复 + E 模块最终验收结论

**复核对象**：t24（TOOLS §3.6.1 strict 仍 ST 定义文案）与 t25（仍 ST 对照“重叠 111 事件”来源标注）；E 模块最终状态。
**日期**：2026-12-15。
**验收人**：verifier（t26，attempt 1）。
**总体判定**：**PASS — E 模块可交付**。t24/t25 均按 t23 发现修正；t20 数值与 t21 样本未变；无阻塞问题。F1/F2 关闭；剩余均为已在报告中披露的方法学低风险项（见 §5）。

**本轮产物**：`agents/verify_final_e.py`（16 PASS / 0 FAIL）、`agents/final_e_verify.md`（本文件）；`agents/verify_still_st.py` 仅更新 F1 检测条件（旧检测会把 t24 正确句里事件日 `tradable=true` 与 `[T,T+20]` 同一行误判为旧错句；现改为检测“始终 … tradable=true”旧句式），仍 53 PASS / 0 FAIL 且不再输出 F1/F2 finding。
未修改 t24/t25 文件、DB 或任何 `e_analysis/` 数字/结果。

---

## 1. F1（TOOLS §3.6.1 仍 ST 定义）— PASS，已关闭

t24 修正后，`agents/TOOLS.md` 第 938 行现为：

> 候选对照需同事件日、同行业、事件日 `tradable=true`、事件日前 ≥250 观测、6 个 T−1 及之前特征完整、事件日 `is_st=true`，且在 `[T,T+20]` 的 21 个交易日观测上始终 `is_st=true`（窗口内允许有停牌日；t20 V4 的 157 个对照中 13 个在 21 日内至少 1 日 `tradable=false`）……

独立检查（`verify_final_e.py`）：

| 检查 | 结果 |
|---|---|
| 旧误写残留（`21 个日频观测内始终`、`始终 tradable=true`、`21 日始终 tradable`、`事件日及 [T,T+20] ... 始终` 等） | 全部 **0** |
| 正确表述：事件日 `tradable=true`；`[T,T+20]` 21 个交易日始终 `is_st=true`；窗口内允许停牌 | 全部存在 |
| 13/157 个对照 21 日内有 ≥1 日 `tradable=false` 的披露 | 存在；与 t23 独立 DB 复核的 13/157 一致 |
| t20 数字/索引未变：157/157/314、k=1:157、SMD 0.039585、匹配率 44.86%、未匹配 193；t20 索引文件/脚本/图全部存在 | 通过 |
| t22/t24 文档状态：无 `待验收/待独立验收/待封装/未完成/18 项`；`t18 独立验收 PASS（92/92）` 14 次；registry 19、已封装 2 个分析 Agent | 通过 |

13/157 的独立证据见 t23 `verify_still_st.py`（直接 SQL/DB 查询：157 个对照 21 日全部 `is_st=true`，事件日全部 `tradable=true`；13 个对照 21 日内至少 1 日 `tradable=false`）。t24 没有改数字、样本、索引或主样本 229；`TOOLS.md` 其余状态未变。

---

## 2. F2（重叠 111 事件来源标注）— PASS，已关闭

t25 修正后：

- `e_analysis/E_报告_摘帽.md` §8（行 353）与 `exit_st_summary.md`（行 61）的“重叠 111 事件：非 ST 主样本对照”行末尾来源列均为：
  `exit_st_results.json / exit_st_compare.csv（overlap 111 行）`。
- 生成脚本 `e_analysis/exit_st_report.py` 的 `overlap111_main_nonST` 映射已同步为同一来源说明（重跑不会丢标注）。

独立检查（`verify_final_e.py`）：

| 检查 | 结果 |
|---|---|
| 报告与摘要该行来源不是裸 `exit_results.json`，包含 `exit_st_results.json` + `exit_st_compare.csv` + overlap 说明 | 通过 |
| 该行数值未变：+5.693% / +4.601% / 1.24 / 0.2186 / 111/288/110 / pre -0.141% (-0.08) / DID +0.400% (1.87, 0.0641) | 通过 |
| `exit_st_compare.csv` 同行为 `exit_st_results.json` 且数值一致 | 通过 |
| `exit_st_report.py` 来源映射包含新标注 | 通过 |
| 相对 t23 修复前基线，`e_analysis/` 仅 `E_报告_摘帽.md`、`exit_st_summary.md`、`exit_st_report.py` 三个文件 hash 变化；`exit_st_results.json`、`exit_st_compare.csv`、`exit_st_table.csv`、`exit_st_event_study_coefs.csv`、`exit_st_car_by_event.csv`、`matched_exit_st_bal.csv`、`psm_exit_st_bal_summary.json` 全部 hash 不变 | 通过 |

t25 的两份 md 数字/其余内容、t20 结果 JSON/CSV 均未变；`E_报告` §1–§7 与主样本 229 未被替换。

---

## 3. 重跑验收 — PASS

| 命令 | 结果 |
|---|---|
| `python agents/verify_final_e.py` | **16 PASS / 0 FAIL / 16** |
| `python agents/verify_still_st.py` | **53 PASS / 0 FAIL / 53**；F1/F2 finding 已消失 |
| `python agents/verify_exit_agent.py` | **92 PASS / 0 FAIL / 92** |
| `python agents/verify_t14_fixes.py` | **53 PASS / 0 FAIL / 53** |
| `python agents/selfcheck_exit_agent.py` | **9 PASS / 0 FAIL / 9**（14.22s） |
| `python agents/selfcheck_e_agent.py` | **9 PASS / 0 FAIL / 9**（14.76s） |
| `python agents/selfcheck_data_tools.py` | **25 PASS / 0 FAIL / 25**（28.20s，直接模式） |

- t8 `verify_data_tools.py` 上次在 t23 运行为 **84/0**；t24/t25 只改 TOOLS/报告/摘要/报告生成脚本，不涉及数据工具或数据文件，因此未列入 t26 必需重跑项；数据工具回归的当前直接自检为 25/25（本轮实跑）。
- 所有脚本 exit 0；`verify_still_st` 不再把正确的新定义误判为 F1，也不再把已修正来源标为 F2。

---

## 4. 只读与副作用 — PASS

- t26 复核前后（含最终脚本、t23 复核、t18/t14/自检回归）：`market.duckdb` 的 size/mtime/sha256 不变；`e_analysis/` 80 个文件 hash/mtime 不变；`TOOLS.md` hash 不变；`agents/cache` 最终为空。
- t24/t25 的允许修改已被记录：t24 `TOOLS.md` §3.6.1 文案；t25 `E_报告_摘帽.md`/`exit_st_summary.md` 来源列与 `exit_st_report.py` 映射。除这 3 个 e_analysis 文件与 TOOLS 外，没有其他 e_analysis/数据结果变化。
- t25 的 `exit_st_results.json`/`exit_st_compare.csv` 等关键结果 hash 与 t23 基线一致；数值未被 t24/t25 改变。
- 未修改 t24/t25 文件、DB、其他 e_analysis 结果；本轮只在 `agents/` 新增/更新验收脚本和本报告。

---

## 5. E 模块最终结论与仍需注意的低风险项

**可交付判定：E 模块可交付。** 17 个数据工具（t7 实现、t8 84/84、当前 selfcheck 25/25）+ 2 个分析 Agent（戴帽 `st_event_study` t10/t11 54/54；摘帽 `st_exit_study` t17/t18 92/92）+ t20 仍 ST 对照稳健性（t21 V4 157/157/314，独立 53/53）+ E 报告（`E_报告.md`、`E_报告_摘帽.md` §8、`exit_results.json`/`exit_st_results.json`）+ 各验收报告齐备；F1/F2 已关闭，无阻塞。

仍需保留在报告/答辩中的低风险项（均非新缺陷、已在 t20/t23/报告中披露）：

1. **仍 ST 对照是稳健性，不是主样本**：按未来 `[T,T+20]` 仍 ST 选对照，带后处理选择/存活偏差；识别的是“摘帽 vs 仍 ST”，不是总体摘帽效应或“摘帽 vs 正常非 ST”的唯一反事实；不得当作主结果替代。
2. **样本有限**：157/350（44.86%）匹配、193 未匹配；仅 6 个可观测特征平衡；before max|SMD|=0.779761；157 个对照中 13 个 21 日内有停牌日（t24 已正确写入 TOOLS，E 报告 §8.1 本就正确）。
3. **统计结论分层**：仍 ST 的 CAR[-1,+20] = +2.102%（t=0.62，p=0.5385，不显著）；pre CAR -0.507% 但 raw/归一化 pre Wald 均拒绝（p≈0.0016/0.00010）；DID +0.404%/日（p=0.000268）与量能 +1.028/+1.040 显著；正收益证据弱于量能与 DID 证据。
4. **方法边界**：k=1（157 个事件全部 1:1），equal=inv_k 无法互验；严格 1:3 不适用；未做伪事件日安慰剂（以替代窗口和 111 共同事件敏感性替代）；t19 strict/broad 仅背景；t20 不在 `TOOL_REGISTRY`（registry 19，含 2 个 E Agent）。
5. **主方案原有保留**：摘帽累计 CAR 对 T 日一字涨停/极端复牌事件敏感、依赖极端事件；戴帽结果与摘帽主方案均只作匹配样本内 ATT，不是总体 ATE；T-1 全停牌、摘帽非随机、对照复用/退市删失、匹配率 65.4% 等均需继续披露。
6. **未决的其它主 Agent**：`baseline_market`/`ma_backtest`/`ml_predict` 与支撑工具仍待实现；这不影响 E 模块（2 个 E Agent + 仍 ST 稳健性）的交付，但影响全项目 M2 的“≥3 个分析 Agent”总量，需 captain 在最终提交说明中明确边界。

**low findings（t26 新发现）：无。** t23 的 F1/F2 已由 t24/t25 修复并复核关闭。t24/t25 变更仅文案/来源/生成脚本映射，所有数值与 t20 关键结果 hash 未变。

**最终判定：PASS — E 模块可交付；无阻塞问题；F1/F2 已关闭；上述方法学低风险项需继续在报告中如实披露。**
