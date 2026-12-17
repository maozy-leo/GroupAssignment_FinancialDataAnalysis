# t33 独立验收：三类补充事件数据、结果与报告（停牌复牌 / 涨停 / 跌停 / 极端上涨 / 极端下跌）

**验收对象**：t31 的 `e_analysis/{data,scripts}/extra_*` 与 t32 的 `e_analysis/{results,reports,figures}/extra_*`（最新仓库 `GroupAssignment_FinancialDataAnalysis-main-latest/Final_Project`）。
**日期**：2026-12-15。**验收人**：verifier（t33，attempt 1）。**DB**：`C:\Users\86135\Desktop\第二次小组作业\market.duckdb`（`MARKET_DB` 指定，只读）。
**总体判定：PASS — 补充事件结果与报告可接受/可交付；无 blocker。** 独立复算 50 PASS / 0 FAIL，数值与 `extra_results.json`/`extra_table.csv` 一致；仅 **1 项低风险文档缺口**（F1：`e_analysis/README.md` 与 `agents/TOOLS.md` 尚未索引新 `extra_*`，按任务记录、不阻塞）。

**本轮产物**：`agents/checks/verify_extra_results.py`（50 PASS / 0 FAIL）与 `agents/checks/extra_event_verify.md`。**未修改** t31/t32 的 `e_analysis` 文件、DB、C 文件或实现；仅新增本验收脚本/报告。可选运行的 `verify_extra.py`（t31 数据层）45/45，重写 `reports/extra_verification.md` 后内容 hash 不变、mtime 已恢复至 t33 基线。

---

## 1. 契约/结构 — PASS

- `results/extra_results.json`：严格 **7** 字段（`agent/as_of/universe/params/metrics/conclusion/risk`）；`agent=extra_event_study`；`as_of=2026-12-11`；`universe` 为 **5232** 个排序 `list[str]`；`metrics` 5 类；递归数值检查无 NaN/inf（bool 排除）；`conclusion` 与 5 类 `[0,+5]` 主估计一致；`risk` 7 条。
- 5 类均含 `[0,+5]` 与 `[0,+20]` 的 coef/SE/t/p；`[1,+20]` 等扩展窗口。
- 输出文件：`extra_table.csv` **105** 行、`extra_car_by_event.csv` **18175** 行、`extra_event_study_coefs.csv` **605** 行、`extra_robustness.csv` **80** 行；`E_报告_补充事件.md` 存在（23,407 B）；两张图存在；t31 的 5 组 events/matched 文件存在。
- `E_报告_补充事件.md` 8 节齐全：摘要、数据/定义、方法、主结果、方向/异质性与稳健性、识别与局限、与 ST 主研究关系、可复算。
- **README/TOOLS 索引：** `e_analysis/README.md` 的 `extra_` 引用 **0**；`agents/TOOLS.md` 也 **0**。按任务记录为 **F1（低）**，不阻塞；`E_报告_补充事件.md` 本身对 `extra_*` 文件引用正确、无旧扁平路径。

---

## 2. 独立复算 — PASS（真独立；未调用 extra_estimate/extra_common/did_estimate 的函数）

**方法**：本脚本从 DB 重新查询价格/成交量/换手，按 t31 matched 的 treated+controls 构造 121 日窗口（τ=-60..+60），自写：
- 日收益 = `adj_close[t]/adj_close[t-1]-1`，`tradable=false` 日收益=0；
- 事件层 AR = treated 窗口和/均值 − 有效对照等权；行级 WLS（treated 权重 1、control 权重 1/k_valid）；按 treated symbol 聚类 CR1，`K=2`；
- 量能：pre `[-60,-11]` 可交易日基准（≥10 日）、`log(volume/base)` / `log(turnover/base)`，pooled `[0,+60]` 1%/99% winsor，窗口 `[0,+20]` 均值（≥5 有效日），事件层差；
- 窗口缺失按 0、有效日条件等与事件层定义一致。

| 事件 | 窗口 | 独立 coef（ATT） | 独立 SE | 独立 t | 独立 n_events | t32 结果 coef |
|---|---:|---:|---:|---:|---:|---:|
| 停牌复牌 | [0,+5] | **+0.064445999377** (+6.445%) | 0.008486208804 | 7.594204 | 825 | 0.064445999377 |
| 停牌复牌 | [0,+20] | +0.062108379053 | 0.011027318189 | 5.632229 | 825 | 0.062108379053 |
| 涨停 | [0,+5] | **+0.108515324150** (+10.852%) | 0.001762851043 | 61.556718 | 4974 | 0.108515324150 |
| 涨停 | [0,+20] | +0.096128593717 | 0.002588796810 | 37.132537 | 4974 | 0.096128593717 |
| 跌停 | [0,+5] | **−0.088914944229** (−8.891%) | 0.001627481351 | −54.633464 | 4956 | −0.088914944229 |
| 跌停 | [0,+20] | −0.085080583487 | 0.002528749163 | −33.645323 | 4956 | −0.085080583487 |
| 极端上涨 | [1,+20] | **−0.018860605321** (−1.886%) | 0.003252621123 | −5.798587 | 4851 | −0.018860605321 |
| 极端上涨 | [0,+5] | +0.117038236497 | 0.002188193592 | 53.486235 | 4851 | +0.117038236497 |
| 极端上涨 | [0,+20] | +0.108423351187 | 0.003526418530 | 30.746025 | 4851 | +0.108423351187 |
| 极端下跌 | [0,+20] | **−0.061194647139** (−6.119%) | 0.004178442402 | −14.645325 | 2569 | −0.061194647139 |
| 极端下跌 | [0,+5] | −0.084936746016 | 0.002392785047 | −35.497023 | 2569 | −0.084936746016 |

**量能独立复算（[0,+20]）**：

| 事件 | log_vol coef (SE; t; n) | log_turn coef (SE; t; n) |
|---|---|---|
| 停牌复牌 | +0.377863888394 (0.021359543078; 17.690635; 824) | +0.369302322381 (0.021560859498; 17.128367; 821) |
| 涨停 | +0.500232908148 (0.009264988651; 53.991745; 4973) | +0.501173917172 (0.009396278483; 53.337491; 4954) |
| 跌停 | +0.152654067379 (0.009791472117; 15.590512; 4951) | +0.157463990156 (0.009841284502; 16.000349; 4924) |
| 极端上涨 | +0.460001314344 (0.009278645816; 49.576342; 4847) | +0.441179588541 (0.009548171229; 46.205664; 4839) |
| 极端下跌 | +0.097495156320 (0.013122424424; 7.429660; 2565) | +0.093099125497 (0.013234154835; 7.034762; 2548) |

- 上述所有 coef/SE 与 `extra_results.json` / `extra_table.csv` 的差异均 **≤1e-9**；t 的差异 ≤1e-8；n_events 一致；`extra_car_by_event` 的分组均值 [0,+5]/[0,+20]/[1,+20] 与结果 ATT 一致；`extra_table` 关键单元一致。
- 事件数/对照/行数：停牌 **825/2470/3295**；涨停 **4974/14870/19844**；跌停 **4956/14779/19735**；极端上涨 **4851/14547/19398**；极端下跌 **2569/7677/10246**。事件文件全量：**828 / 46060 / 19569 / 4864 / 2587**。
- 匹配抽样：停牌 828（全部）；涨停 **5000**；跌停 **5000**；极端上涨 4864；极端下跌 2587；覆盖率 **99.64% / 10.80% / 25.33% / 99.73% / 99.30%**。固定种子：`extra_common.MATCH_SEED=20261217`，`extra_events_summary.meta.match_seed=20261217`，规则 limit_up=seed、limit_down=seed+1（20261218）；`build_extra_events.py` 的 `seed_offset` 为 0/1。

---

## 3. 稳健性口径/报告 — PASS

- 报告明确把涨跌停/极端波动称为 **内生/技术性事件**，并写明 **不能写成无条件因果**、不能与 ST 研究 ATT 等同；风险列表也明确 T 日收益被限价截断、极端事件本身由 T 日收益定义。
- 披露了：T 日机械效应；“T 日收益不能作为连续处理效应”；`[1,+20]` 衰减/反转（涨停 +0.22% 不显著、极端上涨 -1.89%、极端下跌 +3.22%、停牌复牌 +2.21%）；预趋势（pre CAR、pre[-10,-2]、归一化 pre Wald）；T-40 安慰剂；严格 k=3；剔除 T 日一字/极端；替代窗口；年份描述性异质性；SMD（after max 约 0.100–0.247，除 limit_up 外明显 >0.1）；limit_up/down 仅 5,000 事件（覆盖 10.80%/25.33%）。
- `extra_results.json` 的 `risk` 7 条覆盖内生/技术性、停牌复牌机制、匹配/SMD、覆盖/外部效度、事件依赖/定义、估计推断、数据实现；`conclusion` 与 metrics 的 5 组主估计一致。
- 未发现把描述性/内生事件写为连续因果效应的表述；结论边界表述为“给定事件定义与匹配样本内的事件层关联，不是总体 ATE”。

---

## 4. 只读、旧 E/C 文件与数据层验证 — PASS

- **DB**：size 1,329,082,368 B、sha256 `8bf81289b9e15586…`；与 t33 基线/此前 t29 一致；t33 期间 size/mtime/sha 不变。
- **e_analysis**：**115** 文件（81 个 t29 旧文件 + 34 个 t31/t32 新增：30 个 `extra_*` + 4 个非 `extra_` 前缀的 `build_extra_events.py`、`psm_extra.py`、`verify_extra.py`、`E_报告_补充事件.md`）；t33 前后全部 115 个文件 hash/mtime 不变。
- **旧 E 81 文件**：与 t26 前重排基线按 basename 比较仍为 50 个 hash 相同、30 个 t27 路径同步变化，无 t31/t32 新增的额外变化；t31/t32 未改旧 E 数值/文件。
- **C 文件**：`c_analysis/` 44 个文件 + `agents/analysis_agents_c.py` hash/mtime 与基线一致，未改。
- **cache/pycache**：`agents/cache` 空；`agents/__pycache__`、`agents/checks/__pycache__` 已清理；e_analysis 无 `__pycache__`。
- **数据层可选验证**：`python e_analysis/scripts/verify_extra.py` → **45 PASS / 0 FAIL / 45**（11.8s）；其重写 `reports/extra_verification.md` 内容 hash 不变、mtime 已恢复；未改数值。
- **静态**：`extra_estimate.py` 通过 `MARKET_DB`/相对默认路径取 DB，无 `C:\` 绝对路径、无关键结果硬编码；`extra_report.py` 只读结果并生成报告；固定种子仅在 t31 抽样（`np.random.default_rng`）。

---

## 5. 旧回归抽查 — PASS（3 项；环境较慢）

| 命令 | 结果 |
|---|---|
| `python agents/checks/selfcheck_e_agent.py` | 9 PASS / 0 FAIL / 9（18.3s） |
| `python agents/checks/verify_event_agent.py` | 54 PASS / 0 FAIL / 54（27.3s） |
| `python agents/checks/selfcheck_exit_agent.py` | 9 PASS / 0 FAIL / 9（wall 576s；其中 st_event 回归 565s，环境慢，非失败） |

- `verify_exit_agent` 在本轮后台启动后被环境拖慢超过 10 分钟，未等待完成；它在 t29 为 **92/92**，t31/t32 未改 `agents/` 或旧 E 结果。其它旧检查未逐项重跑；本次抽查已满足至少 2–3 项，且旧 E 81 / DB / C 的 hash 未变。
- `extra_estimate.py` 全量重跑（约 100s）未执行；独立复算已覆盖 5 组主窗口和量能，结果与 t32 输出逐项一致；t32 脚本为确定性计算（无随机，除 t31 固定种子抽样数据）。

---

## 6. 发现与最终判定

### 发现

- **F1（低，非阻塞）**：`e_analysis/README.md` 与 `agents/TOOLS.md` 尚未索引 t31/t32 新增的 `extra_*` 脚本/数据/结果/报告（`extra_` 引用均为 0）。`E_报告_补充事件.md` 内路径引用正确；建议后续任务补 README/TOOLS 索引。t33 未修改 README/TOOLS（按任务仅记录）。
- 无其它发现：契约、独立数值、口径披露、只读、数据层验证均通过。`README` 未更新是任务明确允许记录的后续项，不阻塞补充事件结果。

### 判定

**PASS — 补充事件数据与结果可接受/可交付；no blocker。** 独立复算与 t32 结果在 5 组主窗口、量能、计数/覆盖/固定种子、表/事件 CAR 上一致；报告口径非因果、稳健性披露充分；DB/旧 E/C 文件未变。F1 仅文档索引，留给后续任务。

---

# t34–t35 复核：F1 关闭与补充事件文档确认

**日期**：2026-12-15。**验收人**：verifier（t35，attempt 1）。
**范围**：t34 已补 `e_analysis/README.md` 与 `agents/TOOLS.md` 的 `extra_*` 索引；本轮只更新 `verify_extra_results.py` 的 F1 断言并复核，未改 t31/t32/t34 文件、e_analysis 数值、DB、C。

## F1（原：README/TOOLS 未索引 extra_*）— 已关闭

- `verify_extra_results.py` 不再要求 README/TOOLS 的 `extra_` 引用数为 0；改为：
  - 抽取 README/TOOLS 中 `extra_*` 文件/通配路径引用（README 52 个、TOOLS 26 个），逐一按新目录布局/递归 wildcard/具体路径解析；**unresolved 均为 0**。
  - README 实际计数与文本一致：**scripts 29 / data 40 / results 27 / reports 11 / figures 7**（与目录实际一致；README 顶部“29 个 .py/40 个文件/27 个文件/11 个 .md/7 个 PNG”均存在）。
  - `TOOLS.md` §3.6.2 明确：补充事件层**非独立 @tool**、**不是已注册 @tool**、**registry 仍为 19**、**E 分析 Agent 仍为 2 个**；README/TOOLS 均无“仅 ST 两类事件/仅 ST 事件”旧表述。
- t34 的 F1（未索引）已修复；t33 报告中的 F1 低风险项关闭。

## 低风险说明（非阻塞）

- **N1**：README 与 TOOLS 各仍有 1 次泛称 `e_analysis/extra_*`（非具体文件；按递归 wildcard 可解析到 extra 文件）。t34 的“无旧扁平 `e_analysis/extra_*`”若指具体旧文件路径则成立；若要求字面 glob，应改为 `e_analysis/{scripts,data,results,reports,figures}/extra_*` 或具体清单。不影响索引/结果，建议后续顺手精化。

## 重跑结果

| 命令 | 结果 |
|---|---|
| `MARKET_DB=... python agents/checks/verify_extra_results.py` | **53 PASS / 0 FAIL / 53**（160.1s；含独立复算；F1 关闭；N1 低） |
| `MARKET_DB=... python e_analysis/scripts/verify_extra.py` | **45 PASS / 0 FAIL / 45**（11.3s；报告字节相同、mtime 已恢复） |
| `python agents/checks/verify_t14_fixes.py` | **53 PASS / 0 FAIL / 53**（15.1s） |
| `python agents/checks/selfcheck_e_agent.py` | **9 PASS / 0 FAIL / 9**（18.7s） |

- 只读：DB size/sha 不变；e_analysis 115 文件 hash/mtime（含恢复 `extra_verification.md` mtime）与 t35 基线一致；README/TOOLS hash 不变；cache 空；`__pycache__` 已清理。
- **最终判定：PASS — F1 已关闭；补充事件文档/结果可交付；N1 为可选低风险文案说明，不阻塞。**

