# t29 独立验收：e_analysis 目录重排（t27）+ agents/checks 重排（t28）+ 全量回归

**验收范围**：t27 的 `e_analysis/{scripts,data,results,reports,figures}/` 重排与路径同步；t28 的 `agents/checks/` 重排与 TOOLS/自检路径同步。
**日期**：2026-12-15。**验收人**：verifier（t29，attempt 1）。
**总体判定：PASS（可让用户提交）。** 目录结构、六个 verify 脚本的新路径、全部自检/验收和默认工具数值均通过；无 blocker。发现 **1 项低风险文案残留**（F1：`agents/data_agent.py` 的 note 仍有旧路径）及 **2 项说明性事项**（N1 严格字节 hash 并非 80/80，N2 历史验收报告含旧路径供参考；均不影响运行/数值）。

**本轮改动**：只更新了 `agents/checks/` 下 6 个 `verify_*.py` 的路径/导入/路径断言及少量 docstring/label（检查数量均保持不变），并新增本报告。未改 t27/t28 的实现、DB、`e_analysis/` 数值、selfcheck 或其他人的文件；`agents/checks/` 在本报告写入前仍为 14 个文件（写入后 15 个：14 + 本报告）。

---

## 1. 目录结构 — PASS

### e_analysis（81 文件）

- 根目录仅：`README.md`、`scripts/`、`data/`、`results/`、`reports/`、`figures/`（**无散落文件**）。
- 文件计数：`scripts/` **22** 个 `.py`；`data/` **23**（17 CSV + 6 JSON）；`results/` **22**（18 CSV + 4 JSON）；`reports/` **8** `.md`；`figures/` **5** `.png`；加 README = **81**。
- 80 个重排前文件全部存在，无缺失；仅新增 `README.md`。
- 原 data 23 + figures 5 的内容 hash 与重排前完全一致（见 §4）。

### agents（根 6 文件 + checks 14 文件）

- agents 根文件仅：`.gitignore`、`__init__.py`、`analysis_agents.py`、`data_agent.py`、`tool_runtime.py`、`TOOLS.md`；目录仅 `cache/`、`checks/`（`__pycache__/` 为运行时产物，验收结束已清理）。
- `checks/`：**14 个文件**（3 个 selfcheck + 6 个 verify + 5 个历史验收报告），无 `__init__.py`；本报告写入后为 15 个。`python -m agents.checks.selfcheck_data_tools` 实测可用（25/25）。
- t27/t28 的移动清单完整：`selfcheck_data_tools.py`、`selfcheck_e_agent.py`、`selfcheck_exit_agent.py`、`verify_data_tools.py`、`verify_event_agent.py`、`verify_exit_agent.py`、`verify_final_e.py`、`verify_still_st.py`、`verify_t14_fixes.py`，以及 5 个 `*_verify.md` 报告均在 `checks/`。

---

## 2. 六个 verify 脚本的路径/导入更新 — PASS

更新后均从 `Final_Project` 以新命令运行，检查数量不变：

| 脚本 | 主要路径修改 | 结果 |
|---|---|---|
| `verify_data_tools.py` | `AGENTS_DIR=checks.parent`；`PROJECT_ROOT=checks.parents[1]`；e_analysis 输入/输出改 `data/`/`results/`；`TOOLS.md` 从 agents 根读取；cache 改 `agents/cache`；data_agent/tool_runtime 从 agents 根导入；静态/自检文件路径同步 | **84 PASS / 0 FAIL** |
| `verify_event_agent.py` | 事件/匹配改 `e_analysis/data/`；`did_results.json` 改 `results/`；默认/错误/签名预期改新路径；`AGENTS_BEFORE` 改 agents 根快照；pycache 检查改 `scripts/__pycache__` | **54 PASS / 0 FAIL** |
| `verify_exit_agent.py` | 事件/匹配改 `data/`；`exit_results.json` 改 `results/`；默认/错误/签名预期改新路径；agents 快照改 agents 根；后验 pycache 改 `scripts/__pycache__` | **92 PASS / 0 FAIL** |
| `verify_still_st.py` | `events_exit`、`matched_exit_st_bal`、数据文件改 `data/`；仍 ST 结果/表/compare 改 `results/`；报告/摘要改 `reports/`；import 改 `agents.checks.verify_exit_agent`；20 个 t20 索引文件改新路径 | **53 PASS / 0 FAIL** |
| `verify_t14_fixes.py` | TOOLS 改 agents 根；`KEY_FILES` 改 agents 根 + `checks/` 组合；预期 risk 文本中的 `e_analysis/robustness.md` 改 `e_analysis/reports/robustness.md`；cache 改 agents/cache | **53 PASS / 0 FAIL** |
| `verify_final_e.py` | 报告/摘要/生成脚本/compare/results 改 `reports/`/`scripts/`/`results/`；TOOLS 改 agents 根；`t23` 旧扁平基线按 basename 映射；t25/t27 数值不变量检查限定 t20 数值 CSV/data（`exit_st_results.json` 仅 params 路径变化，数值由 `verify_still_st` 复核） | **16 PASS / 0 FAIL** |

- 没有放宽数值断言/文件检查；`verify_event_agent` 54、`verify_exit_agent` 92、`verify_still_st` 53、`verify_t14_fixes` 53、`verify_data_tools` 84、`verify_final_e` 16 的数量与 t23/t26 一致。
- 实测没有因 `checks/` 无 `__init__.py` 导致导入失败：`agents.checks.*` 以 namespace package 被加载。
- `verify_final_e` 的唯一适配：t27 重排后旧验证器以扁平路径读取 t23 基线已不适用；按 basename 映射后，t20 的 compare/table/coefs/car/data 哈希保持，`exit_st_results.json` 的 params 路径变化不再误判为数值变化；其数值由 `verify_still_st` 独立重算 53/53 覆盖。

---

## 3. 全量回归 — PASS

均在 `Final_Project` 下运行；exit 0：

| 命令 | 结果 | 耗时/说明 |
|---|---|---|
| `python agents/checks/selfcheck_data_tools.py` | **25 PASS / 0 FAIL / 25** | 30.1s（内部 28.51s） |
| `python -m agents.checks.selfcheck_data_tools` | **25 PASS / 0 FAIL / 25** | 29.7s（内部 28.23s） |
| `python agents/checks/verify_data_tools.py` | **84 PASS / 0 FAIL / 84** | 121.3s（>30s：全量数据工具验收 + 两次 selfcheck；正常） |
| `python agents/checks/selfcheck_e_agent.py` | **9 PASS / 0 FAIL / 9** | 16.1s |
| `python agents/checks/verify_event_agent.py` | **54 PASS / 0 FAIL / 54** | 25.1s |
| `python agents/checks/selfcheck_exit_agent.py` | **9 PASS / 0 FAIL / 9** | 15.8s |
| `python agents/checks/verify_exit_agent.py` | **92 PASS / 0 FAIL / 92** | 22.4s |
| `python agents/checks/verify_still_st.py` | **53 PASS / 0 FAIL / 53** | 7.8s；无 F1/F2 finding |
| `python agents/checks/verify_t14_fixes.py` | **53 PASS / 0 FAIL / 53** | 11.8s |
| `python agents/checks/verify_final_e.py` | **16 PASS / 0 FAIL / 16** | 4.3s |

**默认工具复现**（新命令/新路径下调用）：

- `st_event_study()`：`params.events_file=e_analysis/data/events.csv`、`matched_file=e_analysis/data/matched.csv`；`att_car_20=-0.23695769586422671`（-23.696%）、`did_coef=-0.012067398507102678`（-1.207%/日）；n=355/923/341。
- `st_exit_study()`：`events_file=e_analysis/data/events_exit.csv`、`matched_file=e_analysis/data/matched_exit.csv`；`att_car_20=+0.056717167302239704`（+5.672%）、`did_coef=+0.005390281428230209`（+0.539%/日）；n=229/586/224。
- 与 `results/did_results.json`、`results/exit_results.json` 的默认数值一致（`verify_event_agent` 54/54、`verify_exit_agent` 92/92 内逐 metric ≤1e-9 断言）；`verify_still_st` 的仍 ST 默认值也独立复算 53/53。

---

## 4. 只读、内容 hash 与清理 — 总体 PASS，附两项说明

### DB / cache / pycache

- `market.duckdb`：size **1,329,082,368**、sha256 `8bf81289b9e15586…`；与 t26 基线 **完全相同**（t27/t28/t29 未改 DB）。
- `agents/cache`：验收后为空；`e_analysis` 无 `__pycache__`；`agents/__pycache__` 和 `agents/checks/__pycache__` 为运行时产物，验收结束已清理。
- t29 只改/新增 `agents/checks/verify_*.py` 与本报告；未改 t27/t28 实现、DB、e_analysis 数值。

### 与重排前（t26 基线）的内容 hash

- 80 个原文件按 basename 映射后：**50 个 hash 完全一致**；**30 个变化**均为 t27 的路径同步：
  - 22 个 `scripts/*.py`（路径/docstring/参数默认值同步）；
  - 5 个 `reports/*.md`（`E_报告.md`、`E_报告_摘帽.md`、`exit_robustness.md`、`exit_st_summary.md`、`robustness.md`）；
  - 3 个 results：`exit_results.json`、`exit_st_results.json`（`params` 中 events/matched/engine 等路径）、`exit_compare_enter_exit.csv`（source 路径）。
- **data 23 + figures 5 全部 28 个 hash 一致**；其余 results 与 reports 的数值/结论未变（t20 数字由 `verify_still_st` 53/53 独立复算；t18 92/92；t11 54/54；compare/table/coefs/car 哈希与 t23 基线一致）。
- **N1（说明，不是数值问题）**：严格按“80 个文件 hash 全部不变”核验并不成立（30 个路径同步文件 hash 变化）。这是 t27 路径同步的必要结果（t27 已声明“数值、定义、结论未变”；data+figures hash 全同）；如验收要求字节级 80/80，需要接受路径同步例外。无 blocker。

---

## 5. 旧路径残留 — PASS（运行代码/TOOLS 仅 1 条低风险文案残留）

搜索对象：agents 根 `.py`、`agents/checks/*.py`、`e_analysis/scripts/*.py`、`agents/TOOLS.md`、`e_analysis/reports/*.md`、`e_analysis/README.md`、`agents/checks/*.md`。

| 范围 | 旧路径残留 |
|---|---|
| `agents/TOOLS.md` | **0** |
| `e_analysis/reports/*.md` | **0** |
| `e_analysis/scripts/*.py` | **0** |
| 六个 `agents/checks/verify_*.py`（t29 更新后） | **0**（且不含旧 `agents/verify_*`/`agents/selfcheck_*` 运行命令） |
| `agents/` 根 `analysis_agents.py`、`tool_runtime.py` 等 | **0** |
| `agents/data_agent.py` | **1 处**：第 2118 行 `build_st_events` 的 note 仍写“与 `e_analysis/events.csv` 一致” |
| `agents/checks/*.md` 历史验收报告 | 5 个文件含旧路径/旧命令（见下） |

**F1（低，非阻塞）**：`agents/data_agent.py:2118` 的 note 字符串仍含 `e_analysis/events.csv`；新路径应为 `e_analysis/data/events.csv`。这是输出 note 的文案，不参与计算，不影响 `build_st_events` 数据/数值或 t8 84/84。建议 owner 顺手修正；t29 未改实现文件。

**N2（历史报告，说明）**：`data_tools_verify.md`、`event_agent_verify.md`、`exit_agent_verify.md`、`final_e_verify.md`、`still_st_verify.md` 是 t8/t11/t18/t26/t23 的历史验收报告，仍保留旧 `e_analysis/...`、`agents/verify_*`、`agents/selfcheck_*` 描述；它们不参与运行，t29 范围只要求新报告/六个 verify 脚本路径，不修改历史报告。旧命令现在应改为 `python agents/checks/...`。

---

## 6. 发现与最终结论

### 发现

- **F1（低）**：`agents/data_agent.py:2118` 的 `build_st_events` note 旧路径 `e_analysis/events.csv`；建议改为 `e_analysis/data/events.csv`。无计算/结果影响。
- **N1（说明）**：80 个旧文件严格 hash 并非全部保持：30 个为 t27 路径同步变化；data 23 + figures 5 全同，数值经独立验证未变。
- **N2（历史）**：5 个历史验收报告保留旧路径/旧命令；仅供查阅，不影响当前运行与新路径。

### 判定

- 结构 **PASS**；六个 verify 脚本新路径 **PASS**；全部自检/验收 **PASS**；默认 `st_event_study`/`st_exit_study` 数值 **PASS**；DB 只读 **PASS**；旧路径在运行代码/TOOLS/e_analysis 报告 **PASS**（仅 F1 低风险 note）；cache/`__pycache__` 已清理。
- **无 blocker，可让用户提交。** 建议提交前（可选、低风险）修正 F1 的 note 文案；其余 N1/N2 属记录/历史说明。
