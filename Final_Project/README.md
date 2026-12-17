# E 选题（ST 戴帽/摘帽事件研究）— `e_analysis/` 目录说明

本目录是期末项目 E 选题（因果推断）的分析工作区。当前结构已按“代码 / 数据 / 结果 / 报告 / 图”分目录；**所有脚本、报告和路径均已同步到新位置**，不改变任何数值、定义或结论。

除 ST 戴帽/摘帽主研究外，本目录还包含 t31/t32 的**补充事件层**：停牌复牌、涨停/跌停、极端上涨/极端下跌，以及对应事件研究/描述性结果与报告。t38 已将这 5 类事件封装为与 `st_event_study`/`st_exit_study` 同级的注册 `@tool`（`agents/analysis_agents_extra.py`），`TOOL_REGISTRY=24`（17 数据工具 + 7 分析 Agent，其中 E Agent 7 个）；C 的 3 个 Agent 仍按 C README 显式 import，不自动注册。补充事件仍只作事件研究/描述性关联，不是“同一套 PSM+DID”的强因果结论；详见 §2.4 与 `reports/E_报告_补充事件.md`。

## 1. 目录地图

```
e_analysis/
├── README.md                 # 本文件
├── scripts/                  # 29 个 .py：事件构建、PSM、估计、稳健性、绘图、报告、独立复核（含 extra_* 补充事件）
├── data/                     # 40 个文件：事件表、匹配样本、平衡/未匹配、alt_matched、summary JSON（含 extra_*）
├── results/                  # 27 个文件：估计结果 JSON/CSV、事件研究序列、稳健性/异质性/对比/仍 ST/补充事件
├── reports/                  # 11 个 .md：主报告、摘帽报告、摘要、稳健性、验证、补充事件报告
└── figures/                  # 7 个 PNG：戴帽/摘帽/仍 ST 平行趋势、对比、安慰剂、补充事件两张图
```

### 1.1 `scripts/`（29 个）

| 阶段 | 脚本 | 作用 |
|---|---|---|
| 戴帽事件 | `build_events.py` | 从 `market.duckdb` 构建戴帽（ST 进入）事件表 → `data/events.csv`、`data/events_summary.json` |
| 戴帽匹配 | `psm_match.py` | 事件前特征 PSM（1:k）→ `data/matched.csv`、`balance.csv`、`unmatched.csv`、`psm_summary.json` |
| 戴帽估计 | `did_estimate.py` | 事件层 AR/ATT、事件研究、DID、量能 → `results/did_results.json` 等与 `reports/did_summary.md` |
| 戴帽稳健性 | `robustness.py` | 替代窗口、安慰剂、严格 1:3、剔除、趋势调整、替代匹配 → `results/robustness.csv`、`robustness_aux.json`、`placebo_series.csv`、`data/alt_matched_*.csv`、`reports/robustness.md` |
| 戴帽绘图 | `plot_robustness.py` | `figures/parallel_trend.png`、`figures/placebo.png` |
| 戴帽复核 | `verify_events.py`、`verify_did.py`、`verify_robustness.py` | 独立核验事件表、DID 结果、稳健性（控制台 PASS/FAIL；不写 DB） |
| 摘帽事件 | `build_events_exit.py` | 构建 ST 摘帽事件表 → `data/events_exit.csv`、`data/events_exit_summary.json` |
| 摘帽匹配 | `psm_exit.py` | 摘帽主方案（非 ST 对照）匹配 → `data/matched_exit.csv`、`balance_exit.csv`、`unmatched_exit.csv`、`psm_exit_summary.json` |
| 摘帽匹配（仍 ST） | `psm_exit_st.py`、`psm_exit_st_bal.py` | 仍 ST 对照 strict 基线（t19）与平衡版（t21）匹配 → `data/matched_exit_st*.csv`、`balance_exit_st*.csv`、`unmatched_exit_st*.csv`、`psm_exit_st*summary.json` |
| 摘帽估计 | `exit_estimate.py` | 摘帽主结果、稳健性、异质性、戴帽对比 → `results/exit_results.json`、`exit_key_numbers.csv`、`exit_robustness.csv`、`exit_heterogeneity.csv`、`exit_compare_enter_exit.csv`、`exit_car_by_event.csv`、`exit_event_study_coefs.csv`、`exit_parallel_trend_summary.csv`、`exit_placebo_series.csv` |
| 摘帽报告 | `exit_report.py` | 生成 `reports/E_报告_摘帽.md` 与 `reports/exit_robustness.md` |
| 摘帽绘图/复核 | `exit_plot.py`、`exit_verify.py` | `figures/exit_parallel_trend.png`、`figures/exit_compare_enter_exit.png`；独立复核并写 `reports/exit_verification.md` |
| 仍 ST 对照 | `exit_st_estimate.py`、`exit_st_report.py`、`exit_st_plot.py` | t20 仍 ST 对照（t21 平衡版）估计/表/对比/图；`exit_st_report.py` 生成 `reports/exit_st_summary.md` 并在 `reports/E_报告_摘帽.md` 末尾追加 §8（幂等） |
| 摘帽复核 | `verify_exit_events.py`、`verify_exit_st.py`、`verify_exit_st_bal.py` | 核验摘帽事件表、仍 ST strict/bal 匹配（控制台 PASS/FAIL） |
| 补充事件数据/匹配（t31） | `extra_common.py`、`build_extra_events.py`、`psm_extra.py` | 构建停牌复牌/涨停/跌停/极端上涨/下跌事件表与 1:3 最近邻对照 → `data/extra_events_*`、`extra_matched_*`、`extra_events_summary.json`、`extra_summary.json` |
| 补充事件估计（t32） | `extra_estimate.py` | 5 类事件层 ATT、事件研究、DID、量能、稳健性；复用 `did_estimate.py` 核心，约 100s → `results/extra_results.json`、`extra_table.csv`、`extra_car_by_event.csv`、`extra_event_study_coefs.csv`、`extra_robustness.csv` |
| 补充事件报告/图/复核 | `extra_report.py`、`extra_plot.py`、`verify_extra.py` | 生成 `reports/E_报告_补充事件.md`、`reports/extra_robustness.md`；`figures/extra_att_windows.png`、`extra_event_study.png`；独立复核 `reports/extra_verification.md` |

> 脚本均从文件位置自行解析路径：`HERE = scripts/`、`E_ROOT = e_analysis/`、数据库默认 `HERE.parents[3]/market.duckdb`；因此从 `Final_Project/` 或 `e_analysis/` 根目录运行都可以，默认读写新目录。`robustness.py` 的 `import did_estimate`、`import psm_match` 与 `psm_exit_st_bal.py` 的 `import psm_exit_st` 均解析为同目录 `scripts/` 模块（运行时脚本目录已在 `sys.path`）。

### 1.2 `data/`（40 个；样本定义与匹配产物）

- 戴帽：`events.csv`、`events_summary.json`、`matched.csv`、`balance.csv`、`unmatched.csv`、`psm_summary.json`
- 戴帽替代匹配：`alt_matched_1to1_caliper.csv`、`alt_matched_1to3_nocaliper.csv`、`alt_matched_1to1_nocaliper.csv`
- 摘帽：`events_exit.csv`、`events_exit_summary.json`、`matched_exit.csv`、`balance_exit.csv`、`unmatched_exit.csv`、`psm_exit_summary.json`
- 摘帽仍 ST strict/bal：`matched_exit_st.csv`、`balance_exit_st.csv`、`unmatched_exit_st.csv`、`psm_exit_st_summary.json`、`matched_exit_st_bal.csv`、`balance_exit_st_bal.csv`、`unmatched_exit_st_bal.csv`、`psm_exit_st_bal_summary.json`
- 补充事件（t31）：`extra_events_suspend_resume.csv`、`extra_events_limit_up.csv`、`extra_events_limit_down.csv`、`extra_events_extreme_move.csv`、`extra_events_extreme_move_pos.csv`、`extra_events_extreme_move_neg.csv`、`extra_events_all.csv`、`extra_events_summary.json`、`extra_summary.json`、`extra_matched_suspend_resume.csv`、`extra_matched_limit_up.csv`、`extra_matched_limit_down.csv`、`extra_matched_extreme_move_pos.csv`、`extra_matched_extreme_move_neg.csv`、`extra_matched_all.csv`、`extra_balance.csv`、`extra_unmatched.csv`

### 1.3 `results/`（27 个；估计结果）

- 戴帽：`did_results.json`、`did_results_table.csv`、`car_by_event.csv`、`event_study_coefs.csv`、`parallel_trend_summary.csv`、`placebo_series.csv`、`robustness.csv`、`robustness_aux.json`
- 摘帽：`exit_results.json`、`exit_key_numbers.csv`、`exit_car_by_event.csv`、`exit_event_study_coefs.csv`、`exit_robustness.csv`、`exit_heterogeneity.csv`、`exit_compare_enter_exit.csv`、`exit_parallel_trend_summary.csv`、`exit_placebo_series.csv`
- 仍 ST 对照：`exit_st_results.json`、`exit_st_table.csv`、`exit_st_car_by_event.csv`、`exit_st_event_study_coefs.csv`、`exit_st_compare.csv`
- 补充事件（t32）：`extra_results.json`、`extra_table.csv`、`extra_car_by_event.csv`、`extra_event_study_coefs.csv`、`extra_robustness.csv`

### 1.4 `reports/`（11 个）

- `E_报告.md`：戴帽主报告（人工汇总稿；数字源 `results/did_*`、`robustness*`、`verify_report.md`）
- `E_报告_摘帽.md`：摘帽主报告（`exit_report.py` 生成 §1–§7；`exit_st_report.py` 追加 §8）
- `did_summary.md`、`robustness.md`：由 `did_estimate.py`、`robustness.py` 生成
- `exit_robustness.md`：由 `exit_report.py` 生成；`exit_st_summary.md`：由 `exit_st_report.py` 生成
- `exit_verification.md`：由 `exit_verify.py` 生成；`verify_report.md`：独立复核汇总稿
- `E_报告_补充事件.md`：t32 补充事件报告（`extra_report.py` 生成，8 节）；`extra_robustness.md`：补充事件稳健性长表说明（同脚本）；`extra_verification.md`：t31 数据层独立复核（`verify_extra.py`；t33 另有 `agents/checks/extra_event_verify.md` 50/0 验收报告）

### 1.5 `figures/`（7 个，不移动）

`parallel_trend.png`、`placebo.png`（`plot_robustness.py`）；`exit_parallel_trend.png`、`exit_compare_enter_exit.png`（`exit_plot.py`）；`exit_st_parallel_trend.png`（`exit_st_plot.py`）；`extra_att_windows.png`、`extra_event_study.png`（`extra_plot.py`，需 Pillow）。

## 2. 主流程与脚本运行顺序

推荐在 `Final_Project/` 根目录下执行（`python` 为系统 Python；绘图使用带 Pillow 的 bundled Python）。

### 2.1 戴帽（ST 进入）主线

```text
build_events.py           # market.duckdb → data/events.csv + events_summary.json
  → verify_events.py      # 66 checks
psm_match.py              # data/events.csv → data/matched.csv + balance/unmatched/psm_summary
did_estimate.py           # data/matched.csv → results/did_* + reports/did_summary.md
  → verify_did.py         # 505 checks
robustness.py             # data/events.csv + matched.csv + results/did_results.json
                          #   → results/robustness*.csv/json、placebo_series.csv
                          #   → data/alt_matched_*.csv、reports/robustness.md
  → verify_robustness.py  # 240 checks
plot_robustness.py        # results/* → figures/parallel_trend.png、placebo.png
```

命令示例（根目录）：

```bash
python e_analysis/scripts/build_events.py
python e_analysis/scripts/psm_match.py
python e_analysis/scripts/did_estimate.py
python e_analysis/scripts/robustness.py
python e_analysis/scripts/plot_robustness.py       # 需要 Pillow
python e_analysis/scripts/verify_events.py
python e_analysis/scripts/verify_did.py
python e_analysis/scripts/verify_robustness.py
```

### 2.2 摘帽（ST 退出）主线与仍 ST 对照

```text
build_events_exit.py      # → data/events_exit.csv + events_exit_summary.json
  → verify_exit_events.py # 55 checks
psm_exit.py               # 非 ST 对照主方案 → data/matched_exit.csv + balance_exit/unmatched_exit/psm_exit_summary
exit_estimate.py          # data/matched_exit.csv + events_exit.csv + results/did_results.json
                          #   → results/exit_* ；要求 results/did_results.json 已存在
exit_report.py            # results/exit_* + data/* → reports/E_报告_摘帽.md（§1–§7）+ reports/exit_robustness.md
exit_plot.py              # → figures/exit_parallel_trend.png、exit_compare_enter_exit.png
exit_verify.py            # 180 checks → reports/exit_verification.md

psm_exit_st.py            # 仍 ST strict 基线（t19） → data/matched_exit_st.* + psm_exit_st_summary.json
psm_exit_st_bal.py        # 仍 ST 平衡版（t21 V4）→ data/matched_exit_st_bal.* + psm_exit_st_bal_summary.json
  → verify_exit_st.py / verify_exit_st_bal.py   # 29 / 27 checks
exit_st_estimate.py       # data/matched_exit_st_bal.csv + matched_exit.csv + psm_*summary + results/exit_results.json + did_results.json
                          #   → results/exit_st_*（表/逐事件/事件研究/对比/JSON）
exit_st_report.py         # → reports/exit_st_summary.md；向 reports/E_报告_摘帽.md 追加 §8（可重复运行）
exit_st_plot.py           # → figures/exit_st_parallel_trend.png
```

命令示例（根目录；绘图用 bundled Python）：

```bash
python e_analysis/scripts/build_events_exit.py
python e_analysis/scripts/psm_exit.py
python e_analysis/scripts/exit_estimate.py
python e_analysis/scripts/exit_report.py
python e_analysis/scripts/exit_plot.py
python e_analysis/scripts/exit_verify.py
python e_analysis/scripts/psm_exit_st.py
python e_analysis/scripts/psm_exit_st_bal.py
python e_analysis/scripts/exit_st_estimate.py
python e_analysis/scripts/exit_st_report.py
python e_analysis/scripts/exit_st_plot.py
```

> 顺序约束：`exit_estimate.py` 依赖 `results/did_results.json`；`exit_report.py` 应在 `exit_st_report.py` 之前运行（后者会在报告末尾追加 §8）；`exit_st_estimate.py` 依赖 `results/exit_results.json` 与 `data/matched_exit_st_bal.csv`；若已有 `data/` 但缺少 `results/`，先从 `did_estimate.py` 开始。

### 2.3 工具封装与报告

- `agents/analysis_agents.py` 封装 `st_event_study()` / `st_exit_study()`，只读复用 `e_analysis/scripts/did_estimate.py`；默认输入已改为：
  - `e_analysis/data/events.csv`、`e_analysis/data/matched.csv`
  - `e_analysis/data/events_exit.csv`、`e_analysis/data/matched_exit.csv`
- `agents/analysis_agents_extra.py`（t38）封装 5 个补充事件 Agent：`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`，接口与 ST 工具同构，默认输入分别为 `e_analysis/data/extra_events_*` / `extra_matched_*`；默认指标对齐 `e_analysis/results/extra_results.json`，详见 `agents/TOOLS.md` §3.6.2。
- `agents/__init__.py` 导出全部 7 个 E 分析 Agent；`TOOL_REGISTRY` 共 24 项（17 数据工具 + 7 分析 Agent）。C 的 3 个 Agent 仍需显式 import，不自动注册。
- 调用示例（在 `Final_Project/` 根目录）：

```python
from agents.analysis_agents import st_event_study, st_exit_study
from agents.analysis_agents_extra import (
    suspend_resume_study, limit_up_study, limit_down_study,
    extreme_up_study, extreme_down_study,
)
enter_json = st_event_study()   # 默认复现 ATT -23.696%（355 事件/923 对照）
exit_json = st_exit_study()     # 默认复现 ATT +5.672%（229 事件/586 对照）
suspend_json = suspend_resume_study()   # 默认 [-1,+20] ATT +5.944%
limit_up_json = limit_up_study()        # 默认 [-1,+20] ATT +9.854%
```

- `agents/checks` 相关自检/校验脚本的搬家由单独任务负责；本目录重排未改动 `agents/` 下除 `analysis_agents.py` 路径外的任何文件。若旧校验脚本仍引用旧 `e_analysis/*.csv` 路径，以另一任务更新后的路径为准。

### 2.4 补充事件（t31/t32；5 个已注册 @tool）

补充事件层由 `agents/analysis_agents_extra.py` 封装为 5 个与 `st_event_study`/`st_exit_study` 同级的注册 `@tool`（`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`），并已从 `agents/__init__.py` 导出；`TOOL_REGISTRY` 为 **24 项**（17 数据工具 + 7 分析 Agent，其中 E Agent 7 个）。它们从 `detect_events` 的事件语义 + `e_analysis/extra_*` 构建，仍定位为**事件研究/描述性关联**，不是“同一套 PSM+DID”的强因果结论；接口/默认文件/输出示例见 `agents/TOOLS.md` §3.6.2。

- **事件定义**：① `suspend_resume`：T=停牌后首个可交易日（T-1 `tradable=false`），连续停牌≥5 个交易行、pre≥250/post≥60，排除 T 日特别处理状态切换；记录停牌长度、T-1/T-2。② `limit_up`/`limit_down`：与 `detect_events` 相同的板块/特别处理/日期涨跌停规则（容差 0.005），同股票同类型 20 个交易行内只保留第一次（从上次保留事件计 `rn` 差≥20）；T 日收益被涨跌停价格截断，并标记一字板（one-price）。③ `extreme_move`：`|adj_close 日收益|≥15%`、T 可交易，排除 T 日涨跌停/一字板；按正/负方向分开。最终 final 事件数：suspend 828、limit_up 46,060、limit_down 19,569、extreme_pos 4,864、extreme_neg 2,587（完整年份/行业分布见 `data/extra_events_summary.json`）。
- **匹配与 SMD 局限**：同事件日+同行业；`log_mktcap/ret_60/vol_60/turnover_20` 的标准化 4 特征 1:3 最近邻；无 PS、无卡尺，允许部分匹配与跨事件复用。对照排除 T 日任何 extra 事件；`suspend_resume` 的 treated 特征取停牌前最后可交易日之前/停牌前参考行。`limit_up/limit_down` 全量事件仍大，仅匹配固定 seed 的 5,000 子样本（全量 event 表保留、`in_match_sample` 标记），全量覆盖率约 10.8%/25.3%；匹配样本 18,279 事件、matched 18,175 / 54,343 对照 / 72,518 行。after max|SMD| 仍约 0.10–0.25（多数 >0.1），**不能声称达到 0.1 平衡目标**。详见 `data/extra_summary.json`、`data/extra_balance.csv` 与 `reports/extra_verification.md`。
- **T 日机械效应/内生性**：涨停/跌停、极端波动的 T 日收益部分由限价截断或事件定义本身机械决定；停牌复牌含停牌/复牌跳变；这些事件是内生/技术性事件，结果只作事件研究/描述性关联，不能写成无条件因果效应，也不能与 ST 主研究的 ATT 直接等同。
- **运行顺序**（在 `Final_Project/` 根目录；`MARKET_DB` 指工作区 `market.duckdb`，只读）：

```powershell
$env:MARKET_DB = "C:\Users\86135\Desktop\第二次小组作业\market.duckdb"
python e_analysis/scripts/build_extra_events.py --db $env:MARKET_DB   # t31 事件表
python e_analysis/scripts/psm_extra.py --db $env:MARKET_DB            # t31 匹配
python e_analysis/scripts/extra_estimate.py                            # t32；约 100s；读取 MARKET_DB
python e_analysis/scripts/extra_report.py                              # -> reports/E_报告_补充事件.md、extra_robustness.md
python e_analysis/scripts/extra_plot.py                                # 需 Pillow -> 两张 extra_* 图
python e_analysis/scripts/verify_extra.py --db $env:MARKET_DB         # t31 数据层 45 PASS
python agents/checks/verify_extra_results.py                           # t33 结果层验收 50 PASS；需 MARKET_DB
```

  依赖：`extra_estimate.py` 需 t31 的 `data/extra_events_*`、`data/extra_matched_*` 与 `e_analysis/scripts/did_estimate.py`；`extra_report.py` 还读取既有 `results/did_results.json`、`results/exit_results.json` 与 `data/extra_events_summary.json`。t33 独立验收报告见 `agents/checks/extra_event_verify.md`（50/0）；t31 数据层报告见 `reports/extra_verification.md`（45/0）。

## 3. 复算方式与环境

### 3.1 数据与环境

- 数据库：工作区根目录 `market.duckdb`（本机：`C:\Users\86135\Desktop\第二次小组作业\market.duckdb`），只读；脚本不写库。
- 默认 DB 解析：从 `scripts/` 向上 3 层（`HERE.parents[3]`）定位工作区根目录；即 `e_analysis/scripts/../../../../market.duckdb`。
- 自定义 DB：多数构建/估计/验证脚本支持 `--db PATH`（例如 `build_extra_events.py`、`psm_extra.py`、`verify_extra.py`；PowerShell 中 `--db $env:MARKET_DB`）；**`extra_estimate.py` 与 `agents/checks/verify_extra_results.py` 会读取 `MARKET_DB` 环境变量**（未设置时回退工作区默认 `market.duckdb`），`build_extra_events.py`/`psm_extra.py` 不自动读取该变量，需显式传 `--db`。旧主线脚本仍按各自 `--db` 或默认路径处理。
- 依赖：Python 3.11+，`duckdb`、`numpy`、`pandas`；绘图脚本 `plot_robustness.py`、`exit_plot.py`、`exit_st_plot.py` 另需 `Pillow`（Pillow 环境见本机 bundled Python）。中文图使用 Windows 字体 `msyh.ttc/msyhbd.ttc/simhei.ttf`（不存在时回退默认字体）。
- 本机系统 Python：`C:\Users\86135\AppData\Local\Programs\Python\Python311\python.exe`；bundled Python（含 Pillow）：`C:\Users\86135\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`。任何有依赖的 Python 均可，注意绘图脚本用带 Pillow 的解释器。

### 3.2 默认路径与 CLI

| 脚本类别 | 默认输入 | 默认输出 | 可用参数 |
|---|---|---|---|
| `build_events*.py` | DB | `data/` | `--db`、`--outdir`（默认 `data/`） |
| `psm_*.py` | DB、`data/events*.csv` | `data/` | `--db`、`--events`、`--outdir`（默认 `data/`） |
| `did_estimate.py` | DB、`data/matched.csv` | `results/`；`reports/did_summary.md` | `--db`、`--matched`、`--outdir`（默认 `results/`）、`--reportdir`（默认 `reports/`） |
| `robustness.py` | DB、`data/events.csv`、`data/matched.csv`、`results/did_results.json` | `results/`、`data/`（alt）、`reports/` | `--db`、`--dir`（结果，默认 `results/`）、`--datadir`、`--reportdir`、`--figdir`、`--no-alt-matching` |
| `plot_robustness.py` | `results/` | `figures/` | `--dir`（结果，默认 `results/`）、`--figdir` |
| `exit_estimate.py` | DB、`data/events_exit.csv`、`data/matched_exit.csv`、`results/did_results.json` | `results/` | `--db`、`--dir`（输出，默认 `results/`）、`--datadir`（默认 `data/`） |
| `exit_report.py` / `exit_st_report.py` | `results/`、`data/`（`exit_st_report.py` 还读 `reports/E_报告_摘帽.md`） | `reports/` | 无（默认路径） |
| `exit_plot.py` / `exit_st_plot.py` | `results/` | `figures/` | 无（默认路径） |
| `exit_st_estimate.py` | DB、`data/events_exit.csv`、`data/matched_exit_st_bal.csv`、`data/matched_exit.csv`、`data/psm_exit_st*summary.json`、`results/exit_results.json`、`results/did_results.json` | `results/` | 无（默认路径；常量路径） |
| `verify_*.py` | DB、对应 `data/` / `results/` / `reports/` / `figures/` | 仅控制台（`exit_verify.py` 写 `reports/exit_verification.md`） | `--db`、`--dir`（结果或数据目录）、`--datadir`、`--reportdir`、`--figdir`（按脚本） |
| 补充事件 `extra_*.py` | DB 或 `MARKET_DB`、`data/extra_*`、`results/extra_*` | `data/`（t31）、`results/`、`reports/`、`figures/`（t32） | `build_extra_events.py`/`psm_extra.py`：`--db`、`--outdir`/`--datadir`；`extra_estimate.py`：读取 `MARKET_DB`，无 CLI；`extra_report.py`/`extra_plot.py`：无 CLI；`verify_extra.py`：`--db`、`--datadir`、`--report` |

### 3.3 从 `data/` 复现 `results/`、`reports/`、`figures/`

最小复现（假设 `data/` 已有样本、`market.duckdb` 只读可用）：

```bash
# 戴帽 results/reports/figures（若 results/did_results.json 尚不存在，先跑 did_estimate）
python e_analysis/scripts/did_estimate.py
python e_analysis/scripts/robustness.py
python e_analysis/scripts/plot_robustness.py          # 需 Pillow
# 摘帽 results/reports/figures
python e_analysis/scripts/exit_estimate.py
python e_analysis/scripts/exit_report.py
python e_analysis/scripts/exit_plot.py                # 需 Pillow
# 仍 ST results/reports/figures
python e_analysis/scripts/exit_st_estimate.py
python e_analysis/scripts/exit_st_report.py
python e_analysis/scripts/exit_st_plot.py             # 需 Pillow
```

若要从数据库完全重建 `data/`，先运行 §2.1/§2.2 的事件构建与 PSM 脚本，再执行以上复现命令。所有估计结果文件均为确定性输出（不写入运行时间/随机数）；独立复核脚本可全部从新路径运行：

| 校验脚本 | 当前结果 |
|---|---|
| `verify_events.py` | 66 PASS / 0 FAIL |
| `verify_exit_events.py` | 55 PASS / 0 FAIL |
| `verify_exit_st.py` | 29 PASS / 0 FAIL |
| `verify_exit_st_bal.py` | 27 PASS / 0 FAIL |
| `verify_did.py` | 505 PASS / 0 FAIL |
| `verify_robustness.py` | 240 PASS / 0 FAIL |
| `exit_verify.py` | 180 PASS / 0 FAIL |
| `verify_extra.py`（t31 数据层） | 45 PASS / 0 FAIL |
| `agents/checks/verify_extra_results.py`（t33 结果层） | 50 PASS / 0 FAIL |

## 4. 重组说明（t27）

- 仅移动文件 + 新增本 README；未删除任何文件；未改 DB、未改 `agents/checks` 相关文件。
- t27 时原有 22 个脚本的默认路径从旧的 `e_analysis/` 根目录改为新子目录；`HERE.parents[2]` 改为 `HERE.parents[3]`；默认输入/输出分别指向 `data/`、`results/`、`reports/`、`figures/`。t31/t32 新增的 7 个 extra_* 脚本沿用同一路径约定。
- 报告与脚本 docstring 中的 `figures/...` 已改为 `../figures/...`，`e_analysis/xxx` 已改为新位置（如 `../results/...`、`e_analysis/scripts/...`）。
- `agents/analysis_agents.py` 的 `DID_ESTIMATE_PATH` 与默认 events/matched 路径已改到新位置，计算逻辑未改。
- 旧路径兼容：脚本中仅保留对旧文件名的文字提及（如 `did_results.json` 作为文件名）时不影响运行；关键路径引用均已同步。
