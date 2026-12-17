# TOOLS.md — 数据工具、分析 Agent 与契约（E 选题）

> **定位**：本文件是 `Final_Project/agents/` 的设计与契约文档。t7 已按本文件实现数据工具库；t8 已独立验收 84/84 通过；t10/t11/t12 已完成 `st_event_study` 的封装、独立验收与 F1 文本修复；t17 已封装第二个 E 分析 Agent `st_exit_study`（摘帽，t16 结果），t18 独立验收 PASS（92/92）；t38 已封装 5 个补充事件分析 Agent（`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`，见 §3.6.2），`TOOL_REGISTRY` 为 24 项（17 数据工具 + 7 分析 Agent）。状态列会明确标出“已实现 / 待实现”。
>
> **数据**：工作区根 `market.duckdb`（只读）；真实市场数据（本地缓存，非模拟）。核验时点：2026-12-15；数据截止 2026-12-11。
>
> **口径基准**：与 `Final_Project/e_analysis/` 现有实现和报告一致，重点参考 `e_analysis/scripts/build_events.py`、`e_analysis/scripts/psm_match.py`、`e_analysis/scripts/did_estimate.py`、`e_analysis/scripts/robustness.py`、`e_analysis/reports/E_报告.md`、`e_analysis/reports/verify_report.md`、`e_analysis/reports/did_summary.md`。本文件不改动这些文件。
>
> **范围**：数据工具全部在 `agents/data_agent.py`；运行时约定在 `agents/tool_runtime.py`。分析 Agent 与支撑工具是后续任务，本文件先定接口与验收口径。

---

## 0. 现状速览

### 0.1 数据硬事实（已独立核验）

| 项 | 值 | 备注 |
|---|---|---|
| 数据库 | `market.duckdb`（工作区根目录），只读 | 优先级见 §4.3；当前库已含 `stock_names`（5,567 行） |
| 表 | `prices`、`fundamentals`、`stock_names` | 无解禁/公告/上市日期表；`stock_names` 为 `symbol → stock_name` 当前证券简称表 |
| 行数 | `prices`/`fundamentals` 各 **8,048,582**；`stock_names` **5,567** | prices/fundamentals 主键 `(date, symbol)`、stock_names 主键 `symbol`；重复主键 **0** |
| 日期范围 | **2020-01-02 — 2026-12-11** | **1,683** 个交易日 |
| 股票数 | **5,455** 只 | `.SH` 2,414、`.SZ` 3,041、`.BJ` **0** |
| 行业 | `fundamentals.industry` **85** 类 | 缺失 45,383 行 = **0.56%**；缺失不得自动当“其他行业” |
| ST | `is_st=true` 280,058 行、704 只股票 | 定义点见 §1.2 |
| 停牌 | `tradable=false` 23,729 行 | 停牌行 `volume=0`、`amount=0`，`adj_close` 沿用前值 |
| 估值缺失 | `pe_ttm`/`pb_mrq`/`pcf_ncf_ttm` 各 23,729 行空；`ps_ttm` 23,730 行空 | PE/PB/PCF 的空值与 `tradable=false` 对齐（停牌日为空） |
| 市值缺失 | `total_market_cap`、`circulating_a_market_cap` 各 25,299 行空 | 其中 1,965 行是停牌日、23,334 行是交易日；**不插补** |
| 价格字段空值 | OHLC、复权价、`volume`、`amount`、`tradable`、`is_st` 均 0 个 NULL | 用 SQL 核验 |
| 复权一致性 | `adj_close == close * adj_factor`，最大绝对误差 2.3e-13 | OHLC 同理；工具里仍应检查而不是假设 |
| 证券简称 | `stock_names` **5,567** 行 | 价格表 5,455 只股票全部有简称；另有 112 个代码不在 `prices`；`search_symbols` 支持代码/中文简称检索 |

**已知数据边界（写进所有相关工具与报告）**

- 只有沪深 A 股普通股票池，没有 ETF、指数、B 股、北交所数据；**不能**用本库承诺“50ETF 双均线”等 ETF 任务。
- 数据从 2020-01-02 开始；对 2020-01-02 已有行的股票，**真实上市日期未知**（被左删失），不能据此判断新股涨跌幅例外。
- 没有公告日、停牌原因、涨跌停原因、限售解禁日期/数量；相关事件只能由行情与 `is_st`/`tradable` 标记推断。
- 有 `stock_names`（当前证券简称）；支持按中文简称包含检索；不含历史简称、拼音/英文名。
- 数据库是真实市场数据（课程缓存/数据库），不是模拟；无网络实时刷新。

### 0.2 选题 E 已有口径与数字（写工具/看板时必须一致）

| 环节 | 当前结果 | 来源 |
|---|---|---|
| ST 戴帽事件 | `is_st` 由 false→true 的首个交易日；首条记录的 `prev_is_st` 为 NULL，不构成事件 | `e_analysis/scripts/build_events.py` |
| t1 筛选流程 | **643 → 540 → 516 → 511**（`n_pre>=250`；`n_post>=60`；事件日 `tradable=true`） | `e_analysis/data/events_summary.json` |
| 事件样本 | 511 个事件；2021-01-26 — 2026-09-08；分布在 149 个交易日 | `e_analysis/reports/E_报告.md` |
| PSM 资格 | 511 − 6（event 日 `total_market_cap` 缺失）− 16（event 前 `turnover_20` 无有效值）= **489** eligible | `e_analysis/data/psm_summary.json` |
| PSM 匹配 | **355** 事件 / **923** 对照；匹配比 2.600；k=1:55、2:32、3:268；严格 1:3 = **268**；部分匹配 87 | `e_analysis/data/matched.csv`、`e_analysis/data/psm_summary.json` |
| 匹配样本结构 | 341 只被处理股票、757 只对照股票、1,039 只去重股票、52 个行业；分布在 130 个交易日 | `e_analysis/reports/E_报告.md` |
| 平衡性 | 6 个事件前协变量 max \|SMD\| 由 **1.074 → 0.083**（原始、未加权）；winsorized after 0.071 | `e_analysis/data/balance.csv`、`e_analysis/data/psm_summary.json` |
| 主 ATT | CAR[−1,+20] = **−23.696%**（= −0.2369577；SE 1.715%，t=−13.81，p≈9.15e−35；1/k、事件层等权） | `e_analysis/results/did_results.json` |
| 稳健等权 ATT | CAR[−1,+20] equal 权重 = −23.618%（t=−13.80） | `e_analysis/results/did_results.json` |
| 主 DID | 双向 FE（股票+日历日期）post 期日均处理效应 **−1.207%/日**（−0.0120674；SE 0.1167%，t=−10.34；n_obs=28,110） | `e_analysis/results/did_results.json` |
| 事件前趋势 | CAR[−60,−11] = **+3.610%**（t=3.22）；pre 50 个逐日系数中 1 个在 5% 显著，联合 Wald chi2(50)=77.29、p=0.0079；**平行趋势仅部分成立** | `e_analysis/reports/did_summary.md`、`e_analysis/reports/E_报告.md` |
| 事件日 | τ=0 日均异常收益 −8.148%；τ=1 −5.486% | `e_analysis/reports/did_summary.md` |
| 量能 | 匹配超额口径下 [0,+20] 异常 log 换手 −0.251（t=−5.60）、异常 log 成交量 −0.282（t=−6.30） | `e_analysis/reports/did_summary.md` |
| 事件时点 | 全部 511 个事件的 T−1 都是 `tradable=false`（停牌），T 是复牌且首次 `is_st=true` 的首日；T−1 收益按 0 | `e_analysis/reports/E_报告.md` |

现有 E 分析文件（只读引用，不在此重复实现）：`e_analysis/data/events.csv`、`e_analysis/data/events_summary.json`、`e_analysis/data/matched.csv`、`e_analysis/data/balance.csv`、`e_analysis/data/unmatched.csv`、`e_analysis/data/psm_summary.json`、`e_analysis/results/did_results.json`、`e_analysis/results/did_results_table.csv`、`e_analysis/results/car_by_event.csv`、`e_analysis/results/event_study_coefs.csv`、`e_analysis/results/robustness.csv`、`e_analysis/results/placebo_series.csv`、`e_analysis/reports/E_报告.md`、`e_analysis/reports/verify_report.md`、`e_analysis/reports/did_summary.md`、`e_analysis/reports/robustness.md`，以及 `e_analysis/figures/parallel_trend.png`、`e_analysis/figures/placebo.png`。

### 0.3 本文件的状态

- 数据工具：**已实现（t7），t8 独立验收 84/84 通过**（负责人 event-builder；实现在 `data_agent.py`、`tool_runtime.py`、`agents/checks/selfcheck_data_tools.py`、`__init__.py`）。t6 只写本文件，不改任何代码/数据。
- 分析 Agent：`st_event_study`（戴帽）已封装 `@tool`（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本；`st_exit_study`（摘帽，t16 结果）已封装 `@tool`（t17），t18 独立验收 PASS（92/92）；默认复现 t16 `e_analysis/results/exit_results.json`；t38 已封装 5 个补充事件 @tool（`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`）；`baseline_market`、`ma_backtest`、`ml_predict` **待实现**；`st_unlock_event`（解禁）可选、当前数据不支持，不纳入本轮。`TOOL_REGISTRY` 当前共 24 项（17 数据工具 + 7 分析 Agent）。
- 支撑工具（契约校验、模板报告）：**待实现**，由后续任务安排。
- 当前环境：Python 3.11.9、duckdb 2.0.1、pandas 3.1.2、numpy 2.4.6；**没有安装 scikit-learn / statsmodels / scipy**。`ml_predict` 若要落地，需用 numpy 实现（或先明确安装依赖）；数据工具不依赖这些库。

---

## 1. 三层结构与设计取向

### 1.1 三层结构

```text
                    用户 query / workflow / Dash 看板
                                │
        ┌───────────────────────┴────────────────────────┐
        │                                                │
【数据工具层】agents/data_agent.py                  【分析 Agent 层】
17 个 @tool 函数（见 §2）                          baseline_market / ma_backtest /
  - 只读 DuckDB；返回 JSON 字符串                    ml_predict / st_event_study / st_exit_study
  - 元数据 / 读取 / 检测 / 派生 / 可选               （返回 7 字段 JSON，见 §3）
  - 口径、边界、误报写在 docstring/返回值里
        │                                                │
        └───────────────────────┬────────────────────────┘
                                │
                     【支撑工具层】（见 §3.8、§4）
               validate_analysis_output（契约校验）
               generate_report（模板报告，数字保真）
                                │
                     报告 / 看板 / 流程日志
```

| 层 | 产物 | 调用约定 | 主要责任人（当前） |
|---|---|---|---|
| 数据工具 | `agents/data_agent.py` 的 17 个 `@tool` | 入参基础类型；成功返回 **JSON 字符串**；失败返回 `{"error": "..."}` | event-builder（t7） |
| 分析 Agent | 7 字段 JSON（`agent/as_of/universe/params/metrics/conclusion/risk`） | 固定输入可复算；`universe` 必须是 `list[str]`；`metrics` 有限值 | did-analyst（st_event_study、st_exit_study）；baseline/ma/ml 待 captain 指派 |
| 支撑工具 | 契约校验、模板报告 | 校验只读；报告不改写源数字 | 待 captain 安排（建议 verifier 参与校验） |

### 1.2 数据字典与口径底线

**`prices`（8,048,582 行；PK `(date, symbol)`）**

| 字段 | 类型 | 含义/单位 | 工具必须注意 |
|---|---|---|---|
| date | DATE | 上海交易日 | 输出统一 `YYYY-MM-DD` |
| symbol | VARCHAR | 如 `600000.SH` | 6 位数字 + `.SH/.SZ/.BJ`；当前库只有 `.SH/.SZ` |
| open/high/low/close | DOUBLE | 未复权价，元/股 | **涨跌停、限价、`high<low` 检查用这一组** |
| adj_open/adj_high/adj_low/adj_close | DOUBLE | 前复权价 | **收益、波动、基准累计用 `adj_close`**；不要和未复权价混用 |
| adj_factor | DOUBLE | 未复权价 × 因子 = 前复权价 | 除权除息日的前收盘需按 `prev_close * prev_factor / cur_factor` 还原 |
| volume | BIGINT | 成交量，股 | 停牌为 0；放量检测应排除停牌日 |
| amount | DOUBLE | 成交额，元 | 停牌为 0；换手率分母用流通市值 |
| tradable | BOOLEAN | 当日可交易标记 | 事件样本要求 T 日 true；**全部 511 个事件 T−1 为 false** |
| is_st | BOOLEAN | ST 风险警示标记 | 只有日频状态，没有公告日/戴帽原因 |

**`fundamentals`（8,048,582 行；PK `(date, symbol)`）**

| 字段 | 类型 | 含义/单位 | 工具必须注意 |
|---|---|---|---|
| date, symbol | DATE, VARCHAR | 与 prices 主键一一对应（已核验无键不匹配） | 两表可按 `(date, symbol)` 直接连接 |
| pe_ttm | DOUBLE | 滚动市盈率，倍 | 可为负、可为极端值；停牌日为空；不得当“0” |
| pb_mrq | DOUBLE | 最近报告期市净率，倍 | 可为负、可极端；停牌日为空 |
| ps_ttm | DOUBLE | 滚动市销率，倍 | 23,730 行空 |
| pcf_ncf_ttm | DOUBLE | 滚动净现金流市现率，倍 | 停牌日为空 |
| total_market_cap | DOUBLE | 总市值，元 | 25,299 行空；事件日缺失的事件在 t2 中被剔除，不插补 |
| circulating_a_market_cap | DOUBLE | 流通 A 股市值，元 | 25,299 行空；换手率分母；为 0/空时换手无定义 |
| industry | VARCHAR | 行业名称（证监会口径，当日或最近一期快照） | 85 类、缺失 0.56%；缺失不自动归类；事件日行业取 T 日值 |

**口径底线（所有工具共享）**

1. **收益**：个股日收益 = `adj_close_t / adj_close_{t−1} − 1`；`tradable=false` 的交易日收益记 **0**（e_analysis 事件研究口径）；首条观测无前值返回 `null`。基准/市场组合另按 data_center 口径**排除停牌股**（见 §2.4 `build_benchmark`），两套口径不可混用。
2. **PIT**：事件前特征只能用事件日 T **之前**的数据；`asof_lookup` 默认 `strict_before=True`；`get_event_features` 不用 T 日数据。
3. **停牌**：保留在 prices 中；价格、财报字段空值有系统性原因；不得用 0 填 PE/PB，不得直接把停牌日从 `n_pre/n_post` 里删掉（t1 的计数包含停牌行）。
4. **复权**：收益/波动用 `adj_close`；涨跌停/限价/`high<low` 用未复权价；除权除息日比较前收盘时用 `adj_factor` 还原。
5. **ST 事件**：`is_st` 由 false→true 的首个交易日；首条记录不构成事件；同一只股票可多次戴帽，多次事件分开计；`is_st` 是日频状态，不是公告日。
6. **样本边界**：事件 T 全部是停牌（T−1）后复牌且首次 ST 的首日；不要把它解释为“公告日效应”。511 个事件只保留 T 后可交易 ≥60 个观测的事件，2026-09-08 之后的事件不在样本中。
7. **不夸大**：库里没有的字段/市场（北交所、ETF、公告日、解禁日期）不写成有；`stock_names` 是当前证券简称表，不夸大其历史/拼音能力；ST 非随机、平行趋势仅部分成立、T−1 全停牌、涨跌停/退市删失等风险必须在结论和风险字段中出现。

### 1.3 “工具丰富而深刻”的取向

- **口径明确**：每个工具把定义写进 docstring 和返回的 `note`/`params`；同一个指标只有一个口径来源（如 `load_returns`、`get_event_features`、`st_event_study` 的收益定义必须一致）。
- **边界与陷阱写清**：`T−1` 停牌导致 PE/PB 取更早值；停牌日收益 0；主板 ST 5%、创业板/科创板 ST 20%、北交所 30%；新股首日/前 5 日例外；除权除息的前收盘还原；`high<low`、非正价、零量、复权因子不一致、缺失率；首条记录 ST 不是事件。工具不只返回“结果”，还要返回足以解释结果的口径、计数和警告。
- **可复算**：每个数都能由 SQL + 显式参数 + 固定排序/随机种子重新得到；不依赖隐藏状态；大输出落 CSV 时必给路径。
- **能支撑后续检测**：数据质量检测、事件检测、限价/一字板检测、时点安全取值、基准、前瞻收益标签、事件特征——直接服务 E 的识别假设、稳健性和前视审查，而不是只做“取数”。
- **不夸大**：真实/缓存/模拟、已实现/待实现在返回和文档中都标明；没有数据的字段不幻造；不把 E 的匹配样本 ATT 说成无条件因果。

### 1.4 一次典型调用（E 选题）

```text
get_data_status()
  → build_st_events(min_pre=250, min_post=60, require_tradable=True)   # 643→540→516→511
  → get_event_features(events=[...])  /  asof_lookup(...)              # 只用 T−1 及之前
  → st_event_study(...)                                                # 7 字段 JSON
  → validate_analysis_output(...) → generate_report(...) / Dash 看板
```

不经过分析 Agent 的临时查数：`query_sql(...)` / `load_prices(...)` / `load_returns(...)` / `detect_events(...)`。

---

## 2. 数据工具清单（17 个）

### 2.0 清单汇总、通用返回与 M1 图例

| # | 工具 | 类别 | 主要读表 | 默认 `max_rows` | 状态/负责人 |
|---:|---|---|---|---:|---|
| 1 | `get_data_status` | 元数据 | 元数据（表/行数/字段统计） | — | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 2 | `get_trading_calendar` | 元数据 | prices.date | —（最多 1,683 个日期） | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 3 | `query_sql` | 元数据/查询 | 任意只读 SQL | 100 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 4 | `load_prices` | 读取 | prices | 200 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 5 | `load_fundamentals` | 读取 | fundamentals | 200 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 6 | `load_panel` | 读取 | prices + fundamentals | 300 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 7 | `load_returns` | 读取/派生 | prices | 300 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 8 | `search_symbols` | 读取/检索 | prices | `limit=50` | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 9 | `data_quality_report` | 检测 | prices + fundamentals | 无（聚合报告，示例数量受限） | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 10 | `detect_events` | 检测 | prices（+ fundamentals.industry） | 200 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 11 | `price_limits` | 检测 | prices | 300 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 12 | `asof_lookup` | 检测/PIT | fundamentals 或 prices | 200 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 13 | `build_benchmark` | 派生 | prices + fundamentals | 500 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 14 | `describe_universe` | 派生 | prices + fundamentals | 100 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 15 | `build_st_events` | 派生/检测 | prices（+ fundamentals.industry） | 1000 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 16 | `get_forward_returns` | 可选/标签 | prices | 200 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |
| 17 | `get_event_features` | 可选/PIT 特征 | prices + fundamentals | 200 | 已实现（t7），t8 独立验收 84/84 通过 / event-builder |

**通用成功返回外壳**（各条目只列特有字段；“有明细行”的工具遵循此壳）：

```json
{
  "tool": "工具名",
  "data_state": "真实",
  "is_simulated": false,
  "params": {"回显的已校验参数": "..."},
  "rows": [{"...": "..."}],
  "n_rows": 200,
  "n_rows_total": 200,
  "truncated": false,
  "saved_to": null,
  "note": "可读的口径/空结果/边界说明"
}
```

- **失败统一返回**：`{"error": "可读中文原因"}`（可另带 `hint`；但必须含 `error` 字符串；不抛裸异常、不返回 HTML/堆栈）。空结果是**成功**（`rows: []`，`n_rows: 0`，`note` 说明），不是错误。
- `rows` 统一是 **对象数组**；`query_sql` 的同名结果列自动加后缀（`col`, `col_2`）。
- `truncated` / `saved_to` / `n_rows_total` 规则见 §4.5；`max_rows` 默认值见上表，允许范围见各条目。
- 所有工具的一次调用使用**短生命周期只读连接**（`read_only=True`），调用结束即关闭；不写 `market.duckdb`。
- **示例数值说明**：以下各工具 JSON 中的数值，除明确标注“已核验/全期口径”或与 §0 一致者外，均为**结构示意**；数据工具已在 t7 实现，实际值以 selfcheck 与 t8 独立验收（84/84）为准。报告/看板不得引用示意数字作为结果。

**M1 验收点图例**（每个工具下只列相关项）：

| 代码 | 含义 |
|---|---|
| M1-A | 自写/实质改造的工具（不是课程 loader） |
| M1-B | 使用 ≥2 类数据/≥2 张 DuckDB 表或元数据 |
| M1-C | 参数校验（错参返回可读 `{"error"}`） |
| M1-D | 去重/幂等/确定性（重复调用结果一致；主键/排序/缓存规则） |
| M1-E | 空数据/无匹配提示（不抛异常、不静默） |
| M1-F | 断网/缓存/只读（本地库离线可用；无网络；不写库） |
| M1-G | SQL 可复核、性能（单标的典型 <5s；全市场聚合 <30s；可复算） |

### 2.1 元数据工具（3 个）

#### 2.1.1 `get_data_status`

- **签名**：`get_data_status() -> str`
- **作用**：一眼看清数据库在哪、有什么表、行数/区间/股票数/行业数/缺失概况、数据状态。
- **返回 JSON 结构**：

```json
{
  "tool": "get_data_status", "data_state": "真实", "is_simulated": false,
  "db_path": ".../market.duckdb", "read_only": true,
  "tables": {"prices": 8048582, "fundamentals": 8048582, "stock_names": 5567},
  "date_range": {"start": "2020-01-02", "end": "2026-12-11"},
  "n_trading_dates": 1683, "n_symbols": 5455,
  "n_industries": 85, "industry_missing_pct": 0.56,
  "boards": {"SH": 2414, "SZ": 3041, "BJ": 0},
  "has_stock_names": true,
  "n_stock_names": 5567, "n_stock_names_missing": 0,
  "n_symbols_with_stock_name": 5455, "stock_name_coverage_pct": 100.0,
  "st": {"n_st_rows": 280058, "n_st_symbols": 704, "n_untradable_rows": 23729},
  "note": "真实市场数据；本地只读缓存；无网络调用；当前库含 stock_names 表（证券简称，5567 行；价格表 5455 只股票中 5455 只有简称）；当前库无 .BJ 数据；数据截止 2026-12-11。"
}
```

- **失败**：`{"error": "找不到数据库：<路径>"}` / `{"error": "数据库不可读：<原因>"}`。
- **读取的表/字段**：`SHOW TABLES` + `prices`/`fundamentals` 的聚合统计 + `stock_names`（行数/缺失/覆盖）；不返回个股明细。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-F、M1-G（数据状态/覆盖）。
- **典型 query**：用户说“现在数据到哪一天？有多少只股票和行业？” → 调 `get_data_status()`；回答“截至 2026-12-11，5,455 只股票、85 个行业；prices/fundamentals 各 8,048,582 行、stock_names 5,567 行”。
- **为什么深刻**：
  - 明确 `data_state=真实`、`is_simulated=false`；本库是真实市场数据的本地缓存，不是模拟，也不是实时行情。
  - 明确 `has_stock_names=true` 与 `n_stock_names`/覆盖字段：当前库含证券简称表，`search_symbols` 可按代码或中文简称检索；旧库无该表时工具会动态退化。
  - 行业缺失 0.56% 是整体行口径；`n_industries=85` 是名称去重数，不等于“每只股票都有行业”，也不等于 E 匹配样本的 52 个行业。
  - 先看状态再调用其他工具；`db_path` 优先级（`MARKET_DB` > 项目 `database/` > 工作区根）见 §4.3。

#### 2.1.2 `get_trading_calendar`

- **签名**：`get_trading_calendar(start: str | None = None, end: str | None = None) -> str`
  - `start`/`end`：`YYYY-MM-DD`（含端点）；省略 = 数据起止；`start <= end`。
- **返回 JSON 结构**：

```json
{
  "tool": "get_trading_calendar", "data_state": "真实",
  "start": "2024-01-01", "end": "2024-12-31",
  "dates": ["2024-01-02", "..."], "n_dates": 242,
  "note": "交易日取自 prices 的 distinct date（任一股有行情即计入）"
}
```

- **失败**：日期格式非法/`start>end` → `{"error": "..."}`。
- **读取的表/字段**：`prices.date`（`DISTINCT`，升序）。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-C、M1-D、M1-E、M1-F。
- **典型 query**：“列出 2024-01-01 到 2024-12-31 的全部交易日” → `get_trading_calendar("2024-01-01", "2024-12-31")`。
- **为什么深刻**：
  - 这是“有行情的日期集合”，不是交易所官方日历；若某日全库无任何股票行，会缺失；区间外日期返回空列表 + note，不报错。
  - 不能认为每个交易日每只股票都有行：新股从上市日开始、退市/停牌按数据记录；事件时间轴要用**该股票自己的行序**（如 t1 的 `ROW_NUMBER`），不能简单用全局日历下标。
  - 事件样本 511 个事件集中在 149 个交易日（匹配样本 130 个）——ST 戴帽具有时间聚集性，标准误按被处理股票聚类，不能假设事件日独立。

#### 2.1.3 `query_sql`

- **签名**：`query_sql(sql: str, max_rows: int = 100, timeout_seconds: int = 10) -> str`
  - `sql`：非空字符串；只允许**单条** `SELECT` 或 `WITH ... SELECT`（去掉末尾分号后不得还有分号）。
  - `max_rows`：1–1000，默认 100；`timeout_seconds`：1–60，默认 10。
- **返回 JSON 结构**：

```json
{
  "tool": "query_sql", "data_state": "真实",
  "columns": ["industry", "n_symbols"],
  "rows": [{"industry": "C39计算机、通信和其他电子设备制造业", "n_symbols": 420}],
  "n_rows": 1, "n_rows_total": 1, "truncated": false,
  "elapsed_ms": 320, "saved_to": null,
  "note": "只读单条 SELECT/WITH；已拦截 DDL/DML/ATTACH/COPY/PRAGMA/INSTALL/LOAD 等"
}
```

- **失败**：空 SQL/多语句/非 SELECT/含禁用关键字/超时/结果超过硬上限 200,000 行 → `{"error": "..."}`（带可操作提示，如“请加 LIMIT 或聚合”）。
- **读取的表/字段**：SQL 中指定的任意 `prices`/`fundamentals` 字段；只读。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-F、M1-G（SQL 可复核）。
- **典型 query**：“2024 年各行业股票数和平均总市值是多少？” →

```python
query_sql("""
SELECT f.industry, COUNT(DISTINCT p.symbol) AS n_symbols
FROM prices p JOIN fundamentals f USING (date, symbol)
WHERE p.date BETWEEN DATE '2024-01-01' AND DATE '2024-12-31'
GROUP BY 1 ORDER BY 2 DESC
""")
```

- **为什么深刻**：
  - **双重只读**：连接本身 `read_only=True`，同时在入口做 SQL 守卫：去注释/字符串后只允许单条 SELECT/WITH；拦截 `INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/TRUNCATE/COPY/ATTACH/DETACH/PRAGMA/INSTALL/LOAD/EXPORT/IMPORT/CALL/SET/RESET/GRANT/REVOKE/VACUUM/CHECKPOINT`；`REPLACE` 只在语句级（`REPLACE INTO` 或语句以 `REPLACE` 开头）拦截，只读函数 `REPLACE(...)` 放行；禁止 `;` 堆叠（末尾单个分号可容忍）。
  - 防止 `COPY ... TO`/`ATTACH` 写外部文件或绕过只读；即便 DuckDB 只读连接应拒绝写，仍显式拦截。
  - 大结果：`max_rows` 截断 + `truncated=true`；完整结果（≤200,000 行）落 `agents/cache/query_sql_<hash8>.csv` 并给 `saved_to`；超过硬上限直接报错让用户聚合，避免拖垮工作流。
  - 结果列会被 JSON 安全化（日期→ISO、numpy→Python、NaN/inf→null）；同名结果列自动加后缀。
  - 它是复核其他工具的最佳入口：每个工具的数值都应能由等价 SQL 独立验证（t8 会这么做）。

### 2.2 读取工具（5 个）

#### 2.2.1 `load_prices`

- **签名**：`load_prices(symbols: list[str] | str, start: str | None = None, end: str | None = None, fields: list[str] | None = None, max_rows: int = 200) -> str`
  - `symbols`：1–50 个，支持单个字符串或列表；必须匹配 `^\d{6}\.(SH|SZ|BJ)$`；重复去重后处理。
  - `start`/`end`：`YYYY-MM-DD`（含）；省略 = 数据库起止；`start<=end`。
  - `fields`：`date, symbol, open, high, low, close, adj_open, adj_high, adj_low, adj_close, adj_factor, volume, amount, tradable, is_st` 的子集；未知字段 → error；默认 `["date","symbol","open","high","low","close","adj_close","adj_factor","volume","amount","tradable","is_st"]`；`date`/`symbol` 始终返回。
- **返回 JSON 结构**：

```json
{
  "tool": "load_prices", "data_state": "真实",
  "params": {"symbols": ["600519.SH"], "start": "2024-01-02", "end": "2024-03-29", "fields": ["..."]},
  "rows": [{"date": "2024-01-02", "symbol": "600519.SH", "open": 1680.0, "close": 1685.0, "adj_close": 1685.0, "volume": 4123456, "amount": 6940000000.0, "tradable": true, "is_st": false}],
  "n_rows": 58, "n_rows_total": 58, "truncated": false, "saved_to": null,
  "missing_symbols": [],
  "note": "close 未复权；adj_close 前复权；停牌行保留；未做去重（主键已唯一）"
}
```

- **失败**：非法代码/日期/未知字段/`max_rows` 越界 → `{"error": "..."}`；合法但库里没有的代码放入 `missing_symbols`，全空时 `rows=[]` + note（不是 error）。
- **读取的表/字段**：`prices` 白名单字段；确定性排序 `symbol, date`。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“取 600519.SH 和 000001.SZ 在 2024 一季度的日线，我需要未复权收盘、前复权收盘、成交量和可交易标记” → `load_prices(["600519.SH","000001.SZ"], "2024-01-02", "2024-03-29", fields=[...])`。
- **为什么深刻**：
  - **复权不是可选项**：原始 `close` 用于涨跌停/一字板/`high<low` 检查；`adj_close` 用于收益、波动、基准。工具不自动替换，返回列名明确，避免把前复权价误当涨停价。
  - **停牌行保留**：`tradable=false` 的行有 `volume=0`、`amount=0`、`adj_close` 沿用前值；它们计入 t1 的 `n_pre/n_post`，也是 T−1 全部事件的关键状态。
  - **不静默清洗**：不删停牌行、不填充缺失、不按 `trade` 过滤、不把重复主键“修掉”（主键确保没有重复）；空结果给出 `missing_symbols` / `note`。
  - **边界**：当前库没有 `.BJ` 行（格式允许但返回空 + note）；当前库有 `stock_names`，可按中文简称检索（无拼音/英文名）；默认全历史对 50 只股票最多约 84,150 行，超过 `max_rows` 落 CSV。

#### 2.2.2 `load_fundamentals`

- **签名**：`load_fundamentals(symbols: list[str] | str, start: str | None = None, end: str | None = None, fields: list[str] | None = None, max_rows: int = 200) -> str`
  - `symbols`：1–50；`fields` 可用 `date, symbol, pe_ttm, pb_mrq, ps_ttm, pcf_ncf_ttm, total_market_cap, circulating_a_market_cap, industry`；默认全部 9 个；`date`/`symbol` 始终返回。
- **返回 JSON 结构**：

```json
{
  "tool": "load_fundamentals", "data_state": "真实",
  "params": {"symbols": ["600519.SH"], "start": "2024-01-01", "end": "2024-12-31", "fields": ["..."]},
  "rows": [{"date": "2024-01-02", "symbol": "600519.SH", "pe_ttm": 28.5, "pb_mrq": 9.2, "ps_ttm": 13.1, "pcf_ncf_ttm": 24.0, "total_market_cap": 2115000000000.0, "circulating_a_market_cap": 2115000000000.0, "industry": "C15酒、饮料和精制茶制造业"}],
  "n_rows": 200, "n_rows_total": 242, "truncated": true,
  "saved_to": "agents/cache/load_fundamentals_b7c1e2a9.csv",
  "missing_symbols": [],
  "note": "停牌日 pe/pb/pcf 为空、部分市值缺失；industry 为当日或最近一期快照；不插补；242 行超过默认 max_rows=200，完整结果见 saved_to"
}
```

- **失败**：参数/字段/日期非法 → `{"error": "..."}`；空结果不是错误。
- **读取的表/字段**：`fundamentals` 白名单字段；排序 `symbol, date`。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“取 600519.SH 2024 年每天的 PE、PB、总市值和行业” → `load_fundamentals(...)`。
- **为什么深刻**：
  - 明确缺失机制：PE/PB/PCF 的空值恰好落在 `tradable=false`（23,729 行）；`ps_ttm` 23,730 行空；市值 25,299 行空；行业缺失 0.56%。**空 ≠ 0**，也不能用 0 参与均值。
  - PE/PB 可为负或极端（例如 PE 量级 ±数千、PB 为负），这是估值数据的真实状态，不是坏行；`data_quality_report` 另行统计。
  - 行业是“当日或此前最近一期 BaoStock 行业快照”，不是严格的历史时点分类；取事件日行业就取 T 日行；若缺失，不能自动补“其他”。
  - 取 T−1 或更早的值请用 `asof_lookup`（逐字段取最近非空），不要手工 `ffill()` 过 T 日。

#### 2.2.3 `load_panel`

- **签名**：`load_panel(start: str, end: str, symbols: list[str] | None = None, industry: str | None = None, fields: list[str] | None = None, max_rows: int = 300) -> str`
  - `start`/`end` 必填；`symbols` 1–50 或 `industry` 至少给一个；两者都给时取交集。
  - 只给 `industry`（不给 symbols）时，日历区间需 ≤62 天，否则 error 建议按行业聚合或分批；`industry` 是 fundamentals 的行业名称（精确匹配）。
  - `fields`：prices/fundamentals 字段并集（`date/symbol` 只出现一次）；默认 `["date","symbol","industry","close","adj_close","volume","amount","tradable","is_st","total_market_cap","pe_ttm","pb_mrq"]`。
- **返回 JSON 结构**：

```json
{
  "tool": "load_panel", "data_state": "真实",
  "params": {"start": "2024-12-31", "end": "2024-12-31", "symbols": null, "industry": "C27医药制造业", "fields": ["..."]},
  "rows": [{"date": "2024-12-31", "symbol": "600000.SH", "industry": "C27医药制造业", "close": 10.2, "adj_close": 8.9, "volume": 1234567, "amount": 12500000.0, "tradable": true, "is_st": false, "total_market_cap": 35000000000.0, "pe_ttm": 18.2, "pb_mrq": 1.9}],
  "n_rows": 300, "n_rows_total": 512, "truncated": true,
  "saved_to": "agents/cache/load_panel_ab12cd34.csv",
  "note": "按 (date,symbol) 左连接；行业取行内 fundamentals.industry；不向前填充"
}
```

- **失败**：日期范围非法、既无 symbols 也无 industry、行业范围过大、字段非法 → `{"error": "..."}`。
- **读取的表/字段**：`prices` + `fundamentals`，按 `(date, symbol)` 左连接（prices 为左表）。排序 `date, symbol`。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“2024-12-31 医药制造业全部股票收盘价、市值、PE” → `load_panel("2024-12-31","2024-12-31", industry="C27医药制造业")`。
- **为什么深刻**：
  - 左连接保留所有行情行；当前两表键完全匹配，但仍然用左连接避免 fundamentals 缺失时丢行；连接后的估值字段允许为空。
  - 行业过滤是**逐日行业**过滤，不是用最新行业回填历史；行业口径变化时成员会变。
  - `load_panel` 不是 T−1 特征工具；需要事件前特征请用 `get_event_features`/`asof_lookup`，否则会把 T 日数据带进来。
  - 大输出（全行业多日）落 CSV；不要把 `truncated=true` 误当完整数据；`saved_to` 是完整结果。

#### 2.2.4 `load_returns`

- **签名**：`load_returns(symbols: list[str] | str, start: str | None = None, end: str | None = None, return_type: str = "simple", max_rows: int = 300) -> str`
  - `symbols`：1–50；`return_type` ∈ {`"simple"`, `"log"`}；日期同前。
- **返回 JSON 结构**：

```json
{
  "tool": "load_returns", "data_state": "真实",
  "params": {"symbols": ["300325.SZ"], "start": "2021-01-01", "end": "2021-12-31", "return_type": "simple"},
  "rows": [{"date": "2021-01-04", "symbol": "300325.SZ", "adj_close": 2.12, "prev_adj_close": 2.10, "ret": 0.0095238095, "tradable": true, "is_st": false}],
  "n_rows": 242, "n_rows_total": 242, "truncated": false, "saved_to": null,
  "note": "ret 用 adj_close；tradable=false 日 ret=0；每个 symbol 的第一条观测 ret=null；窗口首行的前值在窗口外也照常取"
}
```

- **失败**：未知 `return_type`、非法 symbol/日期、`max_rows` 越界 → `{"error": "..."}`。
- **读取的表/字段**：`prices`（`symbol,date,adj_close,adj_factor?` 仅用于核对，`tradable,is_st`）；计算使用符号全历史，输出按请求日期过滤。
- **来源/负责人/状态**：自写（与 `data_center/market.py` 的“停牌不计收益”口径区分，与 e_analysis 的“停牌日收益=0”口径一致）；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“算 600519.SH 2024 年的日简单收益和年化波动” → `load_returns(["600519.SH"], "2024-01-01","2024-12-31")`（波动由指标计算/分析 Agent 计算）。
- **为什么深刻**：
  - 口径固定：`simple` = `adj_close_t / prev_adj_close − 1`；`log` = `ln(adj_close_t / prev_adj_close)`；`tradable=false` 两种都返回 0；首条观测 null；前值必须来自该股票前一条观测（不是全局日历，也不向前跨过复牌跳空）。
  - 停牌日收益记 0 是 E 事件研究/匹配口径；在事件前窗口里，停牌可能是坏消息的一部分，因此 0 收益会使 pre 期异常收益向 0 衰减——这是**已知偏差**，`detect_events` 与 `data_quality_report` 可找出停牌；不要在基准/市场组合中混用这个 0（基准排除停牌，见 §2.4）。
  - 不复权收益会被除权除息日制造的大幅“负收益”污染；工具只用 `adj_close`，`adj_factor` 的除权调整细节留给 `price_limits`/数据质量报告。
  - 不做缩尾、不删极端值；异常由 `detect_events`/`data_quality_report` 单独识别。

#### 2.2.5 `search_symbols`

- **签名**：`search_symbols(keyword: str, exchange: str | None = None, limit: int = 50) -> str`
  - `keyword`：非空代码片段或证券简称，最多 50 字符；如 `"600"`、`"300325"`、`"600519.SH"`、`"贵州茅台"`/`"茅台"`；代码与中文简称均按大小写不敏感子串包含检索；不含拼音/英文名搜索。
  - `exchange`：`SH` / `SZ` / `BJ`（也可带点）；可选；`limit`：1–200，默认 50。
- **返回 JSON 结构**：

```json
{
  "tool": "search_symbols", "data_state": "真实", "is_simulated": false,
  "params": {"keyword": "600", "exchange": "SH", "limit": 50},
  "matches": [{"symbol": "600000.SH", "stock_name": "浦发银行", "exchange": "SH", "board": "main_sh", "first_date": "2020-01-02", "last_date": "2026-12-11", "n_rows": 1683, "is_st_ever": false}],
  "n_matches": 50, "n_matches_total": 826, "truncated": true,
  "saved_to": null,
  "note": "当前库含 stock_names 表：支持代码子串与证券简称中文包含检索（大小写不敏感）；按代码升序截断。"
}
```

- **失败**：关键词为空/超过 50 字符、exchange 非法、limit 越界 → `{"error": "..."}`；无匹配 → `matches=[]` + note（成功）。
- **读取的表/字段**：`prices`（`DISTINCT symbol`、首末日期、行数、是否曾 ST）+ `stock_names`（`symbol → stock_name`；无该表时退化为仅代码检索、`stock_name=null`）；板块由代码前缀推断。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“搜一下代码含 600 的上交所股票” → `search_symbols("600", exchange="SH", limit=50)`；“搜一下简称含茅台的股票” → `search_symbols("茅台")`（返回 `600519.SH`/`贵州茅台`）。
- **为什么深刻**：
  - 明确能力边界：支持代码片段/证券简称包含检索；仍不提供拼音/英文名或行业名称检索；旧库没有该表时自动退化为仅代码检索。
  - 板块/交易所：`.SH`/`.SZ`/`.BJ`；板块映射见 §2.3.3；当前 `.BJ` 无数据；代码 `302132.SZ` 归创业板（前三位 302）。
  - 返回首末日期和 `n_rows` 可帮助识别次新股/区间退市样本；不用于代替事件检测。
  - 搜索按代码升序、`limit` 截断，`truncated=true`；完整清单可用 `query_sql` 取得。

### 2.3 检测工具（4 个）

#### 2.3.1 `data_quality_report`

- **签名**：`data_quality_report(symbols: list[str] | str | None = None, start: str | None = None, end: str | None = None, checks: list[str] | str | None = None, extreme_return_threshold: float = 0.20, max_examples: int = 5) -> str`
  - `symbols`：1–50，或省略=全市场；`start/end` 可省略；`checks` 可省略=全部，或用逗号分隔；
    可选：`duplicate_keys, calendar_gaps, high_lt_low, nonpositive_prices, zero_volume, extreme_returns, suspension_runs, adj_factor_consistency, fundamental_missing`。
  - `extreme_return_threshold`：0.01–1.0，默认 0.20；`max_examples`：0–20，默认 5。未知 check 名 → error。
- **返回 JSON 结构**：

```json
{
  "tool": "data_quality_report", "data_state": "真实",
  "params": {"symbols": null, "start": null, "end": null, "checks": ["..."], "extreme_return_threshold": 0.2, "max_examples": 5},
  "scope": {"n_symbols": 5455, "n_price_rows": 8048582, "n_fundamental_rows": 8048582},
  "checks": {
    "duplicate_keys": {"prices": 0, "fundamentals": 0, "ok": true},
    "calendar_gaps": {"n_missing_symbol_dates": 0, "n_symbols_affected": 0, "examples": [], "ok": true},
    "high_lt_low": {"n": 0, "examples": [], "ok": true},
    "nonpositive_prices": {"n": 0, "examples": [], "ok": true},
    "zero_volume": {"n": 23729, "n_untradable": 23729, "share": 0.002948, "examples": []},
    "extreme_returns": {"threshold": 0.2, "n": 5544, "share": 0.000689, "examples": []},
    "suspension_runs": {"n_runs": 3332, "max_length": 589, "examples": []},
    "adj_factor_consistency": {"n_mismatch": 0, "max_abs_diff": 2.2737367544323206e-13, "ok": true, "examples": []},
    "fundamental_missing": {
      "pe_ttm": {"n_null": 23729, "share": 0.002948}, "pb_mrq": {"n_null": 23729, "share": 0.002948},
      "ps_ttm": {"n_null": 23730, "share": 0.002948}, "pcf_ncf_ttm": {"n_null": 23729, "share": 0.002948},
      "total_market_cap": {"n_null": 25299, "share": 0.003143}, "circulating_a_market_cap": {"n_null": 25299, "share": 0.003143},
      "industry": {"n_null": 45383, "share": 0.005638}
    }
  },
  "overall_ok": true,
  "warnings": ["zero_volume 与 tradable=false 对齐；extreme_returns 请结合涨跌停/新股规则解读"],
  "note": "…"
}
```

（示例中的数字是**全期口径**；区间/子样本时按实际重算。）

- **失败**：非法日期/未知 check/`extreme_return_threshold` 或 `max_examples` 越界 → `{"error": "..."}`。
- **读取的表/字段**：`prices` 全部价格/量字段；`fundamentals` 的估值/市值/行业字段。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G（质量检测）。
- **典型 query**：“2024 年数据有没有重复、缺口、high<low、复权不一致或异常停牌？” → `data_quality_report(start="2024-01-01", end="2024-12-31")`。
- **为什么深刻**（每个 check 的口径）：
  - `duplicate_keys`：两表按 `(date,symbol)` 计数；当前库 0；任何 >0 都说明数据被重复追加。
  - `calendar_gaps`：对区间内每只股票，以全局交易日为基准，在 `max(first_date,start)` 到 `min(last_date,end)` 之间找缺失的 symbol-date 单元；新股/退市前后不算缺口；缺口为 0 才说明区间内没有“整行缺失”。
  - `high_lt_low`、`nonpositive_prices`：开高低收和复权价 ≤0 或 high<low；应为 0；出现则是硬错误。
  - `zero_volume`：`volume=0`；当前 23,729 行**全部**是 `tradable=false` 停牌日；若出现在可交易日，需要排查（可能是极低流动性/数据问题），不能一概当停牌。
  - `extreme_returns`：只在可交易日、前值有效的 `adj_close` 收益上统计 `|ret| >= threshold`；会包含真实涨跌停/复牌/新股波动，**不是造假证据**；阈值 0.20 时创业板/科创板 20% 涨跌停也会被计入，需结合 `detect_events` 的 `limit_up/down` 与上市日期解释。
  - `suspension_runs`：按 `tradable=false` 连续段统计连续停牌长度；用于识别长期停牌与 T−1 全停牌；停牌段跨区间边界时可能被截断。
  - `adj_factor_consistency`：对每行检查 `adj_close ≈ close*adj_factor`（同时查 adj_open/high/low）；当前最大绝对差 2.3e-13；阈值按相对/绝对 1e-6 记 mismatch；mismatch 会破坏复权收益和除权前收盘。
  - `fundamental_missing`：逐字段 null 数与占比；PE/PB/PCF 的缺失与停牌日对齐，市值为部分交易日/停牌日缺失，行业缺失 0.56%；行业缺失会影响 `describe_universe` 与同行业匹配（E 匹配样本实际只覆盖 52 个行业）。
  - `overall_ok` 只对硬错误（重复、缺口、high<low、非正价、复权不一致）为 false；`zero_volume`、`extreme_returns`、`suspension_runs`、`fundamental_missing` 属于**需要解释的现象**，以 warnings 给出，不直接判坏数据。

#### 2.3.2 `detect_events`

- **签名**：`detect_events(types: list[str] | str | None = None, symbols: list[str] | str | None = None, start: str | None = None, end: str | None = None, return_threshold: float = 0.15, volume_window: int = 20, volume_multiplier: float = 3.0, volume_field: str = "volume", max_rows: int = 200) -> str`
  - `types`：可省略（全部）或列表/逗号分隔：`st_enter, st_exit, suspend_start, suspend_resume, limit_up, limit_down, one_price_limit, extreme_move, volume_spike`。
  - `symbols`：1–50 或省略=全市场；`start`/`end` 省略=数据起止。
  - `return_threshold`：0.01–1.0（默认 0.15）；`volume_window`：5–120（默认 20）；`volume_multiplier`：1.0–20.0（默认 3.0）；`volume_field` ∈ {`volume`,`amount`}（默认 `volume`）；`max_rows`：1–2000（默认 200）。
- **返回 JSON 结构**：

```json
{
  "tool": "detect_events", "data_state": "真实",
  "params": {"types": ["st_enter"], "symbols": null, "start": "2024-01-01", "end": "2024-12-31",
             "return_threshold": 0.15, "volume_window": 20, "volume_multiplier": 3.0, "volume_field": "volume",
             "max_rows": 1},
  "counts_by_type": {"st_enter": 95},
  "rows": [
    {"date": "2024-04-30", "symbol": "002310.SZ", "type": "st_enter", "direction": null, "details": {"prev_is_st": false, "is_st": true}}
  ],
  "n_rows": 1, "n_rows_total": 95, "truncated": true,
  "saved_to": "agents/cache/detect_events_9f3c2a10.csv",
  "note": "事件按 symbol 的相邻观测判定；首条观测不产生转换事件；涨跌停/一字板只在 tradable=true 时判定；…"
}
```

（以上数字仅示意键结构；实际值以数据库为准。）

- **失败**：未知事件类型/非法参数 → `{"error": "..."}`；空结果 → `rows=[]`、`counts_by_type` 全 0、note。
- **读取的表/字段**：`prices`（`date,symbol,open,high,low,close,adj_close,adj_factor,volume,amount,tradable,is_st`）；行业/板块由前缀推断（必要时 `fundamentals.industry` 仅用于展示，不参与事件判定）。
- **来源/负责人/状态**：自写（`st_enter` 定义复用 `e_analysis/scripts/build_events.py` 口径，但工具不 import 该脚本）；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“找出 2024 年所有 ST 戴帽、复牌和一字跌停的事件” → `detect_events(types=["st_enter","suspend_resume","one_price_limit"], start="2024-01-01", end="2024-12-31")`。
- **为什么深刻**（事件定义与已知误报）：
  - **ST 戴帽 `st_enter`**：`prev is_st=false and cur is_st=true`，按 symbol、date 的相邻观测；**首条记录不产生事件**（与 t1 一致；139 只首条即 ST 的股票不会产生首日事件）；同一股票可多次戴帽，每次单独计。**全库默认无筛选时 `st_enter` 为 643 个原始转换，不是 511**；511 是再加 `n_pre≥250/n_post≥60/事件日 tradable`（用 `build_st_events`）。不要把 `detect_events` 的 643 误当最终样本。
  - **ST 摘帽 `st_exit`**：true→false；数据里可能出现“戴帽—摘帽—再戴帽”，`st_enter` 每次分别计；首条记录同样跳过。
  - **停牌 `suspend_start` / `suspend_resume`**：`tradable` true→false / false→true（按相邻观测）；T−1 停牌后 T 复牌是 ST 事件的典型模式：**全部 511 个最终事件的 T−1 均 `tradable=false`、T 均为 `tradable=true`（T 全部是 `suspend_resume`）；其中 497 个事件的 T−2 可交易（T−1 是 `suspend_start`），14 个事件 T−2 也已停牌（停牌在 T−2 或更早开始，T−1 不是 start）**。不要把 T−1 的 0 收益当正常交易日收益。首条记录不判定；连续停牌只有一个 start、一个 resume。
  - **涨跌停 `limit_up/down`**：仅在 `tradable=true` 且有前收盘时判定；用未复权 `close` 与按板块/ST 规则算出的涨跌停价（四舍五入到 0.01）比较，容差 0.005；前收盘用 `prev_close * prev_adj_factor / cur_adj_factor` 做除权除息调整。规则：主板 10%（ST 5%）；创业板（300/301/302）与科创板（688/689）20%（ST 仍 20%）；创业板 2020-08-24 前按 10%（ST 5%）；北交所 30%（当前库无 .BJ 数据）。**新股例外不自动猜测**（见 `price_limits` 与 §6）。
  - **一字板 `one_price_limit`**：`high == low == 对应涨停价或跌停价`（且 `tradable=true`）；输出 `direction=up/down`。只要求 `high==low` 而不要求等于限价会误报（极低流动性/停牌前后可能 high=low）；停牌日直接排除。新股无涨跌幅限制/首日 44% 例外的窗口可能被误判，需结合首个观测日人工复核。
  - **极端收益 `extreme_move`**：可交易日 `adj_close` 相对前值收益的绝对值 ≥ `return_threshold`；`adj_close` 已复权，所以除权除息本身不会制造假极端；但涨跌停、复牌、次新股仍会命中，需要与 `limit_*` 与新闻区分。停牌日不判定（停牌收益按 0 的约定只用于事件研究，不用于“极端”检测）。
  - **放量 `volume_spike`**：对每个可交易日，取该股票之前 `volume_window` 个**可交易日**（排除停牌日）的 `volume_field` 均值作为基准（至少 `max(5, ceil(window/2))` 个有效值才判定；不足则跳过）；当日值 > 基准 × `volume_multiplier` 记为事件；返回 `value, baseline, ratio`。停牌日 volume=0 不参与基准/不产生事件；复牌首日放量、涨跌停日放量很常见，属于真实现象而非数据错误。
  - **已知误报/漏报边界**：数据无公告日、无停牌原因；`st_enter` 的 T 是复牌+首个 ST 可交易日，不是公告日；涨跌停判定依赖板块/ST 状态与 rounding，除权日必须用 `adj_factor` 还原前收盘；2020-08-24 前后的创业板规则、2023-04-10 前后的主板新股规则、ST 状态在 T 日才生效；`one_price_limit` 不区分“自然一字”与“低流动性 one price”。所有事件仅基于本地日频数据，不能证明消息因果。

#### 2.3.3 `price_limits`

- **签名**：`price_limits(symbols: list[str] | str, start: str | None = None, end: str | None = None, limit_pct: float | None = None, max_rows: int = 300) -> str`
  - `symbols`：1–50；`start/end` 可省略；`limit_pct` 可选，0.01–0.50，给出时覆盖规则（用于测试/特例）；`max_rows`：1–2000。
- **返回 JSON 结构**：

```json
{
  "tool": "price_limits", "data_state": "真实",
  "params": {"symbols": ["300325.SZ"], "start": "2021-01-25", "end": "2021-02-05", "limit_pct": null},
  "rows": [{
    "date": "2021-02-02", "symbol": "300325.SZ", "board": "chinext", "is_st": true,
    "prev_date": "2021-02-01", "prev_close": 1.85, "prev_factor": 1.0, "factor": 1.0,
    "prev_close_adj": 1.85, "limit_pct": 0.20,
    "limit_up": 2.22, "limit_down": 1.48,
    "open": 1.48, "high": 1.58, "low": 1.48, "close": 1.48,
    "tradable": true, "at_limit_up": false, "at_limit_down": true,
    "one_price_limit_up": false, "one_price_limit_down": false,
    "limit_note": "chinext_st_20pct"
  }],
  "n_rows": 1, "n_rows_total": 1, "truncated": false, "saved_to": null,
  "note": "前收盘按 adj_factor 做除权除息还原；主板 ST 5%、创业板/科创板 20%（ST 仍 20%）；新股例外未自动识别"
}
```

- **失败**：代码/日期/`limit_pct` 非法、首条无前值不是 error（返回 `limit_* = null`、`limit_note="no_previous_close"`）→ 参数错误才 `{"error": "..."}`。
- **读取的表/字段**：`prices`（`date,symbol,open,high,low,close,adj_factor,tradable,is_st`）。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“给 300325.SZ 算 2021-02-02 的涨跌停价，并判断是不是一字跌停” → `price_limits(["300325.SZ"], "2021-02-02", "2021-02-02")`。
- **为什么深刻**：
  - **板块映射（按代码前缀；当前库实际出现的所有前缀）**：
    - 沪市主板：600/601/603/605（10%；ST 5%）；科创板：688/689（20%；ST 仍 20%；当前库只有 688）；
    - 深市主板：000/001/002/003（10%；ST 5%）；创业板：300/301/302（20%；ST 仍 20%；当前库有 300/301/302，302 仅 `302132.SZ`）；
    - 北交所：`.BJ`（30%；当前库 **0 行**，但校验允许格式；如未来有数据按 30%）。
  - **历史规则**：创业板在 2020-08-24 前为 10%（ST 5%）；数据从 2020-01-02 开始，因此早期创业板行不能一律按 20% 处理。主板新股：2023-04-10 注册制改革后前 5 个交易日无涨跌幅限制；此前主板新股首日有 44% 上限。创业板/科创板注册制新股前 5 个交易日无涨跌幅限制；北交所首日无限制。**数据库没有 listing_date**，`price_limits` 不自动应用新股例外：首个观测无前值返回 null；对 2020-01-02 后上市的股票，只能以 prices 首个观测日作为近似上市日（仅作人工复核提示，不写入规则）。这条限制必须转告使用 `limit_up/down`、`one_price_limit`、`extreme_move` 的人。
  - **前收盘还原**：`prev_close_adj = prev_close * prev_adj_factor / cur_adj_factor`；`limit_up/down = round(prev_close_adj × (1 ± pct), 2)`。例：`002594.SZ` 2025-07-29 前收 337.00、因子 0.328174→0.996258，还原前收约 111.01（而不是 337.00），否则会误判除权日后跌停/极端收益。
  - **判定容差**：`close` 与限价绝对差 ≤0.005 视为触板；`one_price_limit` 要求 `high==low==限价`；`tradable=false` 的日子不出“触板/一字板”（停牌价不是交易价）。
  - **ST 的 5% 只适用于主板**；创业板/科创板 ST 仍是 20%；数据中主板的 ST 日 5% 触板远多于 10%，创业板/科创板 ST 日 20% 触板占主导——规则与数据一致。不要对所有 ST 一律 5%。
  - **局限**：数据不含公告/停牌原因，除权除息日的前收盘以复权因子近似；涨跌停价按 2 位小数四舍五入；极端行情下可能多次触板；本工具不预测次日涨跌停。

#### 2.3.4 `asof_lookup`

- **签名**：`asof_lookup(symbols: list[str] | str, as_of: str, fields: list[str] | None = None, table: str = "fundamentals", strict_before: bool = True, max_staleness_days: int | None = None, max_rows: int = 200) -> str`
  - `symbols`：1–50；`as_of`：`YYYY-MM-DD`；`table` ∈ {`"fundamentals"`, `"prices"`}。
  - `strict_before=True`（默认）→ 只取 `date < as_of` 的最近值；`False` → `date <= as_of`。
  - `fields`：fundamentals 可用 `pe_ttm, pb_mrq, ps_ttm, pcf_ncf_ttm, total_market_cap, circulating_a_market_cap, industry`（默认全部）；prices 可用 `open, high, low, close, adj_close, adj_factor, volume, amount, tradable, is_st`（默认 `adj_close, volume, amount, tradable, is_st`）。
  - `max_staleness_days`：非负整数或 null；按**日历日**计 `as_of − source_date`；超过则把该字段置 null 并列入 `stale_fields`。
- **返回 JSON 结构**：

```json
{
  "tool": "asof_lookup", "data_state": "真实",
  "params": {"symbols": ["300325.SZ"], "as_of": "2021-02-02", "fields": ["pe_ttm","pb_mrq","total_market_cap"], "table": "fundamentals", "strict_before": true, "max_staleness_days": null},
  "rows": [{
    "symbol": "300325.SZ", "as_of": "2021-02-02", "table": "fundamentals",
    "values": {"pe_ttm": -2.888158, "pb_mrq": 2.562924, "total_market_cap": 1860625000.0},
    "source_dates": {"pe_ttm": "2021-01-29", "pb_mrq": "2021-01-29", "total_market_cap": "2021-02-01"},
    "age_days": {"pe_ttm": 4, "pb_mrq": 4, "total_market_cap": 1},
    "stale_fields": []
  }],
  "n_rows": 1, "truncated": false, "saved_to": null,
  "note": "逐字段取最近非空；strict_before=true 不含 as_of 当日；无历史的字段为 null"
}
```

- **失败**：参数/字段非法 → `{"error": "..."}`；某字段无历史值 → `values[field]=null`，不是 error；symbol 不存在 → 该行 values 全 null + `note`。
- **读取的表/字段**：`fundamentals` 或 `prices`；不跨表混合（需要混合请分两次调用）。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“给 2021-02-02 的 300325.SZ 取 T 之前最近一次的 PE、PB、总市值” → `asof_lookup(["300325.SZ"], "2021-02-02", ["pe_ttm","pb_mrq","total_market_cap"])`。
- **为什么深刻**：
  - **逐字段**取最近非空，不是“整行取最近”：T−1 可能停牌，PE/PB 空但总市值有值，t2 的 EV0002 就是这种情况（PE/PB 来自 2021-01-29，市值来自 2021-02-01，log 市值 21.344178）。
  - 默认 `strict_before=True`，从机制上阻止“用 T 日或未来值填 T−1 特征”；`False` 才允许 `<= as_of`，用于“当日收盘后已知”的场景。
  - 不插值、不 `ffill()` 过 as_of，不把行业/ST 状态回填；`staleness` 只作为提示/可选过滤，默认 null（t2 中 PE/PB 在停牌情况下允许回溯到最后一个可交易日，最长约 70 个日历日）。
  - 价格表的 `asof` 在停牌期可能很旧（返回 `age_days`）；请结合 `tradable` 判断，不要把“停牌前的最后价”当当天可交易价。

### 2.4 派生工具（3 个）

#### 2.4.1 `build_benchmark`

- **签名**：`build_benchmark(start: str, end: str, method: str = "equal", universe: list[str] | None = None, industry: str | None = None, max_rows: int = 500) -> str`
  - `method` ∈ {`"equal"`, `"mcap"`}；`universe`（≤500 个代码，可选）与 `industry`（可选）同时给出取交集；都不给=全市场。
  - `max_rows`：1–2000。
- **返回 JSON 结构**：

```json
{
  "tool": "build_benchmark", "data_state": "真实",
  "params": {"start": "2024-01-01", "end": "2024-12-31", "method": "equal", "universe": null, "industry": null},
  "rows": [{"date": "2024-01-02", "ret": 0.0021, "n_constituents": 5100, "index_level": 1.0021}],
  "summary": {"cum_return": 0.08, "ann_vol": 0.18, "max_drawdown": -0.15, "n_days": 242},
  "n_rows": 242, "n_rows_total": 242, "truncated": false, "saved_to": null,
  "note": "等权/市值加权日频基准；收益用 adj_close；停牌股不计入当日收益；市值权重用 t−1 总市值；累计含区间首日收益"
}
```

- **失败**：未知 method、日期非法/start>end、代码/行业非法、`max_rows` 越界 → `{"error": "..."}`；区间无有效成分股 → rows 为空/ret null + note。
- **读取的表/字段**：`prices`（`date,symbol,adj_close,tradable`）与 `fundamentals`（`total_market_cap`/前值、`industry` 若过滤）。
- **来源/负责人/状态**：自写（口径参考 `data_center/market.py` 的市场/行业收益排除停牌规则）；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“2024 年全市场等权基准的日收益和年度最大回撤？” → `build_benchmark("2024-01-01","2024-12-31", method="equal")`；“同行业市值加权基准” → 加 `industry=...`、`method="mcap"`。
- **为什么深刻**：
  - **权重口径**：`equal` = 当日所有有效成分等权；`mcap` = 前一交易日 `total_market_cap` 加权（每只股票用 t−1 的值；缺失则该股当日不进入市值加权），避免用 t 日市值“追涨”造成机械偏差。权重每日再平衡（隐式日频）。
  - **停牌处理**：基准/市场组合**排除** `tradable=false` 的股票（与 `data_center` 的“停牌或无前值不计入收益”一致）；这与事件研究里“停牌收益记 0”不同，必须分开说明。个股/事件口径用 `load_returns` 的 0；基准口径用本工具。
  - **不筛幸存者**：全市场基准不剔除 ST、未来 ST、后来退市的股票（只要在当日有可算收益的行情）；`universe`/`industry` 过滤按当日可得数据。
  - **区间首日**：`index_level` 从 1.0 起，区间首日收益照常计入（与 data_center“累计收益包含所选区间首日收益”一致）；`ret` 需要前一条观测（可在 start 之前）。
  - **局限**：不是官方指数；不含分红税/交易成本/自由流通调整；市值加权只用总市值；行业过滤受行业快照缺失影响。ST 股不会被自动排除。
  - 净值和回撤的 summary 只作辅助；正式分析由 `baseline_market` Agent 输出统一 7 字段 JSON。

#### 2.4.2 `describe_universe`

- **签名**：`describe_universe(as_of: str, symbols: list[str] | None = None, industry: str | None = None, max_rows: int = 100) -> str`
  - `as_of`：必填交易日；`symbols`（≤500）与/或 `industry`（精确行业名）；两者都给取交集；`max_rows`：1–500（行业分布行数上限）。
- **返回 JSON 结构**：

```json
{
  "tool": "describe_universe", "data_state": "真实", "as_of": "2024-12-31",
  "scope": {"symbols": null, "industry": null},
  "n_symbols": 5455, "n_tradable": 5100, "n_suspended": 355,
  "n_st": 300, "n_untradable": 355, "st_share": 0.055,
  "board_distribution": [{"board": "main_sz", "n": 1800}, {"board": "main_sh", "n": 1500}, {"board": "chinext", "n": 1300}, {"board": "star", "n": 800}, {"board": "unknown", "n": 55}],
  "industry_distribution": [{"industry": "C39计算机、通信和其他电子设备制造业", "n_symbols": 500, "n_st": 30, "share": 0.0917, "total_market_cap": 123456789012.0}, {"industry": "未分类", "n_symbols": 30, "n_st": 1, "share": 0.0055, "total_market_cap": null}],
  "missing_industry": {"n_symbols": 30, "share": 0.0055},
  "n_rows": 86, "truncated": false,
  "note": "截面统计；未分类 = fundamentals.industry 为空；含停牌/ST 股；市值缺失不插补"
}
```

- **失败**：参数/日期/代码/行业非法 → `{"error": "..."}`；该日无数据 → counts 0、rows 空 + note。
- **读取的表/字段**：`prices`（date,symbol,tradable,is_st）、`fundamentals`（industry,total_market_cap）当日值。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“2024-12-31 全市场有多少只股票？ST 占比？行业分布？” → `describe_universe("2024-12-31")`。
- **为什么深刻**：
  - **分母**：`n_symbols` 是当日有 prices 行的股票数；`st_share = n_st / n_symbols`；包含停牌股；不要把“可交易数”当分母算 ST 占比。
  - **行业缺失**：`industry` 为空时计入“未分类”并在 `missing_industry` 单列；不能把“未分类”算成一个真实行业。行业分布按当日 `fundamentals.industry`，不是用最新行业回填——行业口径随时间变化会反映在成员变化中。
  - **板块**：由代码前缀推断（见 `price_limits`）；`unknown` 表示未识别前缀（当前库无）；`.BJ` 目前为 0。`302132.SZ` 计入创业板。
  - **全市场 ≠ 可投资域**：包含 ST、停牌、次新股；`n_tradable` 才代表当日可交易。与 E 的 355 事件/923 对照不同——后者是匹配样本，不是全市场。
  - **只查当日**，不使用未来；跨期变化请按日期多次调用或由分析 Agent 处理。

#### 2.4.3 `build_st_events`

- **签名**：`build_st_events(min_pre: int = 250, min_post: int = 60, require_tradable: bool = True, max_rows: int = 1000) -> str`
  - `min_pre`、`min_post`：非负整数（默认 250/60）；`require_tradable`：bool（默认 true）；`max_rows`：1–5000。
- **返回 JSON 结构**：

```json
{
  "tool": "build_st_events", "data_state": "真实",
  "params": {"min_pre": 250, "min_post": 60, "require_tradable": true},
  "counts": {
    "n_events_raw": 643,
    "n_events_after_pre": 540,
    "n_events_after_post": 516,
    "n_events_event_day_tradable": 511,
    "n_events_final": 511,
    "n_events_dropped_pre": 103,
    "n_events_dropped_post": 24,
    "n_events_dropped_tradable": 5,
    "n_events_dropped_total": 132
  },
  "rows": [
    {"event_id": "EV0001", "symbol": "300038.SZ", "event_date": "2021-01-26", "year": 2021, "industry": "I64互联网和相关服务", "n_pre": 259, "n_post": 342, "tradable": true}
  ],
  "n_rows": 511, "n_rows_total": 511, "truncated": false, "saved_to": null,
  "note": "默认参数与 e_analysis/data/events.csv 的 511 个事件逐行一致；首条记录为 ST 不产生事件；n_pre/n_post 含 tradable=false 的行；默认 event_id 与 e_analysis/data/events.csv 一致"
}
```

- **失败**：`min_pre/min_post` 负数或非整数、`max_rows` 越界 → `{"error": "..."}`；无事件 → 计数 0、rows [] + note。
- **读取的表/字段**：`prices`（`symbol,date,is_st,tradable`）+ `fundamentals`（`date,symbol,industry` 用于事件日行业）。
- **来源/负责人/状态**：自写（参数化复刻 `e_analysis/scripts/build_events.py`；不 import、不改既有脚本）；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。参考实现已存在：t1 的 511 事件、计数 643/540/516/511。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G。
- **典型 query**：“按老师口径生成 ST 戴帽事件表，前置 250 日、后置 60 日、事件日可交易” → `build_st_events()`。
- **为什么深刻**：
  - **窗口函数口径**：按 symbol、date 排序；`prev_is_st = LAG(is_st)`；事件条件 `is_st=true AND prev_is_st=false`；首条记录 prev 为 NULL，自动不构成事件（139 只首条即 ST 的股票不产生首日事件）。“首条记录即为 ST”不是手工再判断一次，而是窗口定义自然排除。
  - **n_pre/n_post 含停牌行**：`n_pre = rn−1`、`n_post = n_obs−rn`，包含 `tradable=false` 的行；T−1 停牌也计入 pre；不要用“可交易日数”重算，否则 511 会变。过滤顺序 pre→post→event-day tradable 与 t1 一致（643→540→516→511）；`require_tradable=false` 时 final=516（`n_events_event_day_tradable` 仍报 511）。
  - **event_id 规则**：对最终样本按 `(event_date, symbol)` 升序编号 `EV0001...`；默认参数下与 `e_analysis/data/events.csv` 的 event_id 一一对应。非默认参数会重新编号，不能与 t1 的 event_id 混用。
  - **不含 t2 的两步剔除**：事件日 `total_market_cap` 缺失（6 个）与事件前 `turnover_20` 无有效值（16 个）是 PSM 资格步骤；`build_st_events` 仍返回 511（与 t1 一致），PSM 的 489 应由 `get_event_features` + PSM 逻辑处理，不在这里偷偷剔除。
  - **多事件**：同一股票可多次戴帽，按次计；raw 643 覆盖 2020—2026，不要以为 2020 年也有 final 事件（final 从 2021-01-26 开始，因为需要 250 个前置观测）。
  - **性能**：全库窗口一次扫描；单次应 <30s（目标），可加 `n_pre/n_post` 计数；不落盘除非超 `max_rows`。

### 2.5 可选加分工具（2 个）

#### 2.5.1 `get_forward_returns`

- **签名**：`get_forward_returns(symbols: list[str] | str, signal_date: str, horizons: list[int] | None = None, price_field: str = "adj_close", max_rows: int = 200) -> str`
  - `symbols`：1–50；`signal_date`：`YYYY-MM-DD`；`horizons`：默认 `[1,5,20]`，每个 1–250，去重升序；`price_field` ∈ {`"adj_close"`,`"close"`}，默认 `adj_close`。
- **返回 JSON 结构**：

```json
{
  "tool": "get_forward_returns", "data_state": "真实",
  "params": {"symbols": ["600519.SH"], "signal_date": "2024-01-02", "horizons": [1,5,20], "price_field": "adj_close"},
  "rows": [{"symbol": "600519.SH", "signal_date": "2024-01-02", "horizon": 5, "entry_date": "2024-01-02", "exit_date": "2024-01-09", "entry_price": 1685.0, "exit_price": 1700.0, "fwd_return": 0.008902, "exit_tradable": true, "n_tradable_days": 5, "valid": true}],
  "n_rows": 3, "n_rows_total": 3, "truncated": false, "saved_to": null,
  "note": "前瞻标签使用 signal_date 之后的数据；只能用于评估/回测，绝不能作为 t 时刻特征；h 为该股票自身行序的前 h 条观测"
}
```

- **失败**：非法 symbol/日期/horizon/`price_field` → `{"error": "..."}`；未来行不足 → 该行 `valid=false`、收益 null，不是 error。
- **读取的表/字段**：`prices`（`symbol,date,close/adj_close,tradable`）。
- **来源/负责人/状态**：自写；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G（标签生成）。
- **典型 query**：“给 2024-01-02 的 600519.SH 生成未来 1/5/20 日收益标签” → `get_forward_returns(["600519.SH"], "2024-01-02")`。
- **为什么深刻**：
  - **这是标签，不是特征**：它故意使用 signal_date 之后的数据；若接进特征/模型训练会导致前视。文档和返回 `note` 都必须警告；`get_event_features`/`asof_lookup` 默认严禁未来。
  - 未来收益以该股票自己的行序前进 h 条（不是日历日）；停牌日的 `adj_close` 沿用前值，退出日若停牌则收益反映停牌价，`exit_tradable`/`n_tradable_days` 一并返回供筛选。
  - 用 `adj_close` 避免除权除息假跌；若 `price_field="close"` 必须知道除权日会失真（用于特殊研究而非默认）。
  - 数据末尾/退市前样本会 `valid=false`；ML 时序切分时必须按信号日切、不能随机打乱，且重叠标签（h>1）会带来序列相关——这些风险在 `ml_predict` 的 risk 中必须写明。

#### 2.5.2 `get_event_features`

- **签名**：`get_event_features(events: list[dict] | str, fields: list[str] | None = None, max_rows: int = 200) -> str`
  - `events`：事件列表/JSON 字符串/CSV 路径（相对 `Final_Project/` 或绝对；CSV 至少含 `symbol,event_date`，可含 `event_id`）。每个事件需 `symbol`（合法代码）与 `event_date`（YYYY-MM-DD）。
  - `fields`：`log_mktcap, pe_ttm, pb_mrq, ret_60, vol_60, turnover_20` 的子集；默认全部 6 个（与 t2 一致）。`max_rows`：1–2000。
- **返回 JSON 结构**：

```json
{
  "tool": "get_event_features", "data_state": "真实",
  "params": {"fields": ["log_mktcap","pe_ttm","pb_mrq","ret_60","vol_60","turnover_20"], "n_events": 511},
  "rows": [{
    "event_id": "EV0002", "symbol": "300325.SZ", "event_date": "2021-02-02",
    "log_mktcap": 21.344178, "pe_ttm": -2.888158, "pb_mrq": 2.562924,
    "ret_60": -0.5144356955, "vol_60": 0.6106367246, "turnover_20": 0.0699809389,
    "turnover_valid_days": 20, "prev_tradable": false
  }],
  "n_rows": 200, "n_rows_total": 511, "truncated": true,
  "saved_to": "agents/cache/get_event_features_5d8b7e01.csv",
  "note": "严格只用事件日 T 之前的数据（T−1 及之前）；PE/PB/市值取 T 前最近非缺失；ret_60/vol_60 为 [T−60,T−1] 60 个日频行；turnover_20 为 [T−20,T−1] 日均；与 e_analysis/scripts/psm_match.py 口径一致"
}
```

- **失败**：事件缺少字段/格式非法/未知 feature → `{"error": "..."}`；前置观测不足 → 对应特征 null + note，不报错。
- **读取的表/字段**：`prices`（`date,symbol,adj_close,amount,tradable`）+ `fundamentals`（`date,symbol,total_market_cap,pe_ttm,pb_mrq,circulating_a_market_cap`）。
- **来源/负责人/状态**：自写（口径复用 t2 `e_analysis/scripts/psm_match.py` 的特征定义；独立实现，不 import e_analysis）；event-builder；**已实现（t7），t8 独立验收 84/84 通过**。
- **M1 对应**：M1-A、M1-B、M1-C、M1-D、M1-E、M1-F、M1-G（PIT 特征）。
- **典型 query**：“对 `e_analysis/data/events.csv` 的 511 个事件算 6 个事件前特征” → `get_event_features("e_analysis/data/events.csv")`。
- **为什么深刻**：
  - **严格 T−1 及之前**：`log_mktcap` 取 T 前最近一次非缺失 `total_market_cap` 的对数；`pe_ttm/pb_mrq` 取 T 前最近非缺失（全部 511 个事件的 T−1 为停牌、PE/PB 空，故实际来自最后可交易日，通常 ≤T−2）；`ret_60 = adj_close[T−1]/adj_close[T−61]−1`（含 T−1，共 60 个日频行）；`vol_60` = 这 60 个日收益样本标准差 ×√252；`turnover_20 = mean(amount / circulating_a_market_cap)` over 20 prior rows（停牌日 amount=0 记 0；circ 为空日忽略；无有效日则为 null）。
  - **不插补**：特征缺失返回 null；事件日 `total_market_cap` 缺失的事件需要由调用方按 PSM 口径剔除（6 个）；`turnover_20` 无有效值的事件剔除（16 个）；这不是本工具静默完成的。
  - **行序 vs 日历**：窗口按该股票自己的日频行（含停牌行），与 t2 的 `T-60..T-1` / `T-20..T-1` 行窗口一致；不要用全局日历日切片。`prev_tradable` 与 `turnover_valid_days` 一并返回，方便识别 T−1 停牌和换手缺失。
  - **与既有结果一致**：默认 6 列与 `e_analysis/data/matched.csv` 的特征列同名同义；t7 selfcheck 至少核对 EV0002 等若干事件及 511 事件的汇总不变量；`get_event_features` 与 `asof_lookup` 在 PE/PB/市值上应互相一致。

---

## 3. 分析 Agent 与支撑工具

> **当前状态**：`st_event_study`（戴帽）已封装 `@tool`（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本；`st_exit_study`（摘帽，t16 结果）已封装 `@tool`（t17），t18 独立验收 PASS（92/92）；默认复现 `e_analysis/results/exit_results.json`；t38 已封装 5 个补充事件 @tool（见 §3.6.2）；其输出指标已实现并可复现。`baseline_market`、`ma_backtest`、`ml_predict` 只有接口设计，尚待实现；它们的“输出指标”是契约要求，不是已完成的结果。`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）。

### 3.1 分析 Agent 清单汇总

| Agent | 选题/角色 | 输入 | 输出指标（metrics） | 负责人 | 当前状态 |
|---|---|---|---|---|---|
| `baseline_market` | 通用基线 | `symbols`, `start`, `end`, `weight`, `risk_free` | cum_return、ann_return、ann_vol、max_drawdown、sharpe、calmar、n_days、n_symbols | captain（可再指派） | **待实现** |
| `ma_backtest` | 主选题 C（策略/ML） | `symbol`, `start`, `end`, `fast`, `slow`, `fee_rate` | cagr、ann_vol、sharpe、max_drawdown、calmar、turnover、n_trades、win_rate | captain（可再指派） | **待实现** |
| `ml_predict` | 主选题 C（策略/ML） | `symbol`, `start`, `end`, `horizon`, `model`, `train_window`, `test_window`, `seed` | auc、accuracy、f1、precision、recall、n_train、n_test、n_folds、base_rate | captain（可再指派） | **待实现**（当前无 sklearn，需 numpy 或先装依赖） |
| `st_event_study` | 主选题 E（因果；戴帽） | `events_file`, `matched_file`, `window`, `weighting`, `include_did`, `include_volume` | ATT CAR、SE、t、p、n_events、n_controls、n_symbols、DID coef/SE/t、pre CAR 等 | did-analyst | **已封装 @tool（t10）；t11 独立验收 PASS（54/54）；t12 修复 F1 文本** |
| `st_exit_study` | 主选题 E（因果；摘帽，第二 E Agent） | `events_file`, `matched_file`, `window`, `weighting`, `include_did`, `include_volume` | ATT CAR、SE、t、p、n_events、n_controls、n_symbols、DID coef/SE/t、pre CAR（raw/归一化 Wald）、量能、事件日 AR 等 116 项 | did-analyst | **已封装（t17），t18 独立验收 PASS（92/92）；默认复现 t16 `e_analysis/results/exit_results.json`** |
| `suspend_resume_study` | E 补充事件（停牌复牌） | `events_file`, `matched_file`, `window`, `weighting`, `include_did`, `include_volume` | 同 ST 的 ATT/DID/量能语义；默认对齐 `extra_results.json` 的 `suspend_resume` 组 | event-builder | **已封装 @tool（t38）；默认文件见 §3.6.2** |
| `limit_up_study` | E 补充事件（涨停） | 同上 | 同 ST 语义；默认对齐 `limit_up` 组；T 日限价截断 | event-builder | **已封装 @tool（t38）；5,000 事件子样本** |
| `limit_down_study` | E 补充事件（跌停） | 同上 | 同 ST 语义；默认对齐 `limit_down` 组；T 日限价截断 | event-builder | **已封装 @tool（t38）；5,000 事件子样本** |
| `extreme_up_study` | E 补充事件（极端上涨） | 同上 | 同 ST 语义；默认对齐 `extreme_move_pos` 组；事件定义内生 | event-builder | **已封装 @tool（t38）** |
| `extreme_down_study` | E 补充事件（极端下跌） | 同上 | 同 ST 语义；默认对齐 `extreme_move_neg` 组；事件定义内生 | event-builder | **已封装 @tool（t38）** |
| `st_unlock_event` | E 可选扩展（解禁；与“摘帽”不同） | 需要解禁日期/数量/公告等外部数据 | — | event-builder（如数据接入后） | **不纳入本轮**：当前库无解禁字段 |

> **M2 口径提示**：按题面“≥3 个分析 Agent（≥2 主选题 C + ≥1 基线）”，C 主选题 `ma_backtest`+`ml_predict`=2 与基线 `baseline_market`=1 仍待实现；E 主选题已有 **7 个 E Agent**（`st_event_study` 戴帽、`st_exit_study` 摘帽 + `suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study` 5 个补充事件工具），均为注册 `@tool`；`TOOL_REGISTRY` 当前 **24 项**（17 数据工具 + 7 分析 Agent）；C 的 3 个 Agent 按 C README 显式 import，不自动注册；`st_unlock_event`（解禁）仍不纳入本轮。

### 3.2 `baseline_market`（通用基线）

- **签名（建议）**：`baseline_market(symbols: list[str] | str, start: str, end: str, weight: str = "equal", risk_free: float = 0.0) -> str`
  - `symbols`：1–50 个合法代码；`weight` ∈ {`equal`,`mcap`}；`risk_free` 年化小数（0–0.2）。
- **输入口径**：从 `market.duckdb` 取 `adj_close`，按 `build_benchmark` 的基准口径（排除停牌、日频再平衡；`mcap` 用 t−1 总市值权重）；区间首日收益计入；不需要联网。
- **输出指标**：
  - `cum_return`：区间累计收益（复利，含首日）；`ann_return`：年化收益 `(1+cum)^(252/n_days)-1`；`ann_vol`：日收益样本标准差 ×√252；`max_drawdown`：最大回撤（负数）；`sharpe = (ann_return - risk_free)/ann_vol`；`calmar = ann_return/abs(max_drawdown)`；`n_days`、`n_symbols`。
- **7 字段骨架**：`agent="baseline_market"`，`as_of=end`，`universe=symbols`，`params={start,end,weight,risk_free}`，`metrics={...}`，`conclusion` 一句话（区间收益/波动/回撤水平），`risk` 至少含“历史不代表未来/样本区间短/停牌与幸存者偏差/未计交易成本”。
- **负责人/状态**：captain（可再指派）；**待实现**。
- **典型 query**：“算 600519.SH 和 000001.SZ 等权组合 2024 年的累计收益、年化波动、最大回撤和 Sharpe。”
- **风险**：等权/市值加权均为简化基准；不含交易成本、税费、冲击成本；mcap 权重缺失时当日剔除该股；停牌股不计当日收益；结果仅匹配样本内。

### 3.3 `ma_backtest`（主选题 C：双均线回测）

- **签名（建议）**：`ma_backtest(symbol: str, start: str, end: str, fast: int = 5, slow: int = 20, fee_rate: float = 0.001) -> str`
  - `fast`/`slow`：正整数且 `fast < slow`（例如 5/20、20/120）；`fee_rate`：单边费率（0–0.05）；`symbol` 单个合法代码。
- **交易规则**：`adj_close` 上计算 fast/slow SMA；fast 上穿 slow 买入、下穿卖出；**t 日收盘信号，t+1 个可交易日收盘成交**（无前视）；long-only、全仓进出、无杠杆/做空；买卖各收 `fee_rate`；停牌日不能成交（顺延到下一个可交易日）；不要求 50ETF（本库无 ETF，使用个股）。
- **输出指标**：`cagr`、`ann_vol`、`sharpe`、`max_drawdown`、`calmar`、`turnover`（换手：成交额/平均权益，按定义写明单边或双边）、`n_trades`、`win_rate`（若按回合定义清楚）、`final_equity`、`n_days`；`universe=[symbol]`；`as_of=end`。
- **负责人/状态**：captain（可再指派）；**待实现**。
- **典型 query**：“600519.SH 2020–2024 年 20/120 双均线，含双边 0.1% 成本，报告 CAGR、Sharpe、MDD、Calmar 和换手率。”
- **风险**：参数尝试带来过拟合；成本假设不完整/无滑点；停牌/涨跌停日成交不可得；单一股票结论不可外推；历史表现不代表未来。**注意**：课程示例提到 50ETF，但当前 `market.duckdb` 无 ETF 数据；若要用 ETF 必须另接数据源并标注，不能假装本地有。

### 3.4 `ml_predict`（主选题 C：时序预测）

- **签名（建议）**：`ml_predict(symbol: str, start: str, end: str, horizon: int = 5, model: str = "logistic", train_window: int = 250, test_window: int = 60, seed: int = 42, features: list[str] | None = None) -> str`
  - `horizon`：1–60 个交易日；`model` 当前仅承诺 `"logistic"`（可扩展）；`train_window/test_window` 正整数；`seed` 固定随机种子（如用随机优化）；`features` 从固定白名单选择，默认 `ret_5, ret_20, vol_20, turnover_20, log_mktcap, pe_ttm, pb_mrq`。
- **特征与标签（PIT）**：决策时点为 t 日收盘；特征只能用 t 日及之前已知的数据；标签 `y=1[adj_close_{t+h}/adj_close_t − 1 > 0]`（未来 h 个该股票自身行）；停牌按 `adj_close` 的既有口径（停牌行价格沿用前值，收益为 0）并报告有效样本；缺失特征/标签按明了规则删除并报告数量；**不得随机切分**。
- **验证**：滚动/扩展窗口（walk-forward）：先 `train_window` 训练，随后每 `test_window` 重新训练并在下一个 `test_window` 上预测；标准化参数只用训练窗估计；不 shuffle；每个 fold 报告 n_train/n_test，最终报告 OOS 汇总。
- **输出指标**：`auc`、`accuracy`、`f1`、`precision`、`recall`、`base_rate`、`n_train`、`n_test`、`n_folds`；可加 `auc_fold_mean`/`auc_fold_std`。`universe=[symbol]`；`as_of=end`。
- **负责人/状态**：captain（可再指派）；**待实现**。**当前环境没有 sklearn/scipy/statsmodels**：要么用 numpy 实现加权/普通逻辑回归与 AUC，要么在任务中明确安装依赖后再实现；不要把未安装的库写成可用。
- **典型 query**：“用 600519.SH 的 2020–2024 数据做 5 日涨跌分类，walk-forward 验证，报告 AUC 和 F1。”
- **风险**：标签重叠（h>1）导致样本相关；时序漂移与结构变化；类别不平衡；指标少/区间短；仅统计关联，不是可交易策略（未计交易成本）；不能把 `get_forward_returns` 标签混入特征。

### 3.5 `st_event_study`（主选题 E：ST 戴帽效应）

- **签名（已实现，t10）**：`st_event_study(events_file: str = "e_analysis/data/events.csv", matched_file: str = "e_analysis/data/matched.csv", window: tuple[int, int] = (-1, 20), weighting: str = "inv_k", include_did: bool = True, include_volume: bool = True) -> str`
  - `window`：事件时间窗口 [lo, hi]（默认 [−1,+20]）；`weighting` ∈ {`inv_k`,`equal`}；`include_did`/`include_volume` 控制是否返回对应指标；`events_file`/`matched_file` 默认读既有 e_analysis 产物，也可传其他路径。
- **输入与口径**：`e_analysis/data/events.csv`（511 事件）；`e_analysis/data/matched.csv`（355 事件/923 对照/1278 行）；收益用 `adj_close`，停牌日收益 0；事件时长 T 定义见 §1.2；CAR/ATT 用事件层匹配对照（对照权重 1/k 或 equal）；标准误按被处理股票聚类（CR1）；DID 为股票+日历日期双向 FE，post τ≥0，权重 treated=1/control=1/k（`inv_k`）或 equal，标准误按 treated symbol 聚类。**默认参数必须复现现有结果**。
- **输出指标（默认参数下的现有值；t10 封装已核对）**：

| 指标 | 值（默认参数） |
|---|---:|
| `att_car_m1_p20` / `att_car_20` | **−0.236957695864**（−23.696%） |
| `att_car_m1_p20_se` | 0.017152233681 |
| `att_car_m1_p20_t` / `t_stat` | −13.814975954 |
| `att_car_m1_p20_p` / `p_value` | 9.151574e−35 |
| `n_events` / `n_controls` / `n_symbols` / `n_obs` | 355 / 923 / 341 / 1,278 |
| equal 权重 ATT | −0.236184517253（t=−13.80） |
| `pre_car_m60_m11`（事件前 CAR） | +0.036097824918（t=3.22） |
| `did_coef`（return m1_p20 inv_k） | −0.012067398507（−1.207%/日） |
| `did_se` / `did_t` / `did_p` | 0.001166541006 / −10.344598640 / 5.49e−22 |
| `did_n_obs` | 28,110 |
| 量能（匹配超额口径 [0,+20]） | 异常 log 换手 −0.250550（t=−5.60）；异常 log 成交量 −0.281663（t=−6.30） |

- **7 字段要求**：`agent="st_event_study"`（不要直接沿用原 JSON 的 `did-analyst`，除非同时保留说明字段）；`as_of="2026-12-11"`；`universe` = e_analysis/data/matched.csv 的 unique symbols 共 **1,039** 个（`list[str]`；不要用 dict）；`params` 包含 events/matched 路径、window、weighting、口径、聚类、数据状态；`metrics` 为数值字典（上述默认值）；`conclusion` 只说匹配样本内效应，不主张无条件因果；`risk` 非空列表（至少见下）。
- **必须报告的风险**：平行趋势仅部分成立（CAR[−60,−11]=+3.610%、t=3.22；联合 Wald chi2(50)=77.29、p=0.0079；pre 50 个系数中 1 个 5% 显著；临近事件前 [−10,−2] 存在负向漂移）；ST 非随机/不可观测混杂；全部事件 T−1 停牌（T 是复牌+首次 ST 可交易日，不是公告日）；ST 5%/板块涨跌停限制；退市/样本删失；行业口径（匹配样本仅 52 个行业）；对照跨事件复用（757 只对照支撑 923 行）；事件在 130 个交易日聚集；估计的是匹配样本 ATT，不是总体 ATE。
- **负责人/状态**：did-analyst；**已封装 @tool（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本**：`agents/analysis_agents.py` 的 `st_event_study`，已从 `agents/__init__.py` 导出并自动进入 `TOOL_REGISTRY`；自检 `agents/checks/selfcheck_e_agent.py` **9/9 PASS**（默认参数复现本节上表数字，误差 ≤1e-9；冷启动默认调用约 6–7s、热调用约 1.3–1.4s）。现有底层文件：`e_analysis/scripts/did_estimate.py`、`e_analysis/scripts/verify_did.py`、`e_analysis/results/did_results.json`、`e_analysis/results/did_results_table.csv`、`e_analysis/results/car_by_event.csv`、`e_analysis/results/event_study_coefs.csv`、`e_analysis/results/parallel_trend_summary.csv`、`e_analysis/reports/did_summary.md`；独立复核见 `e_analysis/reports/verify_report.md`（`e_analysis/scripts/verify_did.py` 505/505 通过、报告数字抽查 12 项一致）。底层文件与 e_analysis 目录在本封装中保持只读、未改动。
- **t11 独立验收（2026-12-15）**：**PASS**；`agents/checks/verify_event_agent.py` 默认 **54 PASS / 0 FAIL / 54 checks**，覆盖默认数值全精度复现、参数真实性（equal、(0,10)、(-5,20) 等重算）、错误路径、只读/副作用与性能（冷启动约 6.69s、热调用约 1.36s）；报告见 `agents/checks/event_agent_verify.md`。`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）。
- **t12 修复 F1（2026-12-15）**：`st_event_study` 的 risk/conclusion 文本已改为只引用本次 `metrics` 或明确标注“默认匹配样本事实”；不再硬编码 strict 1:3 的 +1.96%/t=1.65 等本工具未计算的数字。稳健性数字指向 `e_analysis/reports/robustness.md`；`agents/checks/selfcheck_e_agent.py` 新增第 9 项（风险文本随参数变化）并 **9/9 PASS**。证据见 `agents/checks/event_agent_verify.md` 的 F1 项及 t12 自检。
- **典型 query**：“在 e_analysis/data/matched.csv 上估计 ST 戴帽对 [−1,+20] 收益的影响，报告 ATT、SE、t、DID 和事件前趋势。”
- **实现注意**：封装时应调用/复用 `e_analysis/scripts/did_estimate.py` 的核心计算，而不是把 `e_analysis/results/did_results.json` 的静态数字硬编码；默认参数要逐一复现上表。新的参数组合（其他 window/weight）应重新计算并输出对应 n_events/n；不能只改标签不改数。
- **t10 封装实现与自检结果（已核验，2026-12-15）**：
  - **文件/导出**：`agents/analysis_agents.py` 定义 `@tool st_event_study`（另有模块级纯函数 `compute_event_study_metrics(data, window, weighting, include_did, include_volume)` 便于测试）；`agents/__init__.py` 导出 `st_event_study`，装饰器自动登记 `TOOL_REGISTRY["st_event_study"]`。输出 `agent="st_event_study"`；底层 `e_analysis/results/did_results.json` 的 `agent="did-analyst"` 在 `params.agent_note` 中说明映射（同一计算口径，原文件未改）。
  - **复用方式**：按文件路径只读读入 `e_analysis/scripts/did_estimate.py` 源码并 exec 成模块（不写 `e_analysis/`、不产生 `__pycache__`）；调用 `load_data`、`win_sum`、`win_mean`、`fit_event_level`、`build_long_panel`、`fit_panel_fe`、`event_study_one`、`parallel_trend_wald` 重新计算；**不读取 `e_analysis/results/did_results.json` 的静态数字作为结果**。核心数据按 `(DB 路径+stat, matched 路径+stat)` 做最多 2 份的进程内短缓存，工作流重复调用可复用已加载面板。
  - **参数与真实重算**：`window` 必须为长度 2 的整数序列且 `-60 ≤ lo ≤ 0 ≤ hi ≤ 60`；`weighting ∈ {inv_k, equal}`；`include_did`/`include_volume` 为 bool。ATT/SE/t/p/n 按请求 `window` 重新估计：`att_car_20`/`att_car_20_se`/`t_stat`/`p_value`/`n_events`/`n_controls`/`n_symbols`/`n_obs` 对应当前请求窗口（默认 `(-1,20)` 即 CAR[−1,+20]），并有窗口命名键 `att_car_{tag}`（默认 `att_car_m1_p20`；如 `(0,10)` → `att_car_0_p10`、`(-5,20)` → `att_car_m5_p20`）。`equal` 权重始终另算：`att_car_20_equal*` / `att_car_{tag}_equal*`。事件前固定 `[-60,-11]`：`pre_car_m60_m11*`（及 equal 版）。DID 默认面板为请求窗口 `[lo,hi]`、`post=1[τ≥0]`；当 `lo=0`（无 pre 期）时自动加入 `τ=-1` 作为基准日，`params.did_window=[-1,hi]` 明示，不照搬默认窗口数字；DID 权重/聚类随 `weighting`。量能窗口为事件后 `[0,hi]`（默认 `[0,20]`）；`include_volume=True` 且 `hi<4`（不足 5 个交易日）时返回明确 error（或设 `include_volume=False`）。`include_did=False`/`include_volume=False` 时不计算、不返回对应 `did_*`/量能键。
  - **params 内容**：events/matched 路径（相对 Final_Project 的 POSIX 路径或绝对路径）、`window`、`weighting`、`include_did`、`include_volume`、`pre_window`、`did_window`、`volume_window`、`return_definition`（adj_close 收益、停牌日 0）、`event_time_definition`（T=停牌后复牌且首次 ST 可交易日，不是公告日）、`abnormal_return_definition`（事件层 1/k 或 equal）、`clustering`（按 treated symbol 聚类 CR1）、`did_specification`（股票 FE + 日历日期 FE、post、权重）、`volume_definition`、`pre_trend_test`（联合 Wald、近事件窗口）、`sample_counts`、`data_state="真实"`、`is_simulated=false`、`data_source`、`engine`、`agent_note`、`metrics_key_note`、`as_of`。
  - **输出与校验**：顶层严格 7 字段；`as_of` 取数据最大日期（当前 `2026-12-11`）；`universe` = e_analysis/data/matched.csv 的 unique symbols 字典序 `list[str]`（默认 1,039）；`metrics` 为有限数值字典（默认含 `att_car_20*`、`att_car_m1_p20*`、`att_car_20_equal*`、`pre_car_m60_m11*`、`did_coef/se/t/p/n_obs/n_events/n_controls/n_symbols`、`log_vol_0_p20_inv_k*`、`log_turn_0_p20_inv_k*`、别名 `abnormal_log_volume*`/`abnormal_log_turnover*`、`pre_wald_chi2/df/p`、`near_pre_mean_ar` 等）；`conclusion` 说明匹配样本内方向/量级/显著性，并明确“不是总体 ATE、不主张无条件因果”；`risk` 为非空字符串列表（6 条，覆盖平行趋势仅部分成立、T−1 全停牌且事件日不是公告日、ST 非随机/可观测混杂、对照跨事件复用与退市删失、部分匹配/权重、涨跌停/行业口径）。
  - **路径与错误**：相对路径按 `Final_Project/` 解析，也接受绝对路径；DB 用 `tool_runtime.resolve_db_path()` 只读打开。校验 events/matched 非空、必要列、event_id 唯一、matched 事件均在 events 中且 event_date/symbol/industry 一致、每个事件恰 1 个 treated 且 `n_controls_in_set`=对照行数、无重复 `(event_id,symbol)`；参数/文件/一致性错误一律返回 `{"error": "可读中文原因"}`，不抛裸异常、不静默修正。events 只读用于校验与样本计数，核心估计基于 e_analysis/data/matched.csv。
  - **自检结果**：`python agents/checks/selfcheck_e_agent.py` → **9 PASS / 0 FAIL / 9 checks**：契约/注册/docstring/签名；默认参数 45 个指标对 `e_analysis/results/did_results.json` 差异 ≤1e-9 且与本节上表 rounded 值一致；equal 重算；自定义窗口 `(0,10)`、`(-5,20)`；`include_did`/`include_volume` 开关；40 个错误输入用例（非法 weighting/window/flags/路径/空文件/缺列/事件-匹配不一致等）均返回 `{"error"}`；绝对路径与重复调用字节一致；只读检查（e_analysis 31 个文件、DB size/mtime 未变，无 `__pycache__`）。
  - **耗时**：冷启动默认调用约 **6–7s**、热调用约 **1.3–1.4s**（目标 <60s；含默认面板双向 FE DID 与量能计算，不跑稳健性 66 项）。
  - **示例值**：`weighting="equal"` → ATT −0.236184517253、DID −0.009266796350、pre CAR +0.021754712326；`window=(0,10)` → ATT −0.234569011098（t=−17.281）、DID（`did_window=[-1,10]`）−0.024441637369、量能窗口 `[0,10]` log 成交量 −0.434378745648；`window=(-5,20)` → ATT −0.255899194849（t=−14.643）、DID −0.011024026023（n_obs=33,222）。
  - **边界**：不提供稳健性 66 项（仍读 `e_analysis/results/robustness.csv`）；自定义 matched 文件须与 events_file 一致且 DB 中有对应行情；`lo=0` 的 DID 基准日规则与 `hi<4` 的量能限制见上；不修改 `e_analysis/`、`market.duckdb`、`data_center/`。

### 3.6 `st_exit_study`（主选题 E：ST 摘帽效应；第二 E Agent）

- **签名（已实现，t17）**：`st_exit_study(events_file: str = "e_analysis/data/events_exit.csv", matched_file: str = "e_analysis/data/matched_exit.csv", window: tuple[int, int] = (-1, 20), weighting: str = "inv_k", include_did: bool = True, include_volume: bool = True) -> str`
  - `window`：事件时间窗口 [lo, hi]（默认 [−1,+20]）；`weighting` ∈ {`inv_k`,`equal`}；`include_did`/`include_volume` 控制是否返回对应指标；`events_file`/`matched_file` 默认读 t15 的摘帽产物，也可传其他路径。
- **输入与口径**：`e_analysis/data/events_exit.csv`（t15：350 个摘帽事件）；`e_analysis/data/matched_exit.csv`（t15：229 事件/586 对照/815 行；**主样本，不使用 matched_exit_st***）；universe = matched_exit 的唯一 symbol 排序 `list[str]`，共 **690** 个。摘帽事件 T = 每只股票 `is_st` 由 true 变 false 的首个交易日；**T-1 全部停牌（229/229），T 为复牌且首个 `is_st=false` 的可交易日，不是公告日**；停牌日收益按 0。PSM 与戴帽同条件：同事件日、同行业、非 ST、可交易、1:3 最近邻、卡尺 0.2×SD(logit PS)。事件层 AR/CAR 用 treated − 匹配对照加权均值（inv_k 或 equal），标准误按 treated symbol 聚类（CR1）；DID 为股票+日历日期双向 FE，post τ≥0；量能为事件后 [0,+20] 异常 log 成交量/换手；事件研究同时报告原始 AR 与相对 τ=-1 系数（注意 T-1 参考日偏移）。
- **默认输出指标（t16 `e_analysis/results/exit_results.json` 全 116 个指标，默认参数下逐项 ≤1e-9 复现）**：

| 指标 | 值（默认参数） |
|---|---:|
| `att_car_m1_p20` / `att_car_20` | **+0.056717167**（+5.672%） |
| `att_car_20_se` / `t_stat` / `p_value` | 0.028632864 / 1.980842 / 0.0488379 |
| `n_events` / `n_controls` / `n_symbols` / `n_obs` | 229 / 586 / 224 / 815 |
| equal 权重 ATT | +0.052010869（t=1.84，p=0.067108） |
| `pre_car_m60_m11` | +0.003232181（t=0.2700，p=0.7874） |
| pre 归一化 Wald / raw AR 水平 Wald | χ²(50)=117.580540（p=2.282e−07） / χ²(50)=65.830158（p=0.06598） |
| 参考日 AR（τ=−1） / T−1 对照加权均值 | −0.010160486（t=−6.64） / +0.010160486 |
| `did_coef`（inv_k） / `did_se` / t / p / N | +0.005390281/日 / 0.001530344 / 3.5223 / 5.189e−04 / 17,930 |
| equal DID | +0.004990887/日（t=3.72，p=2.478e−04） |
| 事件日原始 AR / 归一化系数 | +0.049053497（t=1.9313，p=0.05472） / +0.059213983（t=2.3328，p=0.02055） |
| 异常 log 成交量 / 换手 [0,+20] | +0.782443804（t=16.606） / +0.797229625（t=17.147）；equal +0.781268901 / +0.797881292 |
| T 日事实 / 匹配率 / k 分布 | 一字/接近涨停 32 个、|ret|≥15% 极端 5 个；匹配率 **65.4%（229/350）**；k=1:36、2:29、3:164 |

- **7 字段要求**：`agent="st_exit_study"`；`as_of="2026-12-11"`；`universe` = matched_exit 唯一 symbol 排序 `list[str]`（**690**，不是戴帽的 1,039；不是 matched_exit_st*）；`params` 含 events/matched 路径、event_type/event_definition（摘帽）、event_time_definition（T=停牌复牌且首个非 ST 可交易日、不是公告日）、window、weighting、口径、聚类、did_window/volume_window、`t_minus_1_fact`、`pre_trend_test`（归一化与 raw 水平 Wald、参考日）、`sample_counts`（含 match_rate=229/350=0.654286）、数据状态“真实”；`metrics` 为 116 个有限数值（默认复现 t16 e_analysis/results/exit_results.json）；`conclusion` 分层表述；`risk` 非空 6 条（见下）。
- **必须保留的摘帽风险（与 t16 报告口径一致）**：① raw pre CAR[−60,−11] 不支持明显预趋势（t=0.27、p≈0.79；raw AR 水平 Wald p≈0.066），但归一化 pre 系数因 T-1 treated 停牌收益=0、对照 T-1 加权均值 +1.016% 而被参考日机械抬高（归一化 Wald 拒绝，不能宣称平行趋势成立）；② 累计 CAR 对一字涨停/极端复牌敏感（t16 稳健性：剔除后 ATT 不显著，DID 与量能仍显著），正收益证据弱于量能证据；③ T-1 全部停牌、T 不是公告日；④ 摘帽非随机/可观测混杂；⑤ 对照跨事件复用与退市删失；⑥ 匹配率仅 65.4%（229/350），外推到全样本需谨慎。risk 只写本次 metrics/当前样本可核验的数字或明确标注“t16 稳健性/本工具不重算”的定性结论；不得出现本工具未计算的静态数字。
- **负责人/状态**：did-analyst；**已封装（t17），t18 独立验收 PASS（92/92）**：`agents/analysis_agents.py` 的 `st_exit_study`，已从 `agents/__init__.py` 导出并自动进入 `TOOL_REGISTRY`；默认参数复现 t16 `e_analysis/results/exit_results.json` 全部 116 个指标（误差 ≤1e-9）；error 返回、只读、路径解析与 `st_event_study` 同一契约。自检 `agents/checks/selfcheck_exit_agent.py` **9/9 PASS**（默认/equal/自定义窗口/include 标志/错误/确定性/只读/旧工具回归）；独立验收报告见 `agents/checks/exit_agent_verify.md`（**92 PASS / 0 FAIL**）。t16 报告与稳健性/异质性/对比见 `e_analysis/results/exit_results.json`、`e_analysis/results/exit_key_numbers.csv`、`e_analysis/results/exit_robustness.csv`、`e_analysis/reports/exit_robustness.md`、`e_analysis/results/exit_heterogeneity.csv`、`e_analysis/results/exit_compare_enter_exit.csv`、`e_analysis/reports/exit_verification.md`、`e_analysis/reports/E_报告_摘帽.md`。
- **实现说明（t17）**：
  - **复用**：调用 `compute_event_study_metrics(...)` 得到公共事件层 ATT/pre/DID/量能；再用 `did_estimate` 核心补 equal DID、equal 量能、事件研究 raw/归一化诊断；不复制另一套估计器、不读取 `e_analysis/results/exit_results.json` 的静态数字。`e_analysis/scripts/did_estimate.py` 仍按文件路径只读 compile/exec（不写 `e_analysis/__pycache__`）。
  - **摘帽专用诊断**：在 `analysis_agents.py` 内用 `did_estimate` 的 AR 定义计算 raw AR 序列、参考日 AR、raw 水平 Wald、near 窗口、事件日 AR；T 日一字/接近涨停与极端计数用只读 DuckDB 查询 treated 事件当日 `high/low/adj_close` 得到（缓存按 DB+matched stat，最多 2 份）；不改变 `st_event_study` 的任何行为/数值/文案。
  - **参数与文本**：`window`/`weighting`/include 标志真实重算（equal ATT、DID、pre/Wald、量能、事件日 AR 随参数更新）；`lo=0` 的 DID 自动使用 τ=−1 基准日并在 `params.did_window` 明示；`include_did=False`/`include_volume=False` 时不返回对应指标，且 conclusion/risk 不描述未返回结果；risk/conclusion 的数字/方向随当前 metrics 变化，不出现默认专属静态字面量。
  - **性能/边界**：默认调用冷启动约 4.5–5.5s、热调用约 0.7–1.0s（本机实测；受机器/并发影响；目标 <60s；含加载数据、DID、量能、事件日价格查询；不跑稳健性 66 项）；不修改 `e_analysis/`、`market.duckdb`；自定义 matched 文件须与 events_file 一致且 DB 中有对应行情；`hi<4` 且 `include_volume=True` 返回明确 error。
- **典型 query**：“在 e_analysis/data/matched_exit.csv 上估计 ST 摘帽对 [−1,+20] 收益的影响，报告 ATT、SE、t、DID、事件前 raw/归一化 trend、量能与事件日 AR。”
- **与其他条目区分**：`st_exit_study` 是“摘帽”（`is_st` true→false），不是“解禁”；`st_unlock_event` 仍不纳入本轮。默认使用 `e_analysis/data/matched_exit.csv` 主样本，不使用 t19/t21 的“仍 ST 对照” `matched_exit_st*` 文件；t20 的仍 ST 对照稳健性另见 §3.6.1，不是该工具的默认输入。

#### 3.6.1 E 的“仍 ST”对照稳健性（t20；非独立 @tool）

- **定位与主样本**：这是 t20 追加的稳健性分析，**不是独立 `@tool`**，不进入 `TOOL_REGISTRY`（registry 仍为 24 = 17 数据工具 + 7 分析 Agent（仍 ST 对照本身仍不是独立的已注册 @tool））。E 的主结果仍以 `e_analysis/data/matched_exit.csv` 的 **229 事件主样本（非 ST 对照）** 为准，即 `st_exit_study` 的默认输入与默认 116 个指标；仍 ST 对照只作为稳健性，不替代主样本。
- **仍 ST 对照口径**：使用 t21 平衡版 `e_analysis/data/matched_exit_st_bal.csv`（t19 strict 的 157/300 未达标版与 broad 版仅作背景，不采用）；候选对照需同事件日、同行业、事件日 `tradable=true`、事件日前 ≥250 观测、6 个 T−1 及之前特征完整、事件日 `is_st=true`，且在 `[T,T+20]` 的 21 个交易日观测上始终 `is_st=true`（窗口内允许有停牌日；t20 V4 的 157 个对照中 13 个在 21 日内至少 1 日 `tradable=false`）；t21 选定 V4：PS 卡尺 `0.2×SD(ps_logit)`、**1:1**、PS 最近邻；样本 **157 events / 157 controls / 314 rows**，k=1:157，匹配后 6 个协变量 **after max|SMD|=0.039585（<0.1，达标）**；匹配率 44.86%（157/350），未匹配 193。
- **结果索引（数字以 t20 最终产出为准）**：默认 `[-1,+20]`、inv_k（k=1，故 equal 相同）、按 treated symbol 聚类 CR1：ATT CAR **+2.102%**（SE 3.409%，t=0.62，p=0.5385，不显著）；DID **+0.404%/日**（t=3.73，p=2.681e−04）；异常 log 成交量/换手 **+1.028/+1.040**；pre CAR −0.507%（但 raw/归一化 pre Wald 均拒绝）。完整结果、变体与局限见：
  - `e_analysis/results/exit_st_results.json`（7 字段；agent=`st_exit_study_st_control`；as_of=2026-12-11；universe=222 个 symbol 的 `list[str]`）
  - `e_analysis/reports/E_报告_摘帽.md` **§8 “仍 ST 对照组的稳健性（t20 追加）”**（§8.1 样本/平衡、§8.2 估计、§8.3 与主方案对比、§8.4 局限）
  - `e_analysis/reports/exit_st_summary.md`、`e_analysis/results/exit_st_compare.csv`、`e_analysis/results/exit_st_table.csv`、`e_analysis/results/exit_st_event_study_coefs.csv`、`e_analysis/results/exit_st_car_by_event.csv`
  - 图：`e_analysis/figures/exit_st_parallel_trend.png`；脚本：`e_analysis/scripts/exit_st_estimate.py`、`e_analysis/scripts/exit_st_report.py`、`e_analysis/scripts/exit_st_plot.py`
- **解释边界**：仍 ST 对照按未来 21 日状态筛选，存在后处理选择/存活偏差；识别的是“摘帽 vs 仍 ST”，不是总体摘帽效应；仅 6 个可观测特征平衡、只匹配 157/350（44.9%）、预趋势 raw/normalized Wald 均拒绝、CAR 不显著；不能据此主张更强因果，也不能把仍 ST 稳健性数字当作主结果。

#### 3.6.2 E 补充事件研究（5 个已注册 @tool）

- **定位**：t38 将 t31/t32 的补充事件层封装为与 `st_event_study`、`st_exit_study` 同级的分析 Agent；实现文件为 `agents/analysis_agents_extra.py`，5 个均为注册 `@tool`，进入 `TOOL_REGISTRY`。`TOOL_REGISTRY` 当前 **24 项** = 17 数据工具 + **7 分析 Agent**（2 个 ST + 5 个补充事件）；E 分析 Agent 共 7 个。C 的 3 个 Agent 仍按 C README 显式 import，不自动注册；`st_unlock_event` 不纳入本轮。补充事件仍只作事件研究/描述性关联，不是强因果结论，也不能替代 ST 主研究。
- **5 个工具与默认文件**：

| @tool | event_group | 默认 events_file | 默认 matched_file |
|---|---|---|---|
| `suspend_resume_study` | `suspend_resume` | `e_analysis/data/extra_events_suspend_resume.csv` | `e_analysis/data/extra_matched_suspend_resume.csv` |
| `limit_up_study` | `limit_up` | `e_analysis/data/extra_events_limit_up.csv` | `e_analysis/data/extra_matched_limit_up.csv` |
| `limit_down_study` | `limit_down` | `e_analysis/data/extra_events_limit_down.csv` | `e_analysis/data/extra_matched_limit_down.csv` |
| `extreme_up_study` | `extreme_move_pos` | `e_analysis/data/extra_events_extreme_move_pos.csv` | `e_analysis/data/extra_matched_extreme_move_pos.csv` |
| `extreme_down_study` | `extreme_move_neg` | `e_analysis/data/extra_events_extreme_move_neg.csv` | `e_analysis/data/extra_matched_extreme_move_neg.csv` |

- **5 个签名（默认文件）**：
  - `suspend_resume_study(events_file="e_analysis/data/extra_events_suspend_resume.csv", matched_file="e_analysis/data/extra_matched_suspend_resume.csv", window=(-1,20), weighting="inv_k", include_did=True, include_volume=True) -> str`
  - `limit_up_study(events_file="e_analysis/data/extra_events_limit_up.csv", matched_file="e_analysis/data/extra_matched_limit_up.csv", window=(-1,20), weighting="inv_k", include_did=True, include_volume=True) -> str`
  - `limit_down_study(events_file="e_analysis/data/extra_events_limit_down.csv", matched_file="e_analysis/data/extra_matched_limit_down.csv", window=(-1,20), weighting="inv_k", include_did=True, include_volume=True) -> str`
  - `extreme_up_study(events_file="e_analysis/data/extra_events_extreme_move_pos.csv", matched_file="e_analysis/data/extra_matched_extreme_move_pos.csv", window=(-1,20), weighting="inv_k", include_did=True, include_volume=True) -> str`
  - `extreme_down_study(events_file="e_analysis/data/extra_events_extreme_move_neg.csv", matched_file="e_analysis/data/extra_matched_extreme_move_neg.csv", window=(-1,20), weighting="inv_k", include_did=True, include_volume=True) -> str`
- **统一接口**：`(events_file: str, matched_file: str, window: tuple[int,int] = (-1, 20), weighting: str = "inv_k", include_did: bool = True, include_volume: bool = True) -> str`；与 `st_event_study`/`st_exit_study` 同构。成功返回严格 7 字段 `agent/as_of/universe/params/metrics/conclusion/risk`，`agent` 分别为 5 个工具名；失败返回 `{"error": "可读原因"}`，不抛异常；`weighting`/`include_did`/`include_volume` 参数校验与 ST 工具一致；`window` 在 ST 范围 [-60,60] 基础上额外支持 `lo>0`（如 `[1,+20]`，排除 T 日）。
- **默认结果与映射**：复用 `agents.analysis_agents._st_event_study_impl` 通用事件层/事件研究/DID/量能核心，默认 `window=(-1,20)`、`weighting="inv_k"` 时对应 `e_analysis/results/extra_results.json` 的 `metrics.<event_group>`：`att_car_m1_p20`（及 `_se/_t/_p`）、`did_coef/_se/_t/_p/_n_obs/_n_events/_n_controls/_n_stock_fe/_n_date_fe`、`n_events/n_controls/n_symbols/n_obs`、`log_vol_0_p20`/`log_turn_0_p20`（inv_k 别名；核心键仍保留 `log_vol_0_p20_inv_k`/`log_turn_0_p20_inv_k`）逐项误差 ≤1e-9；请求 `window=(0,5)/(0,20)/(1,20)` 时由核心按当前窗口重新计算（[1,+20] 支持见上）。`params` 额外含 `event_group/event_definition/event_time_definition/identification/matching_note` 与说明映射的 `metrics_key_note`；`conclusion`/`risk` 按事件组生成，不含 ST 戴帽/摘帽措辞。
- **示例**：`suspend_resume_study()` → `agent="suspend_resume_study"`，默认 `att_car_m1_p20=+0.0594422895`、`did_coef=+0.0022341786`、`log_vol_0_p20=0.3778638884`、`log_turn_0_p20=0.3693023224`；`limit_up_study(window=(0,5))` 会以 `att_car_0_p5` 重算 `[0,+5]`，`weighting="equal"` 与 `include_*` 开关行为同 ST。
- **风险边界**：匹配仅 4 特征 1:3 最近邻、无 PS/卡尺；默认 after max|SMD| 约 停牌 0.247、涨停 0.100、跌停 0.245、极端上涨 0.178、极端下跌 0.221；`limit_up/limit_down` 仅固定 seed 5,000 事件子样本（全量覆盖率 10.80%/25.33%）；T 日限价截断/极端事件定义内生、停牌原因不可观测/T-1 停牌等；只作事件研究/描述性，不能写成因果。完整风险写入每次返回的 `risk`。
- **输入/输出文件**：`e_analysis/data/extra_events_*`、`extra_matched_*`、`extra_summary.json` → `e_analysis/results/extra_results.json`、`extra_table.csv`、`extra_car_by_event.csv`、`extra_event_study_coefs.csv`、`extra_robustness.csv` → `e_analysis/reports/E_报告_补充事件.md`、`extra_robustness.md`、`extra_verification.md`；图 `e_analysis/figures/extra_att_windows.png`、`extra_event_study.png`。
- **验收**：t31 数据层 `e_analysis/scripts/verify_extra.py` **45 PASS / 0 FAIL**（`e_analysis/reports/extra_verification.md`）；t33 结果层 `agents/checks/verify_extra_results.py` **50 PASS / 0 FAIL**，验收报告见 `agents/checks/extra_event_verify.md`。t38 新增 5 个 @tool 后，registry=24、E 分析 Agent=7（不改变 C 的 3 个 Agent 显式 import 约定）。

### 3.7 `st_unlock_event`（可选，不纳入本轮）

- 设想：以限售股解禁日为事件，研究解禁前后收益/流动性；需要解禁日期、解禁股数/比例、公告日等。当前 `market.duckdb` **没有**这些字段/表，也没有公告文本；因此不在本轮实现，也不计入 M2 的 Agent 数。
- 若未来用户提供外部解禁数据：需要单独定义事件日、窗口、对照组和 PIT 规则，并对数据来源/状态（真实/缓存/模拟）标注；不能从行情字段推测解禁。

### 3.8 支撑工具

#### `validate_analysis_output`

- **签名（建议）**：`validate_analysis_output(payload: dict | str) -> str`
- **作用**：按课程契约检查一个分析 Agent（或手工构造）的 7 字段 JSON，返回 JSON 字符串。
- **返回**：

```json
{"tool":"validate_analysis_output","valid":true,"problems":[],"warnings":[],
 "required_keys":["agent","as_of","universe","params","metrics","conclusion","risk"],
 "n_metrics": 12, "n_universe": 1039}
```

- **校验规则**：
  - 必需键：`agent, as_of, universe, params, metrics, conclusion, risk`（缺少 → problems）；允许额外扩展字段但不要删必需键。
  - `agent`/`as_of`/`conclusion` 必须字符串；`params` 必须 dict；`risk` 必须非空 list（元素建议为 str；含非 str 元素给 warning/问题按团队约定）；
  - `universe` 必须 `list` 且**每个元素是 str**（比课程模板只检查 list 更严格；E 的 e_analysis/results/did_results.json 已修正为 1,039 个 symbol 的 list[str]）；
  - `metrics` 非空 dict；递归检查其中的数值不得为 NaN/inf（课程模板只查顶层；本工具建议递归）；bool 不当作数值；
  - `as_of` 建议 `YYYY-MM-DD`（不合法给 warning，不做强失败）；`agent` 建议非空。
- **失败**：输入不是 dict 也不是可解析 JSON → `{"error": "..."}`；契约不满足属于校验结果 `valid=false` + `problems`（不是 error）。
- **负责人/状态**：建议 verifier 实现/负责独立复核；**待实现**。
- **典型 query**：“检查 e_analysis/results/did_results.json 是否符合 7 字段契约，有没有 NaN/inf。” → `validate_analysis_output(payload)`。
- **说明**：与 notebook 的 `validate_analysis_output` 同源；如果直接复用课程函数（返回 tuple），对外工具仍包装为 JSON 字符串。当前 `e_analysis/results/did_results.json` 已通过该契约（7 字段、universe=list[str]、数值有限）。

#### `generate_report`

- **签名（建议）**：`generate_report(analyses: list[dict] | dict | str, data_status: dict | None = None, template: str = "auto", out_path: str | None = None) -> str`
- **作用**：**模板**报告生成（不是 LLM 报告）。从 7 字段 JSON 复制数字与结论，生成可复算的 Markdown/结构化报告；`template` ∈ {`auto`,`e`,`baseline`,`c`}；`out_path` 可选（相对 `Final_Project/`；默认不写文件，只返回 `report_md`）。
- **返回**：`{"tool":"generate_report","template":"auto","n_analyses":N,"report_md":"# ...","saved_to":null,"note":"模板报告；数字全部来自 analyses；未调用 LLM"}`；如写文件则 `saved_to` 给路径（建议 `agents/reports/`，自动创建目录）。
- **数字保真规则**：metrics 的数字按原始精度/统一格式（如百分比保留 2 位并同时注明小数）输出，**不重算、不四舍五入到无法回溯**；必须包含 `data_state`、`as_of`、`universe` 规模、`params`、`conclusion`、`risk`；不把 C 选题（`ma_backtest`/`ml_predict`）的指标写成 E 的指标；不把 511/355/923 等样本数写错。模板报告只负责复现分析 JSON；LLM 报告是另一条路径，必须同样通过数字校验。
- **失败**：输入解析失败/模板未知/写文件失败 → `{"error": "..."}`。
- **负责人/状态**：captain（可再指派，建议 verifier 校验内容）；**待实现**。
- **典型 query**：“把 st_event_study 和 baseline_market 的 JSON 生成模板报告。” → `generate_report([e_json, b_json], data_status=get_data_status(), template="e")`。

---

## 4. 工具契约（所有层共用）

### 4.1 `@tool` 与 docstring 课程格式

- 优先 `from langchain_core.tools import tool`；若当前环境没有 `langchain_core`，使用 `tool_runtime.py` 的**无操作兼容装饰器**（保留函数、`__name__`、`__doc__`、参数默认值，并登记 `TOOL_REGISTRY[name] = fn`），保证 `python agents/checks/selfcheck_data_tools.py` 可独立运行。
- 每个数据工具都必须严格采用课程格式：**一句话用途 + Args + Returns（JSON 字符串；失败 `{"error": "..."}`）**。示例（t7 实现时以此为准）：

```python
@tool
def detect_events(types: list[str] | str | None = None,
                  symbols: list[str] | str | None = None,
                  start: str | None = None,
                  end: str | None = None,
                  return_threshold: float = 0.15,
                  volume_window: int = 20,
                  volume_multiplier: float = 3.0,
                  volume_field: str = "volume",
                  max_rows: int = 200) -> str:
    """检测 ST 戴帽/摘帽、停牌、涨跌停、一字板、极端收益与放量事件。

    Args:
        types: 事件类型列表或逗号分隔字符串；省略=全部。可选 st_enter, st_exit,
            suspend_start, suspend_resume, limit_up, limit_down, one_price_limit,
            extreme_move, volume_spike。
        symbols: 1-50 个带交易所后缀的代码（如 "600000.SH"）；省略=全市场。
        start: 起始日期 YYYY-MM-DD（含）；省略=数据起点。
        end: 结束日期 YYYY-MM-DD（含）；省略=数据终点。
        return_threshold: extreme_move 的 |收益| 阈值（0.01-1.0），默认 0.15。
        volume_window: 放量基准的先前可交易日数（5-120），默认 20。
        volume_multiplier: 放量倍数阈值（1-20），默认 3.0。
        volume_field: 放量基准字段，volume 或 amount，默认 volume。
        max_rows: 返回 JSON 的最大行数（1-2000）；超过则截断并落 CSV。
    Returns:
        JSON 字符串。成功结构示例：
        {"tool":"detect_events","data_state":"真实","params":{...},
         "counts_by_type":{...},"rows":[...],"n_rows":200,
         "n_rows_total":1000,"truncated":true,
         "saved_to":"agents/cache/detect_events_9f3c2a10.csv","note":"..."}；
        失败返回 {"error":"可读中文原因"}。
    """
```

- 其余工具的 docstring 必须逐项包含上述 Args/Returns；参数名、类型、默认值、范围与 §2 保持一致；改签名要同步改本文件与 selfcheck。
- 工具的 `params` 回显**已校验后的值**（例如 symbols 去重排序、日期补全），便于复算与日志。

### 4.2 JSON 安全（NaN/inf 禁止）

- 所有返回值是 **JSON 字符串**，用 `json.dumps(..., ensure_ascii=False, allow_nan=False)` 生成；绝不能让 `NaN`/`Infinity` 出现在字符串里（标准 JSON 不合法）。
- 统一的 `json_safe(obj)`：`numpy.integer/floating/bool_` → Python int/float/bool；`date`/`datetime`/`pd.Timestamp` → `"YYYY-MM-DD"`（或 ISO 日期时间，但日期字段统一 `YYYY-MM-DD`）；`Decimal` → float/str（说明）；`NaN`/`NaT`/`inf`/`-inf` → `null`（数据行）或在校验层报错（分析 metrics）。
- **数据工具**：缺失值一律 `null`，不要用 0/空串替代；极端值保留（不擅自缩尾/截断）。
- **分析 Agent**：`metrics` 中的数值必须 finite；若计算失败（如无样本/奇异矩阵），应返回 `{"error": "..."}` 或（若仍要输出 JSON）不把 NaN/inf 塞进 metrics；`validate_analysis_output` 必须递归查数值有限性。
- 浮点精度：结果保留原始 double 精度；展示层再做格式化；如果为了可读性四舍五入，必须在 `note`/报告标注“仅显示四舍五入”，不要改变原始 JSON 指标的回溯能力。

### 4.3 只读、离线、缓存优先

- **数据库路径优先级**（`tool_runtime.resolve_db_path`）：环境变量 `MARKET_DB` > `Final_Project/database/market.duckdb` > 工作区根 `market.duckdb`；当前实际命中最后一项（项目 `database/` 下没有 `market.duckdb`）。
- 每次工具调用打开一个**短生命周期只读连接**（`duckdb.connect(path, read_only=True)`），用完关闭；不共享可写连接；不创建/修改表、索引、视图（临时内存视图也不落库）。
- **无联网**：数据工具与支撑工具不得调用网络；禁止在数据工具中 import/使用 `requests`、`urllib`、`httpx`、`baostock`、`akshare`、`tushare` 等；断网时所有数据工具应正常工作。
- **缓存优先**：本地 `market.duckdb` 即真实市场数据的缓存；工具不抓实时。大输出的派生结果落 `Final_Project/agents/cache/`（自动创建），只是**派生文件**，不是数据源；重跑同参数可覆盖/复用，不能重复追加。
- 若未来加入外部数据：“缓存优先，没有缓存才在线；都失败才用模拟并标注”——当前范围没有模拟兜底；DB 不存在时返回 `{"error": "找不到数据库..."}`，不伪造结果，不自动生成模拟数据。
- 不修改 `market.duckdb`、`e_analysis/`、`data_center/` 既有文件；本任务只写 `agents/` 下文件。

### 4.4 可复算与确定性

- 数据工具：给定 `tool + params + DB 快照`，`rows` 与计数必须唯一确定；排序规则固定（如 `symbol,date` 或 `date,symbol`）；并列（dist）按 symbol 升序；不使用未固定随机种子。`elapsed_ms` 等运行元数据可变化，但业务数字不可变化。
- 缓存文件名由标准化参数的短 SHA1 决定（如 `<tool>_<hash8>.csv`）；同参数重跑结果一致、不重复追加。
- 事件/特征口径只在本文件 §1.2 与对应工具条目定义一次；其他工具调用同一口径，不各写一套。
- 分析 Agent：`seed` 固定；时序切分固定；如指标依赖随机初始化，需固定种子并报告；输出路径与参数可回放。
- 验证：t7 的 `agents/checks/selfcheck_data_tools.py` 必须对关键数字做断言（见 §7.1）；t8 用独立 SQL/脚本复核，不信任自检本身。

### 4.5 大输出、截断与落 CSV

- 每个工具按 §2 的默认 `max_rows` 与允许范围控制 JSON；有明细行的工具统一：`n_rows` = 返回行数，`n_rows_total` = 完整结果行数，`truncated` = `n_rows_total > n_rows`。
- 当 `n_rows_total > max_rows`（或调用方显式要求）：
  1. JSON 只放前 `max_rows` 行；
  2. 完整结果写入 `Final_Project/agents/cache/<tool>_<params_hash8>.csv`（UTF-8、带表头、日期 `YYYY-MM-DD`、不写索引、按固定排序）；
  3. 返回 `saved_to: "agents/cache/..."`（**相对 `Final_Project/` 的 POSIX 路径**），`truncated: true`。
- 目录不存在时自动创建；相同参数的缓存文件可覆盖（内容一致，重复跑不重复追加）；不同参数不会误用。
- **硬上限**：`query_sql` 完整结果 >200,000 行直接报错让用户聚合；其他明细工具（极端/放量事件等）完整结果 >500,000 行也应报错或要求缩小范围，避免拖垮工作流/看板。`data_quality_report` 本身是聚合报告，示例数量由 `max_examples` 控制，不落完整明细。
- 不要把 `truncated=true` 的结果当完整数据画图；看板/工作流若需要完整数据，必须读 `saved_to`。
- 分析 Agent 的大数组（如逐日事件研究系数）不要塞进 7 字段的 `metrics`；写到 `agents/cache/` 或 e_analysis CSV，并在 `params` 中给路径（E 现有 `e_analysis/results/event_study_coefs.csv` 即示例）。

### 4.6 数据状态与来源标注

- 数据工具成功返回必带 `data_state` 与 `is_simulated`；当前所有数据工具为 `"真实"`、`false`（真实市场数据；本地缓存）。
- 若读取派生缓存文件（当前设计不自动读取），`data_state` 应为 `"缓存"` 并给出缓存路径；模拟数据（若有）= `"模拟"`，看板/报告必须显著标注，模拟结果不得写成真实市场结论。
- 报告/看板必须显示：`as_of`、数据区间、数据状态、来源 `market.duckdb`、是否含模拟；`e_analysis/reports/E_报告.md` 已按“真实市场数据，非模拟”标注，本清单不改变该口径。
- 数据上限：数据截止 2026-12-11；不把历史回测/事件研究说成实时预测；没有实时源、没有网络。

### 4.7 错误与参数校验约定

- 每个工具入口先校验参数（类型、范围、格式、枚举、日期顺序、字段白名单、`max_rows`）；错误消息中文、可读、指出参数与期望（例如 `{"error": "symbols 需要 6 位数字加 .SH/.SZ/.BJ 后缀，例如 600000.SH"}`）。
- 失败返回仅一个 JSON 对象，含 `error` 字符串；不抛裸异常、不返回 traceback/HTML；不要“静默修正”非法参数（例如把 `start>end` 自动交换、把未知字段默默忽略都不允许）。
- **空结果不是错误**：`rows=[]`、`n_rows=0`，并在 `note` 说明（如“该区间无交易日”“未找到该代码”“没有满足条件的事件”“区间内无数据”）。
- SQL 守卫失败、超时、结果过大、DB 不可读、JSON 序列化失败等运行错误同样转成 `{"error": "..."}`。
- 参数字符串大小写：代码后缀统一大写；日期严格 `YYYY-MM-DD`；行业名称精确匹配（大小写/空格不自动修）。

### 4.8 7 字段分析结果契约

```json
{
  "agent": "st_event_study",
  "as_of": "2026-12-11",
  "universe": ["000004.SZ", "..."],
  "params": {"window": [-1, 20], "weighting": "inv_k", "data_state": "真实"},
  "metrics": {"att_car_m1_p20": -0.236957695864, "se": 0.017152233681, "t": -13.814975954, "p": 9.15e-35},
  "conclusion": "在匹配样本内，ST 戴帽后 [-1,+20] 收益显著为负；不主张无条件因果。",
  "risk": ["平行趋势仅部分成立", "ST 非随机", "T-1 全停牌", "涨跌停/退市删失"]
}
```

- 必需键：`agent, as_of, universe, params, metrics, conclusion, risk`（不得删除；可加扩展字段，但 dashboard/workflow 只依赖这 7 个）。
- `agent`/`as_of`/`conclusion`：字符串（`as_of` 用 `YYYY-MM-DD`）；`params`：dict；`universe`：**`list[str]`**（真实标的代码；E 默认 1,039 个）；`metrics`：非空 dict，所有数值 finite（递归）；`risk`：非空 list（建议每个元素为一条可读中文风险）；`conclusion` 与 `metrics` 数值一致，不夸大。
- 分析 Agent 作为 `@tool` 对外时返回 **JSON 字符串**；内部函数可返回 dict。`validate_analysis_output` 接受 dict/JSON 字符串，返回校验结果。
- 当前基线：`e_analysis/results/did_results.json` 已满足 7 字段契约（`universe` 为 1,039 个 symbol 的 list；无 NaN/inf；`e_analysis/reports/verify_report.md` 记录修正与复核）；其余待实现 Agent 也必须通过同一校验。

### 4.9 运行库与内部复用接口（t7 约定）

- `agents/tool_runtime.py`（t7 新建）：
  - `resolve_db_path()`：按 §4.3 优先级解析；找不到/不可读时给清晰错误；
  - `get_connection()`：短生命周期只读连接；
  - `json_safe(...)`/`to_json(...)`：§4.2；
  - `save_cache(df_or_rows, tool, params)`：写 `agents/cache/<tool>_<hash8>.csv`，返回相对路径；
  - `@tool` 兼容装饰器与 `TOOL_REGISTRY`（名称→可调用函数）；`call_tool(name, **kwargs)` 可选。
- `agents/data_agent.py`：17 个公开 `@tool` + 内部数据读取函数（供后续分析 Agent 复用；不 import `e_analysis` 脚本、不修改 e_analysis 文件）：
  - `_load_prices_df(...)`、`_load_fundamentals_df(...)`、`_returns_df(...)`、`_events_df(...)`、`_feature_panel_df(...)` 等；内部函数同样只读、参数校验、日期/数值规范与公开工具一致。
  - 分析 Agent 若要读取事件/匹配样本，优先用 `data_agent` 的内部函数或 `load_panel`/`load_returns`，避免各自复制 SQL 造成口径漂移。
- `agents/__init__.py`：导出 `TOOL_REGISTRY`、数据工具（便于工作流/看板 import）。
- 工具不得 import `e_analysis` 目录下的脚本；分析 Agent 封装 `st_event_study` 时可评估是否调用 `e_analysis` 核心脚本（独立任务另行约定），但数据层保持解耦，t8 会检查 `data_agent` 不 import e_analysis。

---

## 5. 工具与 M1 / M2 验收对照表

> 说明：**数字对得上**以当前设计清单为准；状态列区分“设计已对齐”与“运行验收通过”。t7 已落地 17 个数据工具并通过 t8 独立验收（84/84）；分析 Agent 已封装 7 个 E 工具：`st_event_study`（戴帽）、`st_exit_study`（摘帽）与 5 个补充事件工具（`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`，见 §3.6.2）；`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现。`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）。

### 5.1 M1 数据验收

| 验收点 | 课程要求 | 本清单设计 / 数字 | 当前状态与证据 |
|---|---|---|---|
| 数据工具数量 | ≥5 个 | **17 个**：元数据 3（`get_data_status`、`get_trading_calendar`、`query_sql`）+ 读取 5（`load_prices`、`load_fundamentals`、`load_panel`、`load_returns`、`search_symbols`）+ 检测 4（`data_quality_report`、`detect_events`、`price_limits`、`asof_lookup`）+ 派生 3（`build_benchmark`、`describe_universe`、`build_st_events`）+ 可选 2（`get_forward_returns`、`get_event_features`） | 已实现（t7），t8 独立验收 84/84 通过 |
| 自写/实质改造 | ≥3 个；课程 loader 不算 | **17/17 自写**（全部走只读 DuckDB；不把课程 `findata_lib.py` 算作自写）；`build_st_events` 复用 t1 口径、`get_event_features` 复用 t2 口径，但不 import 既有脚本 | 已实现（t7），t8 独立验收 84/84 通过；口径参考 `e_analysis/scripts/build_events.py`、`e_analysis/scripts/psm_match.py` |
| 数据类别 | ≥2 类与选题直接相关 | **2 类原始数据**：`prices`（日频量价/交易状态/ST）+ `fundamentals`（估值/财务/市值/行业）；另有派生收益、事件、基准、特征、前瞻标签 | 已实现（t7），t8 独立验收 84/84 通过；数据库已具备 |
| DuckDB 表 | ≥2 张 | **3 张**：`prices`、`fundamentals` 各 **8,048,582** 行（主键 `(date,symbol)`）、`stock_names` **5,567** 行（主键 `symbol`）；重复主键 0 | 已核验；`get_data_status` 会报；t8 独立 SQL 验收通过（t36 更新表清单） |
| 去重 / 重复跑不重复 | 必须有 | 两表主键唯一；工具输出固定排序；缓存文件同参数覆盖不追加；`build_st_events` 默认与 `e_analysis/data/events.csv` 的 511 行/event_id 一致；`load_prices` 不重复拼接 | 已实现（t7）；selfcheck 通过；t8 独立重跑通过（84/84） |
| 参数校验 | 错参数有可读提示 | 每个工具入口校验：代码格式、日期格式/`start<=end`、字段白名单、枚举值、数值范围、`max_rows`；失败 `{"error":"..."}`；不静默修正 | 已实现（t7）；selfcheck 逐项注入错参通过；t8 84/84 |
| 空数据提示 | 空结果有说明 | 成功返回 `rows=[]`、`n_rows=0` + `note`（区间无交易日、无匹配代码、无事件等）；不是把空数组抛成异常 | 已实现（t7）；各工具空结果说明通过；t8 84/84 |
| 断网 / 缓存 | 断网能用缓存；网络失败处理 | 全部工具只读本地 `market.duckdb`；数据工具不 import/调用网络库；本地库即真实缓存；DB 缺失时 `{"error":...}`，当前**不做**模拟兜底（若未来做，必须标“模拟”） | 已实现（t7）；t8 已检查无网络 import/调用与只读（84/84） |
| SQL 可复核 | SQL 能复核 | 所有工具给 SQL 口径；`query_sql` 可独立复核；`build_st_events` 关键口径 **643→540→516→511**（默认）与 `e_analysis/data/events.csv` 一致；`detect_events` 的 `st_enter` 无筛选为 **643** 个转换（不等于 511）；`asof_lookup` EV0002 等可逐字段核对 | 已实现（t7）；t7 selfcheck + t8 独立 SQL 通过（84/84） |
| 性能 | 合理时间内可跑 | 目标：单标的典型调用 **<5 秒**；全市场聚合 **<30 秒**；使用 DuckDB 聚合/窗口，避免把 8,048,582 行整表读入 pandas | 已实现（t7）；t7 记录耗时、t8 计时通过（84/84） |
| 数据状态 | 标真实/缓存/模拟 | 所有成功返回含 `data_state="真实"`、`is_simulated=false`；报告/看板显示 `as_of=2026-12-11`、数据区间；E 现有报告标注“真实市场数据，非模拟” | 已实现（t7）；t8 84/84；E 报告现有口径 |

### 5.2 M2 分析验收

| 验收点 | 课程/题面要求 | 本清单设计 / 数字 | 当前状态与证据 |
|---|---|---|---|
| 分析 Agent 数量 | ≥3 个 | 已封装 7 个 E 分析 Agent：`st_event_study`（戴帽）、`st_exit_study`（摘帽）与 5 个补充事件工具（见 §3.6.2）；C 的 3 个 Agent 按 C README 显式 import，不自动注册；`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现 | 已封装 `@tool` 7 个（`st_event_study` t10，`st_exit_study` t17，5 个补充事件 t38）；`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）；`baseline_market`/`ma_backtest`/`ml_predict` 未实现 |
| 主选题 C | ≥2 个 | `ma_backtest` + `ml_predict` = **2** | 待实现（当前环境无 sklearn，`ml_predict` 需 numpy 或安装依赖） |
| 基线 | ≥1 个 | `baseline_market` = **1** | 待实现 |
| E 主选题（附加口径） | 若要求同一选题 ≥2，则需 ≥2 个 E Agent | **7 个 E Agent**：`st_event_study`（戴帽）+ `st_exit_study`（摘帽）+ 5 个补充事件工具（停牌复牌/涨停/跌停/极端上涨/极端下跌）；均复用事件研究核心 | **已满足 7 个 E Agent**：2 ST + 5 补充均已封装 `@tool`（t38，见 §3.6.2）；补充层只作事件研究/描述性 |
| 统一 7 字段 JSON | 所有分析 Agent | `agent, as_of, universe(list[str]), params, metrics, conclusion, risk`；`metrics` 无 NaN/inf；可扩展但不得删 7 字段 | 当前 `e_analysis/results/did_results.json` 已满足：7 键、`universe` 为 **1,039** 个 `list[str]`、数值有限；`e_analysis/reports/verify_report.md` 有检查记录。其余 Agent 待实现后用 `validate_analysis_output` 校验 |
| 关键数值可复算 | 固定输入结果对得上 | 默认 `st_event_study`：ATT CAR[−1,+20]=**−23.696%**（SE 1.715%、t=−13.81）；等权 −23.618%；DID **−1.207%/日**（t=−10.34）；pre CAR[−60,−11]=+3.610%（t=3.22）；n_events=355、n_controls=923、n_symbols=341 | 已有结果；`e_analysis/scripts/verify_did.py` **505/505** 通过，`e_analysis/reports/verify_report.md` 抽查 **12** 个报告数字一致；t10 封装已复现，t11 独立验收 54/54 通过；t12 修复 F1 文本 |
| 至少 2 张有分析意义的图 | ≥2 图 | 现有 `e_analysis/figures/parallel_trend.png`、`e_analysis/figures/placebo.png`；工作流/看板读取 | 已存在（E 部分）；其他 Agent 尚未产出图 |
| 结论与风险一致 | 不能夸大、不能 NaN | `st_event_study` 结论限定“匹配样本内”；risk 写明平行趋势仅部分成立、ST 非随机、T−1 全停牌、涨跌停/退市/行业口径等 | `e_analysis/reports/E_报告.md`/`e_analysis/results/did_results.json` 已有口径；其他 Agent 实现时同样要求 |
| 可选 `st_unlock_event` | 可加 | 当前库无解禁数据；不计入本轮 M2 数量 | 不实现（若外部数据接入，另立任务） |

**结论**：M1 设计（17 个数据工具、2 类原始数据、3 张表、自写/校验/空值/离线/可复核）与 M2 设计的数量**数字对得上**。数据工具已在 t7 实现并通过 t8 独立验收（84/84）；分析 Agent 已封装 7 个 E 工具：`st_event_study`、`st_exit_study` 与 5 个补充事件工具（见 §3.6.2）；`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现；C 的 3 个 Agent 按 C README 显式 import，不自动注册。当前已拿到的硬证据是 E 的底层结果与复核（`e_analysis/reports/E_报告.md`、`e_analysis/reports/verify_report.md`）、数据工具验收报告（`agents/checks/data_tools_verify.md`）以及分析 Agent 验收报告（`agents/checks/event_agent_verify.md`）。

---

## 6. 检测能力表

| 检测/能力 | 能发现什么 | 怎么解读 | 已知局限 | 误报/漏报边界 |
|---|---|---|---|---|
| **ST 戴帽** `detect_events(st_enter)` / `build_st_events` | `is_st` 的 false→true 转换；全库 raw **643** 个；按 `n_pre≥250/n_post≥60/事件日 tradable` 筛出 **511** 个 | 事件日 T 是“停牌后复牌且首次 ST 可交易日”；不是公告日；同一股票可多次戴帽；t1 的 **511** 必须用 `build_st_events` 得到 | 没有公告日/戴帽原因；数据从 2020 开始；首条记录为 ST 的 139 只股票不产生事件 | `detect_events` 不做 t1 筛选，`st_enter=643`；不要把它和 511 混用。首条记录被正确排除；多次戴帽会各计一次，不是误报。2026-09-08 后的事件可能因 `n_post<60` 不在 511 中；不能把“raw 643”当最终样本 |
| **ST 摘帽 / 再戴帽** `st_exit` | `is_st` true→false；可发现“戴帽—摘帽—再戴帽”的重复事件 | 每次 `st_enter` 单独计；摘帽事件可用来研究摘帽效应，但本 E 只研究戴帽 | 无摘帽原因；首条记录不判定 | 不要把摘帽当“数据修复”；同一股票连续 ST 状态的每一天不是新事件 |
| **停牌 / 复牌** `suspend_start` / `suspend_resume` | `tradable` true→false / false→true；连续停牌可跨多日 | 全部 511 个最终事件的 T−1 为 `tradable=false`、T 为 `tradable=true`，T 全部是 `suspend_resume`；其中 497 个事件的 T−1 是 `suspend_start`，14 个事件在 T−2 就已停牌；T−1 日收益按 0 是事件研究口径；停牌本身可能是信息/坏消息的一部分 | 无停牌原因；开盘/盘中临时停牌不体现在日频 `tradable`；停牌期间估值字段为空 | 连续停牌只有一个 start/resume；不要把连续停牌的每一天都当“新停牌”。T−1 全停牌是 E 的已知结构，不是数据错误；停牌导致的 0 收益会使 pre 期异常收益向 0 衰减 |
| **涨停 / 跌停** `limit_up`/`limit_down`、`price_limits`、`one_price_limit` | 用未复权 `close` 与按板块+ST+日期规则算出的涨跌停价比较；可识别触板和一字板 | 规则：主板 10%（ST 5%）；创业板 300/301/302、科创板 688/689 为 20%（ST 仍 20%）；北交所 .BJ 30%（当前库无数据）；创业板 2020-08-24 前 10%（ST 5%）；前收盘需按 `adj_factor` 还原除权影响 | 无 listing_date/公告；新股首日/前 5 日例外不能自动判定；规则日期以交易所规则为准；ST 状态当日切换；价格 2 位小数四舍五入 | 除权日若不还原前收盘会误判跌停/大涨；新股无涨跌幅限制/首日 44% 例外会误报或漏报；低流动性股票可能出现 `high=low` 但不在限价，需同时等于限价才算一字板；停牌日不判定；不要把创业板 ST 按 5% 处理。现库 `.BJ` 无数据，但工具格式允许 `.BJ` |
| **一字板** `one_price_limit` | `high==low==涨停价或跌停价`（且 `tradable=true`），方向 up/down | 典型的强一致预期/流动性缺失；常与涨跌停同现 | 不区分“自然一字”与“低流动性/停牌前后”；无盘口数据；新股窗口、ST 切换日 | 只查 `high==low` 会误报；不查 `close` 是否限价也会误报；停牌日排除；`one_price_limit` 可能由停牌复牌补涨/补跌造成，不是独立信息 |
| **极端收益** `extreme_move` | 可交易日 `adj_close` 收益绝对值 ≥ 阈值（默认 0.15） | `adj_close` 已复权，除权除息不会直接制造假极端；涨跌停、复牌、次新股、真实消息都会触发 | 阈值人为；高波动期/小盘股更易触发；没有新闻/公告对照 | 20% 涨停会被 0.15 阈值命中；复牌首日可能跳空；新股无涨跌幅限制；不能把 `extreme_move` 当数据错误；停牌日不判定（0 收益只在事件研究口径使用） |
| **放量** `volume_spike` | 可交易日 `volume`/`amount` 超过前 `window` 个**可交易日**均值 × 倍数（默认 20 日、3 倍） | 复牌首日、涨跌停日、指数调整/事件日容易放量；可作为关注度代理 | 无公告/新闻；基准窗口与阈值敏感；高换手小盘股；无逐笔/龙虎榜；amount 与 volume 口径不同 | 停牌日 excluded（0 不会拉低基准）；窗口不足 `max(5, ceil(window/2))` 个有效值时不判定；复牌跳空放量是真实现象；不要把放量直接等同于利好/利空 |
| **复权因子/除权跳变** `data_quality_report` + `price_limits` + `load_returns` | 检查 `adj_close==close*adj_factor`（当前最大误差 2.3e-13）；识别 `adj_factor` 变化的除权日；用还原前收盘避免误判 | 复权因子变化是除权除息的正常结果；`adj_close` 用于收益；未复权价用于涨跌停；前收盘还原公式 `prev_close*prev_factor/cur_factor` | 复权因子方法为数据提供方口径；不提供分红/送转明细；前后复权可能影响价格绝对值（本库只有前复权） | 直接用 `close` 算收益会在除权日出现 -50% 等假极端；用 adj_close 做涨跌停会算错限价；一致性 mismatch 才是硬错误；微小因子差异不能当除权误报 |
| **价格/成交/键质量** `data_quality_report` | 重复键、日历缺口、`high<low`、非正价、零量、停牌连续、复权一致性、财务字段缺失率 | 当前：重复 0、`high<low` 0、非正价 0、价格字段无 NULL、`zero_volume` 23,729 全与 `tradable=false` 对齐、PE/PB/PCF 空 23,729、市值空 25,299、行业空 0.56% | 缺口按全局日历与首末日期推断，数据起点/新股/退市边界需人工理解；“极端收益”非错误；停牌连续段可跨区间边界截断 | 零量若出现在可交易日需排查；停牌日估值空是系统性的，不是随机缺失；行业空不能当“其他”；`extreme_returns` 会被真实涨跌停触发；`overall_ok` 只对硬错误为 false |
| **前视风险** `asof_lookup` / `get_event_features` / `load_returns` / `get_forward_returns` | 默认 `strict_before=True` 的 as-of 取最近非空；事件特征只用 T−1 及之前；T−1 全停牌的 PE/PB 向前回溯；前瞻标签明确使用未来 | 事件日 T 当日数据不得进入 T−1 特征；`get_forward_returns` 是标签不是特征；`ml_predict` 必须 walk-forward；`query_sql` 用户自己写的 SQL 仍可能前视，需审查 | `asof_lookup(strict_before=False)` 或用户自己 `<=`/`ffill` 过 T 会前视；前瞻收益天然是未来；数据库无公告日，事件时点本身可能滞后 | 事件研究 T 日收益是处理效应而非特征；T−1 停牌估值缺失时若简单 `LAG(1)` 会把 511 个事件全变缺失；`get_event_features` 与 `asof_lookup` 不能混入 T 日；不要把 `get_forward_returns` 输出回灌到特征；快照行业不做历史回填 |
| **缺数据能力（必须承认）** | 当前库无北交所数据、无 ETF/指数、无公告日、无停牌原因、无解禁/上市日期；有 `stock_names`（当前证券简称，可名称检索）；分析可用的真实产物只覆盖 2020-01-02—2026-12-11 | 解禁事件、公告日事件等需外部数据；不能凭行情字段造出来 | 这些限制会限制 F/事件/ETF 类扩展；E 的识别也不能用公告日 | 不要把“行业显示名/首个观测日”当公告日/上市日；`search_symbols` 可名称检索但不含拼音/英文名；不要将 `st_unlock_event` 写成已有数据；如果未来加入模拟数据，必须标“模拟”，不能与真实结论混写 |

**一句话**：检测工具的职责不是“证明数据是对的”，而是把**可定义的错误、可解释的真实现象、和不可观测的边界**分开：硬错误（重复、缺口、high<low、非正价、复权不一致）用 `data_quality_report` 报警；真实但需解释的现象（停牌、涨跌停、一字板、极端收益、放量、ST 切换、除权）由 `detect_events`/`price_limits` 标出；无法从本库得知的原因（公告、停牌原因、解禁）明确写“不可观测”。

> **分析 Agent 状态（t11/t12/t17/t38）**：`st_event_study`（戴帽）已封装 `@tool`（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本；`st_exit_study`（摘帽）已封装（t17），t18 独立验收 PASS（92/92）；t38 已封装 5 个补充事件工具（`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`）；默认复现对应 `e_analysis/results/extra_results.json` 事件组；`baseline_market`、`ma_backtest`、`ml_predict` 仍待实现；`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）。本节检测能力仍对应 17 个数据工具，不改口径。

---

## 7. 排期与后续接口约定

### 7.1 t7（event-builder，已完成）：实现数据工具库

**状态：已完成（t7）；t8 独立验收 84/84 通过。**

**交付文件**（与 t7 任务一致；只写 `Final_Project/agents/` 下文件，不动 `market.duckdb`/`e_analysis`/`data_center`）：

| 文件 | 内容 |
|---|---|
| `agents/__init__.py` | 导出 `TOOL_REGISTRY`、17 个数据工具；可选导出运行时 helper |
| `agents/tool_runtime.py` | DB 路径优先级、只读连接、JSON 安全、numpy/日期转换、缓存 CSV、`@tool` 兼容装饰器/注册表、参数解析 helper |
| `agents/data_agent.py` | **17 个** `@tool` 数据工具（§2 全部）+ 内部 `_load_*_df`/`_events_df`/特征 helper；严格 docstring；入口校验；全部返回 JSON 字符串；不 import e_analysis、不联网 |
| `agents/checks/selfcheck_data_tools.py` | 逐工具调用 + 错参测试 + 空结果测试 + 关键数字断言 + 性能记录 + 幂等/缓存检查；输出 PASS/FAIL |
| `agents/cache/` | 大输出 CSV 自动创建/写入（同参数覆盖） |

**实现顺序（建议）**：

1. **运行时**：`resolve_db_path()`（`MARKET_DB` > `Final_Project/database/market.duckdb` > 工作区根 `market.duckdb`）、`get_connection()`（read_only）、`to_json/json_safe`、`save_cache`、`@tool` fallback、`TOOL_REGISTRY`；错误/空结果格式。
2. **元数据 + 读取**（8 个）：`get_data_status`、`get_trading_calendar`、`query_sql`（守卫/超时/截断）、`load_prices`、`load_fundamentals`、`load_panel`、`load_returns`、`search_symbols`。
3. **检测**（4 个）：`data_quality_report`、`price_limits`、`detect_events`、`asof_lookup`；`price_limits` 的板块/ST/除权还原规则先做单元验证，`detect_events` 复用同口径。
4. **派生 + 可选**（5 个）：`build_benchmark`、`describe_universe`、`build_st_events`、`get_forward_returns`、`get_event_features`。
5. **自检与性能**：跑 `agents/checks/selfcheck_data_tools.py`；确认重复调用、错参、空结果、只读、缓存、耗时；与 e_analysis 关键数字比对。

**t7 自检必须断言的关键数字/事实**（与 e_analysis 对齐）：

| 断言 | 期望 | 说明 |
|---|---|---|
| 两表行数 | 8,048,582 / 8,048,582 | 与 `get_data_status` |
| 日期范围/交易日/股票 | 2020-01-02 至 2026-12-11；1,683；5,455 | 与 `get_data_status` |
| 行业/缺失 | 85 类；缺失 0.56% | 取整口径说明 |
| `build_st_events()` | 643 → 540 → 516 → 511；最终 511 行与 `e_analysis/data/events.csv` 一致（event_id、symbol、event_date） | 默认参数；`require_tradable=False` → 516 |
| `detect_events(types="st_enter")` 无筛选 | 643 | 不要与 511 混淆 |
| 全部 511 事件 T−1/T | T−1 `tradable=false`（511/511）；T 为 `suspend_resume`（511/511）；T−1 为 `suspend_start` 的 497 个，14 个事件在 T−2 已停牌 | 抽 SQL/工具结果 |
| EV0002（300325.SZ，2021-02-02） | PE/PB 取 2021-01-29（pe=−2.888158、pb=2.562924）；市值取 2021-02-01（ln≈21.344178）；log_mktcap 与 t2 匹配 | `asof_lookup`/`get_event_features` |
| 价格规则样例 | 300325.SZ 2021-02-02 为创业板 ST（20%）：前收 1.85 → 跌停 1.48，收盘 1.48 → at_limit_down=true；open=low=1.48、high=1.58 → 非一字 | `price_limits`/`detect_events`；以真实行情为准 |
| `load_returns` | 停牌日 `ret=0`；事件 T−1 收益为 0（511/511） | 与 e_analysis 口径 |
| 数据质量 | 重复 0；`high<low` 0；非正价 0；`zero_volume` 23,729 与 `tradable=false` 一致；复权一致最大误差 ~2.3e-13 | 全期口径 |
| 只读/离线 | DB 文件 SHA256/mtime 在工具运行前后不变；运行时不发起网络请求；`data_agent` 不 import e_analysis | t7/t8 共同检查 |
| 重复调用 | 同参数结果一致；缓存文件不追加；`saved_to` 稳定 | 幂等 |
| 性能 | 单标的典型调用 <5s；全市场聚合 <30s | t7 记录耗时；t8 计时 |

**t7 禁止**：不修改 `market.duckdb`；不修改 `e_analysis/` 既有文件；不修改 `data_center/`；不引入联网依赖；不把全表 8,048,582 行整表读入 pandas 做聚合（用 DuckDB SQL 下推）；不静默插补/清洗异常；不把 `data_state` 写成模拟。

### 7.2 t8（verifier，独立验收，已完成）

**状态：已完成；独立验收 84 PASS / 0 FAIL（`agents/checks/data_tools_verify.md`）。**

- 依据 t8 任务：对 t6/t7 文件做**独立**验收；检查 17 个数据工具是否全部存在、docstring 课程格式、返回 str+JSON/失败 error；覆盖错参（无后缀/不存在代码/`start>end`/日期格式/未知字段/负数范围/query_sql DDL-DML/超大结果）；数值独立 SQL 复核（prices/fundamentals 各 8,048,582 行、日期区间、5,455 只股票、1,683 个交易日、643/540/516/511、事件对齐、停牌收益=0、复权、一字板、ST 5%/20% 规则、基准、价格、asof、特征）；性能、只读/离线/无 e_analysis import；产出 `agents/checks/data_tools_verify.md` + `agents/checks/verify_data_tools.py`。
- 本文件的 §2/§5/§6/§7.1 是 t7 的实现依据，也是 t8 的核对清单；t8 不修改数据工具（只报告问题），问题由 event-builder 修复。

**t9 收尾（event-builder）**：已修复 F1（`query_sql` 放行 `REPLACE()` 只读函数，仍拦截语句级 `REPLACE INTO`/以 `REPLACE` 开头的写语句）与 F2（`search_symbols` 示例统一为 `main_sh`/`main_sz` 等实现取值），并更新本文件状态；t8 的 `data_tools_verify.md` 保持不变。

### 7.3 后续任务（t7 之后，另行排期）

1. **分析 Agent @tool 封装**：
   - `st_event_study`（did-analyst）：**已完成（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本**。`agents/analysis_agents.py` 实现 `@tool st_event_study`，`agents/__init__.py` 导出并自动进入 `TOOL_REGISTRY`；只读复用 `e_analysis/scripts/did_estimate.py` 的核心计算，默认参数复现 §3.5 数字（误差 ≤1e-9），返回 7 字段 JSON；`agent="st_event_study"`（底层 `e_analysis/results/did_results.json` 的 `did-analyst` 通过 `params.agent_note` 说明映射）；`universe` 用 matched unique symbols 1,039 个 `list[str]`；`window=(0,10)`、`(-5,20)` 等新参数重新计算（含 `did_window` 规则与量能窗口），错误输入返回 `{"error": ...}`；自检 `agents/checks/selfcheck_e_agent.py` **9/9 PASS**（冷启动约 6–7s、热调用约 1.3–1.4s；仅只读、未改 e_analysis/DB）；t11 独立验收 **PASS（54/54）**，报告见 `agents/checks/event_agent_verify.md`。t12 修复 F1：risk/conclusion 文本只引用本次 `metrics` 或标注“默认匹配样本事实”，不再硬编码 strict 1:3 等未计算数字；稳健性指向 `e_analysis/reports/robustness.md`；`selfcheck_e_agent.py` 9/9 PASS。详见 §3.5 “t10 封装实现与自检结果”；`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）。
   - `st_exit_study`（did-analyst，摘帽第二 E Agent）：**已完成（t17）**。`agents/analysis_agents.py` 实现 `@tool st_exit_study`，`agents/__init__.py` 导出并进入 `TOOL_REGISTRY`；复用 `compute_event_study_metrics` 与 `did_estimate` 核心，默认参数复现 t16 `e_analysis/results/exit_results.json` 全部 116 个指标（误差 ≤1e-9，universe 为 `e_analysis/data/matched_exit.csv` 的 690 个 `list[str]`）；`agent="st_exit_study"`；risk/conclusion 按 t16 六点保留意见与分层结论动态生成；自检 `agents/checks/selfcheck_exit_agent.py` **9/9 PASS**（默认/equal/自定义窗口/include 标志/错误/确定性/只读/旧工具回归）；t18 独立验收 PASS（92/92）。详见 §3.6。
   - `baseline_market`/`ma_backtest`/`ml_predict`（captain 指派）：实现并各返回 7 字段 JSON；`ml_predict` 注意环境缺 sklearn；`ma_backtest` 不要用不存在的 ETF。
   - E 主选题已有 7 个 E Agent（`st_event_study` 戴帽、`st_exit_study` 摘帽 + 5 个补充事件工具）；如 captain 仍希望增加 `st_psm_match`/`st_did`，另行排期，不计入当前完成数。
2. **支撑工具**：`validate_analysis_output`、`generate_report`（建议 verifier 负责校验侧，captain 协调）；可放在 `agents/support_tools.py` 或 `agents/report_tools.py`（具体文件名后续定；本文件只约定接口）。
3. **工作流（M5）**：至少 3 个节点、至少 1 个条件分支、失败处理/日志、人工确认可简化；数据工具→分析 Agent→校验→报告/看板；错误分支不编造数据；模式/数据状态在日志里标识。
4. **看板（M4）**：见 §7.5；输入/选择、≥2 图、≥3 KPI、报告、日志、加载/错误状态、≥2 个交互。
5. **评估（M6）**：≥8 条用例；≥3 项指标（建议含数值核验）；`eval/eval_report.md`；把工具/Agent 错误与修复写进去。

### 7.4 工作流接口约定

- **共享状态**沿用课程 `AgentState`：`query / topic / instruments / start / end / data_info / analysis / report / log`（可扩展）。E 的 `topic` 可为 `"E"`；`instruments` 为事件/标的；`data_info` 至少含 `data_state, as_of, n_rows, date_range, source`。
- **工具注册与调用**：`TOOL_REGISTRY` 名称 → 可调用函数；`@tool` 或兼容装饰器不改函数名/签名；工作流按名称 + JSON 参数调用；返回字符串 → `json.loads`；含 `error` 的返回作为失败节点，写入 `log`，停止并向用户显示可读错误；不得绕过工具直接抓网络/编造。
- **建议节点顺序**（E 选题）：

```text
node_data:     get_data_status + build_st_events (+ 可选 data_quality_report / detect_events(st_enter))
               → data_info: 真实；as_of=2026-12-11；event counts 643/540/516/511；rows/缓存路径
node_features: get_event_features（或 asof_lookup）对事件取 T−1 特征；可选 get_forward_returns 只作评估
node_analysis: st_event_study（默认读 e_analysis/data/events.csv + e_analysis/data/matched.csv；或使用上面的事件表）
               可选并行 baseline_market（通用基线）/ ma_backtest / ml_predict（C 选题）
node_validate: validate_analysis_output（7 字段、universe list[str]、metrics finite、risk 非空）
node_report:   generate_report（模板）或 LLM 报告（无 Key 走模板）；数字必须来自 analysis JSON
node_dash:     读取 KPI/图表 CSV / 报告，展示 data_state、as_of、来源、加载/错误状态
```

- **E 的固定复现输入**（用于 M2 复算）：`e_analysis/data/events.csv`（511）、`e_analysis/data/matched.csv`（1278 行 = 355+923）、`e_analysis/data/events_summary.json`、`e_analysis/data/psm_summary.json`、`e_analysis/results/did_results.json`、`e_analysis/results/did_results_table.csv`、`e_analysis/results/car_by_event.csv`、`e_analysis/results/event_study_coefs.csv`、`e_analysis/results/robustness.csv`、`e_analysis/results/placebo_series.csv`、`e_analysis/reports/E_报告.md`。
- **错误/分支**：空结果 → 显示 note，不进入分析；`{"error"}` → 记录日志、停止、给出修复提示；缺少可用数据/未来行不足 → 继续但标注 `valid=false`/warning；`universe` 为空、metrics 非有限、risk 空 → `validate_analysis_output` 失败，禁止出报告/看板 KPI。
- **缓存与产物**：数据工具大输出在 `agents/cache/`；工作流不得覆盖 `e_analysis` 的既有分析文件；新的运行结果写到新的 `agents/cache/` 或 `agents/runs/`（后续约定），报告写 `agents/reports/`；每个节点在 `log` 记录工具名、参数摘要、耗时、行数、`data_state`、是否 truncated/saved_to。
- **无网络/无 Key**：数据工具离线；LLM 报告无 Key 时用 `generate_report` 模板；不得把模板报告说成 LLM 报告；模拟/缓存状态必须标识。
- **人工确认**：若工作流包含“重新生成事件/重跑 PSM”等改动分析口径的步骤，建议人工确认（可简化）；只是查询/复核数据工具可自动。 

### 7.5 看板接口约定（M4，后续实现）

当前已有 E 的静态结果可先作为看板数据源（不要求 t7 做前端；这里只约定接口）：

- **KPI 卡片（至少 3 个，建议展示）**：
  - 原始 ST 戴帽转换 **643**；t1 事件样本 **511**；PSM eligible **489**；匹配事件 **355**；对照行 **923**；严格 1:3 **268**；匹配比 **2.600**；max \|SMD\| before/after **1.074 / 0.083**；
  - 主 ATT CAR[−1,+20] **−23.70%**（t=−13.81）；DID **−1.207%/日**（t=−10.34）；pre CAR[−60,−11] **+3.610%**（t=3.22）；事件前趋势联合 Wald p=0.0079（**平行趋势仅部分成立** 标签）。
  - 每个 KPI 标注 `as_of=2026-12-11`、`data_state=真实`、来源文件；不要把 raw 643 写成最终样本 511。
- **图（至少 2 张）**：`e_analysis/results/event_study_coefs.csv`（5 specs × 121 个 rel_day；事件研究系数/CI）、`e_analysis/figures/parallel_trend.png`、`e_analysis/results/placebo_series.csv` / `e_analysis/figures/placebo.png`、`e_analysis/results/robustness.csv`（66 行，替代匹配/窗口/安慰剂/趋势调整）；如需新增图，从这些 CSV/工具结果读取，不重造数字。
- **表**：`e_analysis/data/events.csv`（511）、`e_analysis/data/matched.csv`（1278 行：355 treated + 923 controls；列 `event_id, match_id, event_date, year, industry, treated_symbol, symbol, is_treated, match_rank, control_symbol, ps, ps_logit, ps_distance, log_mktcap, pe_ttm, pb_mrq, ret_60, vol_60, turnover_20, turnover_valid_days, n_pre, n_controls_in_set`）、`e_analysis/data/balance.csv`（6 个协变量，含 SMD before/after）、`e_analysis/data/unmatched.csv`（156 = 6+16+134）、`e_analysis/results/did_results_table.csv`（42 行）、`e_analysis/results/robustness.csv`（66 行）；列名不得擅自改名；事件数口径与 §0.2 一致。
- **交互（≥2 个，后续）**：例如“指标/窗口选择（主 ATT / 严格 1:3 / 替代窗口）”“事件年份或行业筛选”“是否显示部分匹配 vs 仅严格 1:3”“查看事件级 CAR/匹配对照明细”“查看数据状态/失败说明”。筛选只影响展示，不改变底层 JSON 的数字口径；显示样本量时说明筛选后 n。
- **加载/错误/空输入**：数据工具返回 `error`/空结果时看板显示错误/空状态与 `note`，不要显示过期 KPI 为当前结论；显示 `data_state` 徽标（真实/缓存/模拟，若有模拟必须醒目）；显示数据区间与 as_of；LLM/模板报告标签区分。
- **数据刷新**：看板/工作流若重算，必须重新取 `get_data_status` 并更新 `as_of`；数据截止日 2026-12-11；不得用未来/外部数据静默替换；不修改 `market.duckdb`/`e_analysis` 既有文件。

### 7.6 待决问题与风险清单

| 待决/风险 | 影响 | 建议/负责 |
|---|---|---|
| M2 中“≥2 主选题 C”与 E 选题的关系 | 按题面 C 主选题 `ma_backtest`+`ml_predict`=2 已满足；E 主选题现有 `st_event_study`（戴帽）+ `st_exit_study`（摘帽）=2 个，满足 E≥2 的附加口径 | `st_event_study`（t10；t11 验收 54/54；t12 修复 F1）与 `st_exit_study`（t17；默认复现 t16 `e_analysis/results/exit_results.json`；t18 独立验收 PASS（92/92））均已封装；如需要可再加 `st_psm_match`/`st_did` |
| 分析 Agent 封装/实现状态 | 已封装 `@tool` 7 个 E 工具：`st_event_study`、`st_exit_study` 与 5 个补充事件工具；`baseline_market`/`ma_backtest`/`ml_predict` 未实现；`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent） | C 的 3 个 Agent 仍需显式 import；captain 指派剩余 C/基线 Agent；不要把未实现 Agent 写成已完成 |
| 当前环境缺 sklearn/scipy/statsmodels | `ml_predict` 不能依赖这些库（除非安装） | 用 numpy 实现 logistic/AUC，或明确安装步骤；`tool_runtime` 不依赖它们 |
| 无北交所/无 ETF/无公告日/无解禁/无上市日期 | 解禁事件、公告日事件、ETF 回测不可做；新股涨跌幅例外只能人工 | 有 `stock_names`（当前简称，名称检索可用；无拼音/英文名）；不承诺其余能力；t36 已按新库更新；需要时另接数据并标注来源/状态 |
| 行业 0.56% 缺失、匹配样本只覆盖 52 个行业 | 全市场行业分布/同行业匹配受影响 | 行业缺失单列“未分类”；E 报告已说明；不要用最新行业回填历史 |
| 数据末尾 2026-12-11；事件样本止于 2026-09-08 | 2026-09-08 后戴帽事件不满足 `n_post≥60` 不在 511；H1 2026 数据完整 | 任何看板/报告标 `as_of`；不要声称“包含所有最新 ST 事件” |
| T−1 全停牌、ST 非随机、平行趋势仅部分成立 | 因果解释受限；ATT 是匹配样本内估计 | E 报告已限定口径；工具/看板必须保留风险标签；不要写成无条件因果 |
| 对照跨事件复用、事件在 130 个交易日聚集 | 标准误需按 treated symbol 聚类；对照不是独立样本 | 沿用 `e_analysis/scripts/did_estimate.py` 的聚类口径；看板显示 n_symbols=341、n_events=355、n_controls=923；不要按 1,278 行当独立观测 |
| `e_analysis/results/did_results.json` 与 `st_event_study` 的 `agent` 名称 | 原 JSON 的 `agent="did-analyst"`；新 Agent 名为 `st_event_study` | 已封装（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本；映射通过 `params.agent_note` 说明并保留可追溯的源文件/参数；未改 e_analysis 原文件 |
| 工具输出示例数字 | 文档中的 JSON 示例除明确标注“已核验”的外均为结构示意 | t7 selfcheck/t8 以实际数据库与 SQL 断言；报告不得引用“示意数字”作为结果 |

---

**本文件清单数**：数据工具 **17 个**（3 元数据 + 5 读取 + 4 检测 + 3 派生 + 2 可选）；分析 Agent 已封装 **7 个 E 工具**（`st_event_study` 戴帽、`st_exit_study` 摘帽 + 5 个补充事件工具，见 §3.6.2）；另有待实现候选 `baseline_market`、`ma_backtest`、`ml_predict`，以及不纳入本轮的 `st_unlock_event`；支撑工具 **2 个**（`validate_analysis_output`、`generate_report`）。所有数据工具当前状态为**已实现（t7），t8 独立验收 84/84 通过**；C 的 3 个 Agent 仍需显式 import，不自动注册；`TOOL_REGISTRY` 当前 24 项（17 数据工具 + 7 分析 Agent）。

