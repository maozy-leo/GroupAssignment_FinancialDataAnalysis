# 数据工具库独立验收报告（t8 / verifier）

**验收对象**：`Final_Project/agents/data_agent.py`（t7 的 17 个 `@tool` 数据工具）及 `tool_runtime.py`、`selfcheck_data_tools.py` 的契约与实现  
**依据**：`agents/TOOLS.md`（t6）§2、§4、§5.1、§7.1–7.2；t8 任务书  
**环境**：Python 3.11.9 / duckdb 2.0.1 / pandas 3.1.2 / numpy 2.4.6；`market.duckdb` 只读（1,329,082,368 字节，2020-01-02—2026-12-11；8,048,582 行×2 表；5,455 只股票；1,683 个交易日）  
**独立复核脚本**：`agents/verify_data_tools.py`（不复用 data_agent 的内部 SQL 做数值期望值；用独立 SQL/pandas 从数据库重算；通过 `TOOL_REGISTRY` 调用工具）  
**总体判定**：**PASS — 通过验收**。独立脚本 **84 PASS / 0 FAIL / 84 checks**；t7 selfcheck 连续两次均 **24 PASS / 0 FAIL**（忽略耗时后逐行一致）；未发现阻塞性问题。发现 1 项低严重度功能限制（`query_sql` 误拦 `REPLACE()` 函数）与 1 项低严重度文档字段名不一致；另有 1 项任务书口径需说明（“不存在的代码/空区间”按 TOOLS 是成功空结果而非 error）。具体见第 2 节。

---

## 1. 逐项结果

### 1) 契约：**PASS**

| 检查 | 结果 | 证据 |
|---|---|---|
| TOOLS.md §2.0 列出的 17 个数据工具都在 `data_agent.py` 中存在 | PASS | 从 TOOLS.md 2.0 表解析出 17 个名称；均可在模块 `FunctionDef` 中找到 |
| 每个数据工具都带 `@tool` 装饰器 | PASS | AST 检查 17/17 的 decorator 含 `tool` |
| 全部工具可通过 `TOOL_REGISTRY` 与模块属性访问 | PASS | 17/17 可调用；`TOOL_REGISTRY` 恰为这 17 个（无多无缺） |
| 工具数 ≥12 | PASS | 17 个 |
| docstring 符合“一句话 + Args + Returns（JSON 字符串/失败 `{"error": "..."}`）” | PASS | 17/17：首行以句号结尾；含 `Args:`、`Returns:`、`JSON`、`{"error"` |
| `tool_runtime.call_tool` 能按名称分派 | PASS | `call_tool("get_data_status")` 返回合法 JSON 字符串 |

工具清单（与 TOOLS.md 一致）：`get_data_status`, `get_trading_calendar`, `query_sql`, `load_prices`, `load_fundamentals`, `load_panel`, `load_returns`, `search_symbols`, `data_quality_report`, `detect_events`, `price_limits`, `asof_lookup`, `build_benchmark`, `describe_universe`, `build_st_events`, `get_forward_returns`, `get_event_features`。

说明：当前环境无 `langchain_core`，`tool_runtime.tool` 的兼容装饰器生效，`TOOL_REGISTRY[name]` 保存原函数；上述“可访问”检查同时验证了模块属性与 registry。LangChain 实际安装时的对象形态未在本环境验证（见第 3 节边界）。

### 2) 返回形式与错误处理：**PASS**

**17 个工具典型调用**均返回 `str`，且 `json.loads(..., parse_constant=raise)` 成功（无 `NaN`/`Infinity` 数值常量），顶层为对象，无 `error` 字段；`data_state="真实"`、`is_simulated=false` 全部存在且正确。每个工具的典型调用耗时见第 5 节。

**非法输入/只读守卫：37 个用例全部返回 `{"error": "..."}` 字符串，未抛异常**：

| 类别 | 用例数 | 代表用例 | 结果 |
|---|---:|---|---|
| 代码格式（无后缀） | 2 | `load_prices(symbols="300325")`、`load_returns(symbols="300325")` | PASS |
| 日期格式/顺序 | 5 | `start>end`、`2021/01/01`、`2021-13-01`、`20210101` | PASS |
| 未知字段/越界参数 | 12 | `fields=["nope"]`、`limit_pct=2`、`types=["nope"]`、`min_pre=-1`、`horizons=[0]`、`table="nope"`、`keyword="茅台"`、`load_panel` 无 symbols 超过 5 天等 | PASS |
| `query_sql` DDL/DML/写守卫 | 12 | DROP、DELETE、INSERT、UPDATE、CREATE、ALTER、COPY、ATTACH、PRAGMA、SET、WITH…INSERT、多语句 `SELECT 1; SELECT 2` | PASS |
| `query_sql` 坏 SQL/坏参数 | 6 | 不存在的表、语法错误、空 SQL、`max_rows=0/1001`、`timeout_seconds=0` | PASS |

- `query_sql` 的合法只读路径也通过：`SELECT`、`WITH ... SELECT`、SQL 注释中的 `DROP`、字符串字面量中的 `DROP`、结尾分号；同名结果列自动改为 `a`、`a_2`。
- 硬上限：`SELECT * FROM prices`（8,048,582 行）返回 error“查询结果超过 200000 行…”而非截断；符合 TOOLS §4.5。
- 截断/落 CSV：`load_prices(600000.SH, 2020-01-02..2026-12-11, max_rows=3)` → `truncated=true`、`n_rows=3`、`n_rows_total=1683`、`saved_to="agents/cache/load_prices_0109c4ff.csv"`，读取该 CSV 为 1,683 行；仅生成 1 个缓存文件（验证结束已清理）。
- 所有成功返回的业务数字未出现 `NaN`/`Infinity`；注：`rows_df()` 在本地 pandas 中会把 JSON `null` 显示为 NaN，复核脚本对 JSON 原始值单独检查（如 `ret=null`、停牌日 PE/PB `null`）。

**“不存在的代码/空区间”的口径说明**：t8 任务书把“不存在的代码、空区间”列在失败路径中；但 TOOLS §4.7 明确规定“空结果不是错误：rows=[]、n_rows=0，并在 note 说明”。实测 8 个此类用例（`load_prices`/`load_returns` 不存在代码、2035 日期区间、`get_trading_calendar` 2035、`asof_lookup` 无历史、`detect_events` 2035、`query_sql` 2035、`search_symbols` 无匹配）均返回**成功空结果**（`rows=[]`/`null` + note），不抛异常，`n_rows=0`；符合 TOOLS 契约。若 captain 希望“不存在的代码”也返回 error，属于契约变更，需同步修改 TOOLS 与实现，不是当前实现的违规。

**低严重度发现（非阻塞）**：`query_sql` 的关键字守卫会误拦只读函数 `REPLACE()`：

```sql
SELECT REPLACE('abc','a','x') AS s
-- -> {"error": "只读查询不允许使用关键字 REPLACE"}
```

`_FORBIDDEN_SQL` 在整条去掉字符串/注释后的 SQL 上匹配 `REPLACE`，无法区分 `REPLACE()` 函数与 `REPLACE INTO` 写语句。见第 2 节 F1。

### 3) 数值复核：**PASS**

所有期望值由复核脚本用独立 SQL/pandas 从 `market.duckdb` 重算（未调用 data_agent 内部 SQL 函数）；工具值通过 `TOOL_REGISTRY` 调用得到。

#### 3.1 `get_data_status`

| 项目 | 独立 SQL 重算 | 工具返回 | 一致 |
|---|---:|---:|---|
| prices / fundamentals 行数 | 8,048,582 / 8,048,582 | 8,048,582 / 8,048,582 | 是 |
| 日期范围 | 2020-01-02—2026-12-11 | 同 | 是 |
| 交易日数 / 股票数 | 1,683 / 5,455 | 同 | 是 |
| 行业数 / 行业缺失率 | 85 / 0.56% | 85 / 0.56% | 是 |
| 交易所股票数 SH/SZ/BJ | 2,414 / 3,041 / 0 | 同 | 是 |
| ST 行数 / ST 股票数 / 不可交易行数 | 280,058 / 704 / 23,729 | 同 | 是 |
| `has_stock_names` | 实际表只有 prices/fundamentals → false | false | 是 |

#### 3.2 `build_st_events`（含 `events.csv` 逐行比对）

| 项目 | 独立 SQL | 工具 | 一致 |
|---|---:|---:|---|
| raw → pre≥250 → post≥60 → 事件日 tradable | 643 → 540 → 516 → 511 | 同（counts 各字段一致） | 是 |
| 最终行数 | 511 | 511（`n_rows_total=511`，`truncated=false`） | 是 |
| 与 `e_analysis/events.csv` 的 8 列逐行比对 | 511 行 | 511 行；event_id/symbol/event_date/year/industry/n_pre/n_post/tradable **0 差异** | 是 |
| `require_tradable=False` | final=516，`event_day_tradable=511` | 同 | 是 |
| `min_pre=0, min_post=0, require_tradable=False` | final=raw=643 | 同 | 是 |

`events.csv` 的 511 行、与工具输出按 `event_id` 1:1 匹配，无缺无多。

#### 3.3 `detect_events`（ST 戴帽与 events.csv 的关系）

| 项目 | 独立 SQL | 工具 | 一致 |
|---|---:|---:|---|
| `types=["st_enter"]` 全库（`max_rows=1000`） | 643 个原始 false→true（首条记录不计） | 643；`counts_by_type={"st_enter":643}`；`n_rows_total=643` | 是 |
| 对 detect_events 的 643 个原始事件加 t1 筛选（n_pre≥250、n_post≥60、事件日 tradable） | 511 个，集合等于 `events.csv` 的 511 个 | 同（511；集合完全一致） | 是 |

**口径**：按 TOOLS §2.3.2/§5.1，`detect_events(st_enter)` 是**不做 t1 筛选的 643 个原始转换**，不能与 `events.csv` 的 511 直接相等；511 要用 `build_st_events` 或自行加筛选。复核验证了“643 − 筛选 = 511 = events.csv 集合”，未发现错配。若任务书要求 detect_events 直接返回 511，需明确改为带筛选的接口；当前实现按 TOOLS 设计。

#### 3.4 `load_returns`（2 个标的 × 2 个日期窗口）

标的：`002310.SZ`、`600000.SH`；窗口：`2021-01-25..2021-02-10`、`2024-07-15..2024-07-24`。独立计算：全历史 `LAG(adj_close)` 后截窗；`ret=adj_close/prev_adj_close−1`（tradable=false 记 0；首条为 null）。

| 检查 | 结果 |
|---|---|
| 两个窗口、两个标的的日期/adj_close/prev_adj_close/ret/tradable/is_st 与独立 SQL | **逐行一致**（0 差异） |
| 600000.SH 除权日 2024-07-18：工具 ret = **+0.00573345**；同窗口 close 口径为 **−0.02986726** | 工具采用 adj_close（复权）收益，**不使用未复权 close** |
| 300325.SZ 2021-02-01 停牌行 | `ret=0.0`；2021-02-02（ST 首日）ret = **−0.2**（1.48/1.85−1） |
| 首条观测（000001.SZ 2020-01-02） | 原始 JSON 中 `ret=null`（pandas 显示为 NaN 不代表 JSON 有 NaN） |
| `return_type="log"`（600000.SH 2024 窗口） | 与 `LN(adj_close/prev_adj_close)` 逐行一致 |

#### 3.5 `price_limits`（2 个标的 × 2 个日期窗口 + 规则样例）

核心：`002310.SZ`、`600000.SH` 分别对 `2021-01-25..2021-02-10` 与 `2024-04-22..2024-05-10`。额外验证：`300325.SZ`（创业板 ST 20%）、`688496.SH`（科创板 ST 20%）、`000564.SZ`/`002021.SZ`（一字涨/跌停）、`600000.SH` 2024-07-15..24（除权除息前收盘还原）。

独立 SQL 按 TOOLS 规则重算：`prev_close_adj = prev_close × prev_factor / adj_factor`；`limit_up/down = ROUND(prev_close_adj × (1±pct), 2)`；pct 为主板 10%（ST 5%）、创业板/科创板 20%（ST 仍 20%）、创业板 2020-08-24 前 10%/ST 5%；`at_limit` 用 close 与限价容差 0.005；`one_price` 要求 high=low 且等于限价（容差 0.005）。

| 检查 | 独立结果 | 工具 | 一致 |
|---|---|---|---|
| 6 个窗口、全部行（board/is_st/prev_date/prev_close/prev_factor/factor/prev_close_adj/limit_pct/limit_up/limit_down/at_limit/one_price） | 逐行计算 | 逐行一致 | 是 |
| 300325.SZ 2021-02-02 | chinext，ST，prev_close=1.85，20%，limit_down=1.48，at_limit_down=true，one_price_limit_down=false（high=1.58） | 同 | 是 |
| 002310.SZ 2024-04-30 | main_sz，ST，5%，prev_close=0.89，limit_down=0.85，at_limit_down=true，one_price_limit_down=true | 同 | 是 |
| 688496.SH 2026-04-30 | star，ST，20%，at_limit_down=true | 同 | 是 |
| 000564.SZ 2024-01-03 | main_sz，ST，5%，limit_up=1.50，one_price_limit_up=true | 同 | 是 |
| 002021.SZ 2024-01-03 | main_sz，ST，5%，limit_down=2.40，one_price_limit_down=true | 同 | 是 |
| 600000.SH 2024-07-18（除权） | prev_close_adj=9.04×0.893976/0.926782=**8.72000431600959**，非 ST、10% | 同 | 是 |

另：`detect_events` 的 limit_up/limit_down（300325+002310，2021-01-01..2024-12-31）共 84 个事件，与独立限价表逐项一致；one_price_limit（000564/002021/002310，2024）共 31 个事件，与独立计算集合完全一致。

#### 3.6 `build_benchmark`（2 个标的 × 2 个日期窗口 × equal/mcap）

标的 `002310.SZ` + `600000.SH`；窗口 `2021-01-25..2021-02-10`、`2024-07-15..2024-07-24`；方法 `equal` 与 `mcap`。独立计算：全历史 `LAG(adj_close)`、`LAG(total_market_cap)`；每日排除停牌、前收无效、价格非正；equal 用 1、mcap 用 t−1 `total_market_cap` 加权；日期取全市场交易日；`index_level` 含首日收益；`ann_vol` 用有效日收益样本标准差 ×√252。

| 检查 | 结果 |
|---|---|
| 4 个组合的每日 `ret`、`n_constituents`、`index_level` | 逐日一致（0 差异） |
| `summary.cum_return / ann_vol / max_drawdown / n_days` | 全部一致 |
| 市值加权权重（t−1 总市值）抽查：2021-01-25 首日 mcap 收益 | 工具 = 独立 = −0.008328627698682707 |
| 窗口行数与全市场日期对齐（无有效成分日 n=0） | 一致 |

#### 3.7 其余工具（同批独立复核，均通过）

| 工具 | 复核内容 | 结果 |
|---|---|---|
| `asof_lookup` | 300325.SZ、002310.SZ as_of 2021-02-02（严格早于）：逐字段取最近非 null；PE/PB 来源 2021-01-29、总市值/行业 2021-02-01；`strict_before=False` 取到 2021-02-02（PE −2.310526、PB 2.050339、市值 1,488,499,765.8）；`max_staleness_days=2` 使 PE/PB 为 null、市值保留（1,860,624,707.25），stale_fields 正确；`table="prices"` 取到 adj_close=1.85、tradable=false、is_st=false | PASS |
| `get_event_features` | 511 事件全部返回；`prev_tradable=false` 511/511；与 `matched.csv` 的 355 个 treated 行 6 特征 **atol 1e-9 一致**；EV0002 的 6 特征独立从原始 DB 重算（PIT，仅用 T 之前数据）一致 | PASS |
| `get_forward_returns` | 300325.SZ 2021-02-02、600000.SH 2024-07-17，horizons [1,5,20]：entry/exit 日期价格、`fwd_return`、`exit_tradable`、`n_tradable_days`、`valid` 与独立按股票行序步进计算一致 | PASS |
| `get_trading_calendar` | 2024 年 242 个日期，首 2024-01-02、末 2024-12-31；无参数返回 1,683 个日期（2020-01-02—2026-12-11） | PASS |
| `search_symbols` | keyword=300325 → 1 条（300325.SZ，SZ，chinext，600 行，2020-01-02—2022-06-27，is_st_ever=true）；keyword=600、无 exchange、limit=50 → total=830，前 50 升序一致；keyword=600、SH、limit=200 → total=826，前 200 一致；999999 → 0 条 | PASS |
| `query_sql` | `SELECT COUNT(*) … is_st IS TRUE` = 280,058；合法只读 SQL 可执行；同名结果列后缀；>200k 行被拒绝 | PASS |
| `describe_universe` | 2024-04-30：n_symbols=5,112、tradable=5,051、suspended=61、n_st=136、missing_industry=0；board 分布 main_sh=1,696、main_sz=1,503、chinext=1,343、star=570 | PASS |
| `data_quality_report` | 全市场 **全部 9 项检查**与独立 SQL 一致：scope 8,048,582 行×2、5,455 只；duplicate=0、calendar_gaps=0/affected 0、high<low=0、nonpositive=0、zero_volume=23,729（全部 tradable=false）、extreme_returns=5,544、suspension_runs=3,332/max 589、adj_factor 最大差 2.27e-13、fundamental_missing industry=45,383、PE/PB/PCF=23,729、PS=23,730、市值/流通市值=25,299；3 个标的×2021–2024 的全部 9 项亦一致（含 suspension_runs=5/max 22、extreme_returns=6） | PASS |
| `load_prices` / `load_fundamentals` / `load_panel` | 300325.SZ 窗口行数、价格、成交、tradable/is_st、停牌日 PE/PB null、行业、市值、面板连接字段逐项与独立 SQL 一致 | PASS |

### 4) 正确性细节：**PASS**

| 要求 | 复核 | 证据 |
|---|---|---|
| 停牌日收益=0 | `load_returns` 300325.SZ 2021-02-01（tradable=false）→ ret=0.0；`get_event_features` 中停牌日 amount=0 记 0；`load_returns` 的规则用 `CASE WHEN tradable IS FALSE THEN 0.0` | 300325 2021-02-01 ret=0.0；2021-02-02（复牌 ST 首日）ret=−0.2 |
| adj_close 复权收益 | 600000.SH 2024-07-18 为除权日（adj_factor 0.893976→0.926782）；工具 ret=+0.00573345，等于 `adj_close` 比值；用 close 计算为 −0.02986726（不同） | 与独立 SQL 逐行一致；log 口径也一致 |
| 一字板判定（high==low==涨停价） | 000564.SZ 2024-01-03：high=low=close=1.50=limit_up（ST 5%），`one_price_limit_up=true`；002021.SZ 2024-01-03：high=low=close=2.40=limit_down，`one_price_limit_down=true`；002310.SZ 2024-04-30：0.85=limit_down，一字跌停；detect_events(one_price_limit) 31 个事件与独立限价表完全一致 | 见 3.5 节 |
| ST 5% 与创业板/科创板 20% | 主板 ST：002310.SZ 2024-04-30 limit_pct=0.05，limit_down=0.85；创业板 ST：300325.SZ 2021-02-02 limit_pct=0.20，limit_down=1.48；科创板 ST：688496.SH 2026-04-30 limit_pct=0.20；非 ST 主板 600000.SH=0.10；非 ST 创业板/科创板 20% 亦由独立 SQL 覆盖 | 见 3.5 节 |
| marketcap 加权基准权重 | 权重为 **t−1 的 `total_market_cap`**（LAG 全历史，前值缺失则当日不进入）；与独立 pandas 加权逐日一致，包括 2021-01-25 首日 −0.008328627698682707 | 见 3.6 节 |
| 前视/时点（PIT） | `asof_lookup` 严格早于 as_of、`max_staleness_days` 生效；`get_event_features` 6 特征独立用 T 之前数据重算 EV0002 一致；事件 T−1 全部停牌 | 见 3.7 节 |
| 复权与除权 | `price_limits` 前收盘按 adj_factor 还原（600000 2024-07-18 prev_close_adj=8.72000431600959）；`load_returns` 用 adj_close | 一致 |

### 5) 性能：**PASS（无 >30 秒的典型调用）**

一次完整验证运行中的 17 个典型调用耗时（秒，wall time；机器负载不同会波动）：

| 工具 | 典型调用 | 耗时 |
|---|---|---:|
| get_data_status | 全库元数据 | 0.151 |
| get_trading_calendar | 2024 全年 | 0.028 |
| query_sql | `SELECT COUNT(*)` is_st | 0.014 |
| load_prices | 300325.SZ 2021-01-25..02-10 | 0.015 |
| load_fundamentals | 300325.SZ 2021-01-27..02-03 | 0.021 |
| load_panel | 300325.SZ 2021-01-25..02-10 | 0.018 |
| load_returns | 300325.SZ 2021-01-25..02-10 | 0.013 |
| search_symbols | keyword=300325 | 0.015 |
| data_quality_report | 全市场，全部 9 项检查 | 7.187 |
| detect_events | st_enter，全库 | 1.398 |
| price_limits | 300325.SZ+002310.SZ 2021 窗口 | 0.034 |
| asof_lookup | 300325.SZ 2021-02-02 | 0.031 |
| build_benchmark | 2 标的 2021 窗口，equal | 0.068 |
| describe_universe | 2024-04-30 全市场 | 0.118 |
| build_st_events | 全库默认 | 2.017 |
| get_forward_returns | 300325.SZ 2021-02-02 [1,5,20] | 0.012 |
| get_event_features | EV0002 | 0.026 |
| build_benchmark（全市场，额外性能） | 2020-01-02..2026-12-11，equal，max_rows=2000 | 2.570 |

- **最慢**为 `data_quality_report` 全市场（7.19s；selfcheck 运行中 7.1–8.7s）、`build_st_events`（2.0s；不同运行 3.4–5.5s）、`detect_events` 全库（1.4s）、全市场等权 benchmark（2.6–4.2s）。原因均为 8,048,582 行全表窗口/聚合；**均 <30s，无标红项**。
- t7 selfcheck 的 24 个检查总耗时 31–44s/次（两次运行均 exit 0），其中重复调用一致性和全市场 quality 占大头；结果可重复。
- 验证脚本本身含 selfcheck ×2 与多次全市场查询，总体约需 2–3 分钟；这是验证成本，不是单个工具的典型耗时。

### 6) 只读、幂等与离线：**PASS**

| 检查 | 结果 |
|---|---|
| `market.duckdb` 的 size、mtime_ns、sha256 运行前后一致 | **一致**（size=1,329,082,368；sha256 前后相同，前缀 `8bf81289b9e15586…`）；两次 selfcheck 之后再次复核仍一致 |
| t6/t7 既有文件的 hash 与 mtime | data_agent.py、tool_runtime.py、selfcheck_data_tools.py、__init__.py、TOOLS.md 全部未变 |
| e_analysis 既有结果 | events.csv、matched.csv、did_results.json、robustness.csv、psm_summary.json 的 hash/mtime 全部未变 |
| **连续两次运行 selfcheck** | run1：**24 PASS / 0 FAIL / 24**（exit 0，32.83s）；run2：**24 PASS / 0 FAIL / 24**（exit 0，32.68s）；另一次完整运行分别为 33.66s / 44.30s（仅系统负载差异）；去掉 `(x.xxs)` 与 `total x.xxs` 后，32 行输出**逐行一致** |
| 重复调用幂等 | 9 个工具各调用两次，去掉 `elapsed_ms` 后 JSON 完全一致（含 get_data_status、load_returns、price_limits、asof_lookup、detect_events、build_st_events、get_event_features、query_sql 等） |
| 无联网 | 3 个源文件（data_agent.py、tool_runtime.py、selfcheck）中无 requests/urllib/httpx/socket/baostock/akshare/tushare/yfinance 等 import、无 http(s) URL；AST 检查无禁用网络包 |
| 只读连接 | `tool_runtime` 中 `duckdb.connect(str(path), read_only=True)`；data_agent 无直接 `duckdb.connect`，仅 `get_connection()`；无直接文件写（`to_csv`/`write_text`/`open('w')` 等） |
| 缓存副作用 | 工具/自检运行时在 `agents/cache/` 生成 4 个 CSV；验证脚本结束后**仅删除本次新增的缓存文件**，缓存目录恢复为空；未删改 t7 文件 |

说明：selfcheck 自身还检查了 DB size/mtime 未变（PASS）；本复核额外做了 sha256 校验与 selfcheck 后的再次校验。验证脚本生成的 `__pycache__` 也已在结束时清理。

### 7) 与既有资产一致性：**PASS**

- `data_agent.py` 的 AST import 列表中没有 `e_analysis` 模块；源码中只有 2 处 `e_analysis` 字符串（均在 note/口径说明中，如“与 e_analysis/psm_match.py 口径一致”），没有 `sys.path` 注入或加载 e_analysis 脚本。
- `data_agent.py` 没有直接 `duckdb.connect`、`to_csv`、`write_text`、`open(...,'w')` 等写操作；唯一的缓存写入通过 `tool_runtime.save_cache` 落到 `agents/cache/`。
- 跨资产数值一致性：`build_st_events` 511 行与 `e_analysis/events.csv` 逐行一致；`detect_events(st_enter)` 原始 643 + t1 筛选 = 511 = events.csv；`get_event_features` 对 511 事件的计算与 `matched.csv` 的 355 个 treated 行 6 特征 atol 1e-9 一致（EV0002 另外独立重算）；`build_benchmark` 的 A 股收益口径与 `load_returns` 的 adj_close、停牌排除规则一致。
- 复核期间 e_analysis 结果的 hash/mtime 未变（见第 6 节）。

---

## 2. 发现的问题与所需修复

### F1（低，非阻塞）`query_sql` 关键字守卫误拦只读 `REPLACE()` 函数

- **证据**：`SELECT REPLACE('abc','a','x') AS s` 返回 `{"error": "只读查询不允许使用关键字 REPLACE"}`。
- **原因**：`_FORBIDDEN_SQL` 对整条 SQL（去字符串/注释后）做 `\bREPLACE\b` 匹配，无法区分函数 `REPLACE(...)` 与写语句 `REPLACE INTO`。
- **影响**：用户无法通过 `query_sql` 做常见的字符串替换/清洗查询；但 E 选题的核心工具、所有要求的错误路径、只读守卫本身不受影响，不阻塞 M1/M2。
- **所需修复（建议 event-builder）**：把 `REPLACE` 的拦截限定为语句级（例如检测 `REPLACE\s+INTO`，或在 `REPLACE` 后紧跟 `(` 时放行）；对 `COMMENT`、`SET` 等关键字可采用类似的函数/语句区分。修复后用本报告的该用例回归。
- **验证**：其余 12 个 DDL/DML/ATTACH/COPY/PRAGMA/SET 写守卫用例均正确拦截；DB sha256 未变。

### F2（低，文档/字段命名，非阻塞）`TOOLS.md` 的 `search_symbols` 示例 `board` 与实现不一致

- **证据**：TOOLS.md §2.2.5 示例为 `"board": "main"`；实现 `_board_of()`（`data_agent.py`）与 `search_symbols` 实际返回 `"main_sh"` / `"main_sz"`（`describe_universe` 示例也用 `main_sh`/`main_sz`）。实测 `search_symbols("600000")` → `board="main_sh"`；`search_symbols("600")` 首条 `000600.SZ` → `board="main_sz"`；`search_symbols("300325")` → `board="chinext"`（与示例一致）。
- **影响**：文档消费者若按 `"main"` 解析会有字段值不匹配；不影响数据正确性。
- **所需修复**：建议 t6 文档 owner 将 §2.2.5 示例改为 `main_sh`（或明确 `main` 是简写）；若希望接口返回 `main`，则需 t7 与 `describe_universe`/`price_limits` 统一改名。二选一即可，不应只改一处。

### S1（口径说明，非缺陷）任务书将“不存在的代码/空区间”列为失败路径，但 TOOLS §4.7 规定空结果为成功

- 本复核按 TOOLS 判定：8 个此类用例返回 `rows=[]`/`null`、`n_rows=0`、带 note，**不是 error**，且不抛异常。若 captain 的意图是这些场景必须返回 `{"error": ...}`，需明确修改 TOOLS 契约与实现；当前实现依 TOOLS 通过。

**无阻塞性问题**；上述 F1、F2 均为可选修复的低风险项。F1 建议在 t7 的后续维护中修；F2 建议在 t6 文档维护中修。

---

## 3. 复核边界（未独立重算/未覆盖项）

1. **`detect_events` 的非 ST 事件类型**：仅对 ST 戴帽（st_enter）、涨跌停（limit_up/limit_down）与一字板（one_price_limit）做了独立数值对照；`st_exit`、`suspend_start`、`suspend_resume`、`extreme_move`、`volume_spike` 未逐项独立重算（selfcheck 对 300325 窗口的若干类型有断言；代码共用同一 prices 字段逻辑）。  
2. **`query_sql` 超时**：未做 timeout 触发测试（`timeout_seconds` 参数校验错误路径已测）；`REPLACE()` 误拦已作为 F1 记录。  
3. **`price_limits` 的 `limit_pct` 人工覆盖**、**新股/上市初期无涨跌幅/前 5 日例外**：未验证；文档已明确“新股例外未自动识别”，属已知边界。  
4. **`get_forward_returns` 的 signal_date 不存在/行数不足**、**`get_event_features` 的字段子集/缺失事件**、**`load_panel` 全市场单日**、**`build_benchmark` 全市场数值逐步对账**：未全部独立重算；其中全市场 benchmark 仅做性能/行数（1,683 日）检查，数值一致性用 2 标的×2 窗口验证。  
5. **LangChain 集成**：当前环境无 `langchain_core`，验证的是兼容装饰器 + `TOOL_REGISTRY`；安装 langchain 后的 `StructuredTool` 路径未实测。  
6. **TOOLS.md 的示意性示例**：除契约/清单/字段外，示例数值为结构示意；本次未把示例中的每个数值当契约（例如 search 的 board 命名已单列为 F2）。  
7. **独立性声明**：selfcheck 是 t7 的产物，本复核仅把它作为“可重复性”检查（两次一致）并在最后运行；核心数值由本报告的独立 SQL/pandas 重算，不依赖 selfcheck 的断言。

---

## 4. 复现方式

```powershell
# 在仓库根目录（工作区根）运行；只需本地 market.duckdb，无网络
python .\GroupAssignment_FinancialDataAnalysis-main\Final_Project\agents\verify_data_tools.py
```

- 脚本退出码 0 表示全部 acceptance checks 通过；本次最终结果：**84 PASS / 0 FAIL**。
- 脚本会调用全部 17 个工具的典型用例、37 个非法输入/守卫用例、独立数值查询、静态检查、selfcheck 两次；结束时只清理本次在 `agents/cache/` 新增的 CSV 文件。自检与工具调用不会修改 `market.duckdb`、t6/t7 文件或 e_analysis 结果。
- 本次只新增/修改了 `agents/verify_data_tools.py` 与 `agents/data_tools_verify.md`；未修改 data_agent.py、tool_runtime.py、selfcheck_data_tools.py、TOOLS.md、market.duckdb 或 e_analysis/。缓存与 Python `__pycache__` 已清理。

---

## 5. 验收对照（t8 任务书 7 项）

| # | 检查项 | 结果 | 证据摘要 |
|---:|---|---|---|
| 1 | 契约：TOOLS 工具存在、docstring 格式、@tool、≥12 | **PASS** | 17/17；AST @tool；registry 17；docstring 17/17 含 Args/Returns/JSON/error |
| 2 | 返回 str+JSON、失败 error 不抛异常（含 DDL/DML/不存在表等） | **PASS** | 17/17 典型成功；37/37 非法输入返回 error；空结果按 TOOLS 成功；F1 低风险限制另记 |
| 3 | 独立 SQL 数值复核（事件/匹配/收益/基准/限价/detect_events） | **PASS** | get_data_status、build_st_events 511 行与 events.csv、detect_events 643/511、load_returns 2×2、benchmark 2×2×2、price_limits 6 窗口全部一致 |
| 4 | 正确性细节（停牌0、复权、一字板、ST5%/20%、mcap 权重） | **PASS** | 300325/002310/688496/000564/002021/600000 样例；见第 3.4–3.6 节 |
| 5 | 性能（17 工具典型耗时，>30s 标红） | **PASS** | 最大 data_quality_report 7.19s；其余均 <5s；额外全市场 benchmark 2.57s；无 >30s |
| 6 | 只读与幂等（DB mtime/sha、selfcheck ×2、无联网） | **PASS** | DB size/mtime/sha256 不变；selfcheck 24/24 两次且归一化输出一致；静态无网络；缓存清理 |
| 7 | 与既有资产一致性（不 import/改 e_analysis） | **PASS** | 无 e_analysis import；e_analysis 5 个关键文件 hash/mtime 未变；events/matched 对齐 |

**结论**：t7 数据工具库通过 t8 独立验收；可用于后续工作流/看板与分析 Agent 封装。

---

# t37 复核：数据库新增 `stock_names` 后的数据工具验收

**日期**：2026-12-15。**验收人**：verifier（t37，attempt 1）。
**范围**：t36 对新 DB（prices/fundamentals/stock_names 三表）的适配；只更新 `agents/checks/verify_data_tools.py` 与本报告，不改 t36 文件、e_analysis、C、DB。

## 1. 新 DB 事实（独立 SQL）

- DB sha256 前缀 `c6d739110fdd73ff`（size 1,329,082,368 B）；表：`prices` 8,048,582、`fundamentals` 8,048,582、`stock_names` 5,567；dates 2020-01-02..2026-12-11，1683 dates，5455 price symbols。
- `get_data_status`：`has_stock_names=true`、`tables.stock_names=5567`、`n_stock_names=5567`、`n_stock_names_missing=0`、`n_symbols_with_stock_name=5455`、`stock_name_coverage_pct=100.0`；与独立 SQL 一致。
- `search_symbols`：`300325` → 1 条 `300325.SZ / 德威退`；`茅台` → 1 条 `600519.SH / 贵州茅台`（total=1）；`600` → 830 条（limit 50），`600/SH` → 826 条（limit 200）；所有返回 match 均含非空 `stock_name`。

## 2. `verify_data_tools.py` 断言更新

- `get_data_status` 的 `has_stock_names` 由写死 `False` 改为按 `SHOW TABLES` 动态；新增独立校验 stock_names 行数/缺失数/覆盖价格股票数/覆盖率及 note 字段。
- `search_symbols`：原错误用例 `keyword="茅台"` 改为空串（`keyword=""`，仍为非法参数）；`300325` 增加 `stock_name=德威退`；代码检索要求所有 match 有 stock_name；新增中文简称 `茅台 → 600519.SH/贵州茅台` 用例。
- 未放宽其它断言；修复了 DuckDB 1.5.5 下独立 SQL 别名 `start` 被保留字拒绝的问题（改为 `run_start`，不改变查询语义/数值）。
- 结果：**86 PASS / 0 FAIL / 86 checks**（原 t8 为 84；新增 stock_names 状态与中文简称检索 2 项），99.5s；脚本内 selfcheck 两次均 26/0。

## 3. 新 DB 下 E 回归抽查

| 命令 | 结果 | 耗时 |
|---|---|---:|
| `python agents/checks/selfcheck_data_tools.py` | **26 PASS / 0 FAIL / 26** | 30.6s |
| `python agents/checks/verify_data_tools.py` | **86 PASS / 0 FAIL / 86** | 99.5s |
| `python agents/checks/selfcheck_e_agent.py` | **9 PASS / 0 FAIL / 9** | 18.5s |
| `python agents/checks/verify_event_agent.py` | **54 PASS / 0 FAIL / 54** | 28.2s |
| `python agents/checks/verify_exit_agent.py` | **92 PASS / 0 FAIL / 92** | 25.4s |
| `python agents/checks/verify_still_st.py` | **53 PASS / 0 FAIL / 53** | 9.8s |
| `python agents/checks/verify_t14_fixes.py` | **53 PASS / 0 FAIL / 53** | 13.5s |
| `MARKET_DB=... python agents/checks/verify_extra_results.py` | **53 PASS / 0 FAIL / 53**（含 1 项既有低风险泛称路径说明） | 80.6s |
| `MARKET_DB=... python e_analysis/scripts/verify_extra.py` | **45 PASS / 0 FAIL / 45** | 11.5s |

- `selfcheck_exit_agent` 因其中 `st_event_study` 回归在当前环境耗时约 9–10 分钟，本轮未重复等待；`verify_exit_agent` 92/92 已直接覆盖摘帽默认值与参数；`selfcheck_e_agent`/`verify_event_agent` 覆盖戴帽。`selfcheck_data_tools` 直接 26/26；`verify_data_tools` 内含 selfcheck 两次 26/0。
- 新 DB 下所有数值断言通过，**未发现任何 E 结果数值变化**；`prices/fundamentals` 行数、旧 E 结果与额外事件结果均复现。

## 4. 只读/一致性

- DB size/sha 前后不变（`c6d739110fdd73ff…`）；e_analysis 115 文件 hash/mtime 前后不变（`verify_extra` 重写 `extra_verification.md` 字节相同、mtime 已恢复）；C 44 文件 + `analysis_agents_c.py` 未变；cache 空、`__pycache__` 已清理。
- 文档：`TOOLS.md` 已改为三表事实 `prices/fundamentals 8,048,582 + stock_names 5,567`、`has_stock_names=true`、新字段与名称检索说明；未发现“无 stock_names / 无简称表 / 名称检索不可用 / 只能按代码 / 关键词不能是茅台 / 无第三张表”等旧陈述。`e_analysis/README.md` 未声明无 stock_names（不涉及该旧陈述），无冲突。

## 5. 最终判定

**PASS — 新数据库 `stock_names` 适配通过；`verify_data_tools` 86/86；新 DB 下 E 戴帽/摘帽/仍 ST/补充事件数值全部复现，无异常；C/旧 E/DB 未被修改。** 更新后的验收脚本与报告均在 `agents/checks/`；`t37` 无 blocker。

