# t11 独立验收：`st_event_study` @tool（t10）

**被验收对象**：`GroupAssignment_FinancialDataAnalysis-main/Final_Project/agents/analysis_agents.py` 的 `@tool st_event_study`（t10 封装）。
**验收范围**：契约、默认复现、参数真实性（equal / 自定义 window）、错误处理、只读与副作用、性能、TOOLS.md §3.5/§7.3 同步、t7/t8 回归。
**验收人**：verifier（t11，attempt 1）。
**验收日期**：2026-12-15。
**总体判定**：**PASS（通过验收）**。未发现影响 `st_event_study` 正确性、契约或只读性的阻塞问题；发现 3 项非阻塞问题（F1/F2 低、F3 中）。F3 是 t7 自检在包模式下的旧 registry 断言，不影响本工具结果，但建议提交前修复。

**交付物**：`agents/verify_event_agent.py`、`agents/event_agent_verify.md`。未改动 t10 的 `analysis_agents.py`/`__init__.py`/`selfcheck_e_agent.py`/`TOOLS.md`，未改动 `market.duckdb` 或 `e_analysis/`。

---

## 1. 结论摘要

- `st_event_study` 存在、被 `@tool` 装饰、注册于 `TOOL_REGISTRY`（当前 18 项 = 17 个数据工具 + 本分析 Agent），`from agents import st_event_study` 可用。
- 默认调用返回严格 7 字段 JSON，`agent="st_event_study"`、`as_of="2026-12-11"`、`universe` 为 1,039 个 `list[str]`、72 个有限 metrics、6 条 risk 字符串；默认数值与 `e_analysis/did_results.json` 全精度一致，并与独立重算一致。
- 等权（`weighting="equal"`）、`window=(0,10)`、`window=(-5,20)` 的 CAR/SE/t/n、DID、量能、pre CAR、DID `n_obs` 等，均独立从 `market.duckdb + matched.csv` 重算并通过；`include_did`/`include_volume` 关闭时对应 keys 确实消失；window 没有被偷换。
- 35 个非法输入/守卫用例全部返回可 `json.loads` 的 `{"error": "..."}`，没有裸异常；`MARKET_DB` 指向不存在 DB、文件缺失/缺列/为空/不匹配均正确报错。
- 只读：`market.duckdb` 的 size/mtime/sha256 与验收前相同；`e_analysis/` 31 个文件 hash/mtime 未变、未生成 `__pycache__`；`agents/` 的 t10 源文件未变；工具调用不使用 cache。
- 性能：默认冷调用 **6.686s**、热调用 **1.357s**；equal/(0,10)/(-5,20) 约 1.07–1.22s；远低于 60s 目标。
- `TOOLS.md` §3.5/§7.3 已同步（签名、状态、自检 8/8、t10 说明）；但其他章节仍有 7 行“待封装/均未完成”（F2）。
- 回归：按文档直接运行 `selfcheck_data_tools.py` **25 PASS / 0 FAIL**，`verify_data_tools.py` **84 PASS / 0 FAIL**。但 `python -m agents.selfcheck_data_tools` 因 t7 自检仍断言 `len(TOOL_REGISTRY)==17`（实际 18）得到 **24 PASS / 1 FAIL**（F3）。

**验收脚本结果**：`agents/verify_event_agent.py` 默认运行 **54 PASS / 0 FAIL / 54 checks**（`--regression` 为可选附加封装；本报告第 8 项使用单独命令取证，避免嵌套长跑）。

---

## 2. 复核方法（独立于实现内部函数）

- 只使用 `market.duckdb`（只读）+ `e_analysis/matched.csv`（以及 `events.csv` 校验），用验收脚本自己的 `duckdb + numpy + pandas` 代码重算：
  - `adj_close` 日收益、停牌日（`tradable=false`）收益置 0；
  - 事件层 CAR：每个事件 1 个 treated + 对照，`inv_k` 时对照权重 `1/k_valid`（验证的是全样本匹配数据，k 由 matched 提供），`equal` 时 row 等权；按 treated symbol 聚类 CR1，t 用 `K=2`；
  - DID：股票 FE + 日历日期 FE，`post=1[τ≥0]`，`inv_k` 对照权重 `1/k`/`equal` 全 1；交替投影去均值；聚类 treated symbol；CR1 校正；窗口 `did_window=[min(lo,-1), hi]`；
  - 量能：`volume` 与 `turnover=amount/circ` 以 `[-60,-11]` 可交易日基准（≥10 日）取 log 比，在匹配样本 `[0,60]` 上 1%/99% winsorize，再在 `[0,hi]` 取有效日均值（≥5 日），事件层 `inv_k`/`equal` 估计；
  - 事件前 CAR 固定 `[-60,-11]`；`near_pre_mean_ar` 为 `[-10,-2]` 逐日事件研究日均 AR 的均值。
- 没有调用 `analysis_agents.compute_event_study_metrics`，也没有调用 `did_estimate` 的任何函数；`e_analysis/did_results.json` 只作为**参考**（默认/等权对账），不是自定义窗口与独立重算的来源。
- 事件样本：355 个事件、923 个对照行、341 个 treated-symbol cluster、1,278 个 pair 行、1,039 个 symbols；与 t1/t3 及工具输出一致。

---

## 3. 逐项结果

### 1) 契约 — PASS

| 检查 | 证据 |
|---|---|
| 模块/注册 | `agents.analysis_agents.st_event_study` 存在；`TOOL_REGISTRY["st_event_study"]` 可调用；`from agents import st_event_study` 可用；AST 确认 `st_event_study` 函数带 `@tool` 装饰器。当前 registry 18 项（17 数据工具 + 本 Agent）。 |
| 签名 | `events_file="e_analysis/events.csv"`, `matched_file="e_analysis/matched.csv"`, `window=(-1,20)`, `weighting="inv_k"`, `include_did=True`, `include_volume=True`，与 TOOLS §3.5/§7.3 一致。 |
| docstring | 首句为目的一句；含 `Args:`、`Returns:`、`JSON 字符串`、失败 `{"error"}` 约定。 |
| 路径解析 | 从工作区根目录调用默认参数即可成功，说明相对路径按 `Final_Project` 解析；`params.events_file="e_analysis/events.csv"`、`matched_file="e_analysis/matched.csv"`；传入绝对路径也成功且 metrics 完全一致。`as_of=2026-12-11`。 |
| 不读静态结果 | 源码中 `did_results.json` 仅出现在 `params.agent_note` 字符串；没有 `open`/`read_text`/`read_csv`/`json.load` 读取它。唯一源文件读取是 `DID_ESTIMATE_PATH.read_text()`（`did_estimate.py`），随后 `exec(compile(...))` 成新模块。 |
| 复用核心 | 代码调用 `de.load_data`、`de.win_sum`、`de.win_mean`、`de.fit_event_level`、`de.build_long_panel`、`de.fit_panel_fe`、`de.event_study_one`、`de.parallel_trend_wald`；核心指标是实时计算，不是静态复制。 |

> 说明：`risk` 文本中仍有少量默认/稳健性上下文数字（见 F1），不是 `metrics`；主结果均由 `did_estimate` 重算。

### 2) 默认值 — PASS

- 顶层严格 7 字段：`agent/as_of/universe/params/metrics/conclusion/risk`。
- `universe`：`list[str]`、长度 1,039、字典序，等于 `matched.csv` 中 `symbol ∪ treated_symbol` 的集合。
- `metrics`：72 个键，全部有限数值（无 bool/NaN/inf；JSON 解析使用 `parse_constant` 拒绝 NaN/Infinity）。
- `conclusion` 392 字符，包含“匹配样本内”“不是总体 ATE”“不主张无条件因果”，并报告 ATT=-23.696%、t=-13.81；`risk` 6 条非空字符串。
- `params`：`window=[-1,20]`、`weighting="inv_k"`、`did_window=[-1,20]`、`volume_window=[0,20]`、`pre_window=[-60,-11]`、`data_state="真实"`、`is_simulated=false`、`as_of="2026-12-11"`。

**默认关键指标（工具值 = 独立重算 = did_results）**

| 指标 | 值 |
|---|---:|
| `att_car_20` / `att_car_m1_p20` | -0.23695769586422671 |
| `att_car_20_se` | 0.01715223368087478 |
| `t_stat` | -13.814975954323732 |
| `p_value` | 9.151574397336682e-35 |
| `n_events` / `n_controls` / `n_symbols` / `n_obs` | 355 / 923 / 341 / 1278 |
| `att_car_20_equal` | -0.2361845172525477 |
| `pre_car_m60_m11` | +0.03609782491807923 |
| `pre_car_m60_m11_equal` | +0.021754712325964244 |
| `did_coef` | -0.012067398507102678 |
| `did_se` | 0.0011665410063123707 |
| `did_t` | -10.344598639742397 |
| `did_n_obs` | 28,110 |
| `log_vol_0_p20_inv_k` / `abnormal_log_volume` | -0.28166312324885956 |
| `log_turn_0_p20_inv_k` / `abnormal_log_turnover` | -0.2505504507457576 |
| `pre_wald_chi2` | 77.28794108682705（df=50） |
| `near_pre_mean_ar` | -0.003965466745647215 |

- 与 `e_analysis/did_results.json` 的默认/等权值（含 p、pre CAR、DID、量能、`pre_wald`）逐项比较，差异均在 1e-9 容差内；独立重算与工具比较的 mismatches 均为空。
- `n_obs` 顶层用 `did_results.metrics.n_obs_matched_rows` 对账（1,278）；`did_n_obs` 用 DID 的 `n_obs`（28,110）。

### 3) 参数真实性 — PASS

独立重算的等权与自定义窗口结果（工具值与独立值全部一致）：

| 调用 | `att_car_20`（请求 window） | SE | t | `did_window` | `did_coef` | `did_se` | `did_n_obs` | 量能 `[0,hi]`（log 成交量 / log 换手） |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| 默认 inv_k, (-1,20) | -0.236957695864 | 0.017152233681 | -13.814975954 | [-1,20] | -0.012067398507 | 0.001166541006 | 28,110 | -0.281663 / -0.250550 |
| equal, (-1,20) | -0.236184517253 | 0.017114332847 | -13.800392885 | [-1,20] | -0.009266796350 | 0.000970756007 | 28,110 | -0.286356 / -0.251122 |
| inv_k, (0,10) | -0.234569011098 | 0.013573786299 | -17.281030210 | [-1,10] | -0.024441637369 | 0.001862055578 | 15,336 | -0.434379 / -0.401379（window [0,10]） |
| inv_k, (-5,20) | -0.255899194849 | 0.017476372543 | -14.642580674 | [-5,20] | -0.011024026023 | 0.001111217495 | 33,222 | -0.281663 / -0.250550（window [0,20]） |

- `att_car_20_equal` 也逐项核对：默认 -0.236184517253、equal -0.236184517253、(0,10) -0.231724475403、(-5,20) -0.258652062497；均与独立 equal 估计一致。
- `pre_car_m60_m11` 在所有窗口保持固定：inv_k +0.036097824918、equal +0.021754712326；`pre_wald_chi2` 对所有窗口保持 inv_k 77.287941（equal 80.189661），不会被 window 偷换。
- `near_pre_mean_ar`：inv_k 窗口均为 -0.003965466746，equal 为 -0.004320573729；独立重算一致。
- `params.window`、`params.did_window`（lo=0 时自动 [-1,hi]）、`params.volume_window=[0,hi]`、`params.weighting` 均正确；DID 的股票 FE/日期 FE、聚类数、`did_n_*` 也与独立面板一致。
- `include_did=False`：无任何 `did_*` 键，`params.did_window=null`。
- `include_volume=False`：无 `log_vol_*`、`log_turn_*`、`abnormal_log_*` 键，`params.volume_window=null`。
- `window=(0,3)` 且 `include_volume=True` 返回明确 error；`include_volume=False` 正常成功（验证 5 日门槛只在量能开启时生效）。
- 绝对路径调用成功，metrics 与默认调用一致；`params` 仍显示相对 `Final_Project` 的路径。

### 4) 错误处理 — PASS

共 **35 个**非法/异常用例，全部返回 `str`、可 `json.loads`、含非空 `error`，验收脚本捕获到 0 个裸异常：

| 组 | 用例数 | 覆盖 |
|---|---:|---|
| weight 非法 | 5 | `"bad"`、`""`、`None`、`1`、`"EQUAL"` |
| window 格式 | 7 | 字符串、长度 1/3、浮点、bool、`None`、浮点二元组 |
| window 范围/方向 | 6 | lo>hi、`<-60`、`>60`、不含 0 的 `(1,20)`/`(-20,-1)` |
| include 标志 | 6 | `"true"`/`1`/`None`、`"false"`/`0`/`None` |
| 文件不存在/目录 | 3 | events/matched 不存在、路径是目录 |
| 临时 CSV 异常 | 7 | run events 缺列、matched 缺列、空 events（仅表头/0 字节）、空 matched、events 缺 EV0002、matched 日期不一致 |
| DB 不存在 | 1 | `MARKET_DB` 指向不存在路径（并验证恢复后默认调用成功） |

错误均发生在读文件/校验/DB/参数阶段；没有异常穿透到调用方。临时文件位于系统临时目录，用完自动删除。

### 5) 只读 / 副作用 — PASS

- `market.duckdb`：验收前后 `size=1,329,082,368`、mtime、sha256 均相同。
- `e_analysis/`：31 个文件（含 `events.csv`、`matched.csv`、`did_results.json`、`did_estimate.py`、`robustness.csv` 等）的 hash/mtime 全部未变；没有新增文件；没有生成 `e_analysis/__pycache__`（exec 加载未写字节码）。
- `agents/`：除 `__pycache__` 与 cache 外，t10 及既有源文件/TOOLS 未新增或改动；`verify_event_agent.py` 自身也未被工具调用改动。
- `agents/cache`：t7/t8 回归运行会生成 4 个 cache CSV，验收脚本已删除；最终 cache 为空。`st_event_study` 本身不写任何 cache。
- 未读取或改写 `did_results.json` 作为计算结果来源；未联网。

### 6) 性能 — PASS

最终一次运行（2026-12-15，环境同验收环境；单位秒）：

| 调用 | 耗时 |
|---|---:|
| 默认冷调用（首次，含加载 DB/量能/winsor/DID） | **6.686** |
| 默认热调用（同进程再调用） | **1.357** |
| equal | 1.220 |
| window=(0,10) | 1.154 |
| window=(-5,20) | 1.071 |

- 多次运行冷调用约 4.93–6.81s、热调用约 0.95–1.36s；与 t10 文档“冷约 6–7s、热约 1.3–1.4s”一致。
- 全部远低于 60s；无需标红或说明超时原因。内部数据缓存按 DB 与 matched 文件 stat 键控（最多 2 份），不改变语义。

### 7) 文档同步 — PASS（§3.5/§7.3）；其他章节见 F2

- `TOOLS.md` §3.5：签名/默认值与实现一致；状态写“已封装 @tool（t10）”，提到 `selfcheck_e_agent.py` 与 8/8 PASS；t10 封装实现与自检说明完整。
- `TOOLS.md` §7.3：`st_event_study` 标“已完成（t10）”，说明 `analysis_agents.py`、`__init__.py` 导出、`TOOL_REGISTRY`、7 字段与复现；与实现一致。
- 其他章节仍有 7 行状态与 §3.5/§7.3 矛盾（F2，低）：行 65、814、823、1075、1097、1237、1249，仍写“待封装 @tool”“目前还没有任何一个分析 Agent 被封装”“均未完成”“M2 目前只有 st_event_study 的底层脚本与结果”等。建议文档维护同步。

### 8) 回归 — PASS（按文档直接命令）；包模式见 F3

按文档直接运行（不是 `-m` 包模式）：

| 命令 | 结果 |
|---|---|
| `python agents/selfcheck_data_tools.py`（从 Final_Project） | **25 PASS / 0 FAIL / 25**，exit 0，约 35s |
| `python agents/verify_data_tools.py`（从 Final_Project） | **84 PASS / 0 FAIL / 84**，exit 0，153.08s；其内部 selfcheck 两次均 25 PASS / 0 FAIL |

- t7 自检现在的 25 项包含新加的 `query_sql REPLACE()` 放行/`REPLACE INTO` 拦截；t8 验收脚本的 84 项全部通过，含数值、错误、只读、缓存清理。
- **F3（中）**：`python -m agents.selfcheck_data_tools`（包模式）得到 **24 PASS / 1 FAIL / 25**，exit 1，失败项：
  `[FAIL] 工具清单/契约/docstring | AssertionError: TOOL_REGISTRY 应有 17 个工具，实际 18`。
  原因是 t10 把 `st_event_study` 加入共享 `TOOL_REGISTRY`；t7 自检的 `test_contract_list` 仍硬编码总数 17。直接运行脚本时因 `sys.path[0]` 在 agents 目录，`from agents import ...` 失败而回退到 plain `import data_agent`，registry 只有 17，所以“直接脚本”通过；包模式会走 `agents/__init__.py`，registry 为 18。建议 t7 owner 把断言改为数据工具子集检查（`expected ⊆ TOOL_REGISTRY` 且 17 个数据工具都在），或允许/过滤分析 Agent；不要只把 17 改成 18，否则以后再加分析 Agent 仍会失败。

**命令**（最终证据）：
```text
python GroupAssignment_FinancialDataAnalysis-main/Final_Project/agents/verify_event_agent.py
  -> SUMMARY: 54 PASS / 0 FAIL / 54 checks (默认不嵌套回归)
python GroupAssignment_FinancialDataAnalysis-main/Final_Project/agents/selfcheck_data_tools.py
  -> SUMMARY: 25 PASS / 0 FAIL / 25 checks
cd GroupAssignment_FinancialDataAnalysis-main/Final_Project
python agents/verify_data_tools.py
  -> SUMMARY: 84 PASS / 0 FAIL / 84 checks
python -m agents.selfcheck_data_tools
  -> SUMMARY: 24 PASS / 1 FAIL / 25 checks (F3)
```

---

## 4. 发现与需要的修复

### F1（低，非阻塞）`risk` 文本仍含静态默认/稳健性数字

- **问题**：`st_event_study` 的 `risk` 字符串使用 6 条固定叙述，其中有 `+1.96%`、`t=1.65`、`EV0306`、`6 个缺失`、`46 个`、`约 130 个交易日` 等默认/稳健性上下文数字；当 `window`/`weighting` 改为自定义时，这些叙述不随之重算，容易被误读为当前参数结果。
- **证据**：默认 risk 文本第 1 条包含“严格 1:3 子样本的 pre CAR 约 +1.96%（t=1.65）”；第 4 条包含“EV0306 的对照 300630.SZ，主窗口 6 个缺失对照单元-日，[-60,+60] 共 46 个”；第 6 条包含“约 130 个交易日”。
- **性质**：核心 `metrics` 全部实时重算、随参数变化，独立复核通过；上述只是 `risk` 说明文字，不影响结果正确性，故非阻塞。
- **需要的修复（建议 t10/did-analyst）**：将这些数字改为从当前样本/参数动态计算，或明确标注“默认匹配样本/稳健性上下文（不随当前 window 改变）”；也可将无法动态计算的句子移出当前 risk，引用 `e_analysis/robustness.md`。

### F2（低，非阻塞）TOOLS.md 其他章节的 7 行过时状态

- **问题**：如 §0.3 仍写“`st_event_study` 的底层脚本已实现并复核，**待封装 @tool**”；§3 开头仍写“目前还没有任何一个分析 Agent 被封装成 @tool”；§3.1 表仍写“**待封装 @tool**”；§5/§6 仍写“M2 目前只有 `st_event_study` 的底层脚本与结果”“4 个 Agent 的 @tool 封装/实现均未完成”等，共 7 行（65、814、823、1075、1097、1237、1249），与 §3.5/§7.3 的“已封装 @tool（t10）”矛盾。
- **证据**：`TOOLS.md` 行 65、814、823、1075、1097、1237、1249；t11 验收脚本输出 `stale status lines found: 7`。
- **需要的修复（建议 t6/t10 文档维护）**：同步这些状态行，至少明确“`st_event_study` 已封装 @tool（t10）；其余 3 个分析 Agent 待实现/封装”。§3.5/§7.3 本身已正确，t11 要求的两个章节通过。

### F3（中，非阻塞但建议提交前修复）t7 自检在包模式下仍断言 registry=17

- **问题**：`selfcheck_data_tools.py` 的 `test_contract_list` 断言 `len(TOOL_REGISTRY) == 17`。t10 已把 `st_event_study` 加入共享 `TOOL_REGISTRY`，现在总数为 18。直接运行 `python agents/selfcheck_data_tools.py` 时因导入回退（plain `data_agent`）仍为 17 而 PASS；但 `python -m agents.selfcheck_data_tools` 走 `agents/__init__.py`，registry=18，结果为 **24 PASS / 1 FAIL**（`TOOL_REGISTRY 应有 17 个工具，实际 18`）。
- **证据**：命令 `cd Final_Project; python -m agents.selfcheck_data_tools` → exit 1，`SUMMARY: 24 PASS / 1 FAIL / 25 checks`，失败项即上述断言；直接脚本与 t8 脚本内嵌 selfcheck 仍为 25 PASS / 0 FAIL。
- **影响**：不影响 `st_event_study` 的功能或结果，但回归脚本的稳健性受损；如果 CI/评审以包模式运行 t7 自检，会被误判为回归失败。
- **需要的修复（建议 t7 owner/captain 指派；t11 不改他人文件）**：将 t7 自检契约断言改为“17 个数据工具全部在 registry 中且可访问（子集检查）”，不要断言 registry 总数等于 17；或显式允许本项目的分析 Agent 并改为 18（未来再加 Agent 仍会再次失败，推荐子集检查）。修复后重跑 `python -m agents.selfcheck_data_tools` 与 `python agents/selfcheck_data_tools.py` 均应 25/0。

---

## 5. 复核边界

1. **自定义窗口的 p 值**：对 `(0,10)`、`(-5,20)`、equal 的 CAR/SE/t/n、DID、量能、pre CAR、DID n_obs 以及 `pre_wald` 做了独立或参考核对；自定义窗口的 `p_value`/`ci95` 未单独从头重算（默认/等权 p 已对 `did_results.json` 全精度核对，t 已独立核对）。
2. **`pre_wald_chi2/df/p`**：默认 inv_k 与 equal 值对 `did_results.json` 参考核对；`(0,10)`/`(-5,20)` 核对了其不随 window 变化（与 inv_k 默认一致），未在本脚本内重新估计 50 维联合 Wald 协方差（t4 已独立复核该底层）。
3. **`near_pre_mean_ar`**：核对为 `[-10,-2]` 逐日事件研究日均 AR 的均值（inv_k/equal 各自口径），独立重算一致；它不是 `did_results.json` 的 normalized near_coef_mean。
4. **其他 72 个 metrics 中的辅助键**：重点核对了任务要求的主指标、等权/窗口、DID、量能、pre/近事件、样本计数与 pre_wald；未对每个别名键单独列出，但别名与主键一致（如 `abnormal_log_volume` 与 `log_vol_0_p20_inv_k`）。
5. **`did_results.json` 仅参考**：默认/等权对账使用它作为第二参考；独立重算全部来自 DB + matched.csv，未用其作为自定义窗口或独立期望值来源。
6. **未运行 t10 自带自检**：本次以独立脚本为准；t10 依赖说明中的 selfcheck 8/8 未作为验收证据（仅 t7/t8 回归按要求运行）。
7. **本报告未修改 t10 文件**；F1/F2/F3 均需 owner/captain 决定是否修复。F3 修复后建议再跑一次 `python -m agents.selfcheck_data_tools` 和本验收脚本确认。

---

## 6. 复现与产物

- 独立验收脚本：`agents/verify_event_agent.py`（默认 54 checks，约 20–40s；`--regression` 可选，会再跑 t7/t8，较长）。
- 报告：`agents/event_agent_verify.md`（本文件）。
- 验收期间仅新增这两份文件；t10 的 4 个文件、`data_agent.py`、`tool_runtime.py`、`verify_data_tools.py`、`data_tools_verify.md` 未被修改；`market.duckdb`、`e_analysis/` 只读。
- 回归命令与结果见第 3.8 节；包模式 F3 通过 `python -m agents.selfcheck_data_tools` 复现。

**最终判定：PASS（st_event_study 通过独立验收）；3 项非阻塞发现（F1/F2 低、F3 中）。**

---

# t12–t14 复核（修复验收追加）

**复核对象**：t12（F1：risk/conclusion 文本）、t13（F2：TOOLS.md 状态；F3：t7 自检子集断言）。
**复核日期**：2026-12-15。
**复核范围**：F1 五种指定情形的文本与 metrics 一致性；F2 全文残留与状态一致性；F3 五条既有验证命令；只读与副作用。
**结论**：**F1 / F2 / F3 全部修复通过；无阻塞问题；`st_event_study` 可交付。**

> 本次新增复核脚本 `agents/verify_t14_fixes.py`（50 checks），并因 t12 把 t10 自检从 8/8 增加到 9/9，将 `agents/verify_event_agent.py` 的 §3.5 状态断言由“8/8”更新为“接受 9/9（兼容 8/8）”；其 54 checks 仍全部 PASS。未修改 t12 的 `analysis_agents.py`/`selfcheck_e_agent.py`、t13 的 `selfcheck_data_tools.py`/`TOOLS.md`，未修改 `data_agent.py`/`verify_data_tools.py`，未修改 DB/e_analysis。

## 1. F1（risk/conclusion 文本随本次参数）— PASS

复核脚本调用 `st_event_study` 五种指定情形，并额外包含 `window=(-5,20)`：

| 情形 | 参数 | 结果 |
|---|---|---|
| 默认 | `weighting="inv_k", window=(-1,20)` | PASS |
| 等权 | `weighting="equal"` | PASS |
| 自定义窗口 | `window=(0,10)` | PASS |
| 关闭 DID | `include_did=False` | PASS |
| 关闭量能 | `include_volume=False` | PASS |
| 附加 | `window=(-5,20)` | PASS |

每个情形都从本次返回的 `metrics` + `params` 独立重建预期文本，逐字核对：

- `conclusion` 与当前 `metrics`/`params` **逐字一致**（ATT、SE、t、p、窗口、weighting、pre CAR；DID/量能仅在对应 include 为 True 时出现；`include_did=False` 的结论无 DID/双向固定效应，`include_volume=False` 的结论无异常 log/log 成交量/log 换手/量能）。
- `risk[0]` 与当前 `pre CAR / SE / t / p`、当前 weighting 的联合 Wald χ²(df)、当前 `near_pre_mean_ar`、当前窗口 `[lo,hi]` 的 ATT 及其 t **逐字一致**；默认值不再是固定模板：默认 `-23.696% / 77.29`、equal `-23.618% / 80.19`、`(0,10)` `-23.457% / 77.29 / 面板[-1,10]`、`(-5,20)` `-25.590%`。
- 其余 risk 项分别核对当前动态事实：`n_events`/`events_file_rows`、`n_controls`/`control_symbols`、k 分布、当前 weighting、当前行业数；并逐项确认静态事实有标注：
  - T-1 全停牌条：“T-1 全停牌（默认匹配样本（matched.csv）事实，非本工具重新判定）”；
  - 对照退市删失条：“默认匹配样本（matched.csv）事实：……”；
  - 交易制度条：“交易制度事实（非本次估计结果）：……”。
- `risk` 六条**完全不描述 DID 或量能结果**（所有情形均通过）；因此 `include_did=False`/`include_volume=False` 不存在“未返回指标仍被描述”的情况。
- 所有文本不含旧静态数字：`+1.96%`、`t=1.65`、`6 个缺失`、`46 个`、`130 个交易日`、`EV0306`、`5 个缺失` 均 0 命中。
- 默认专属数值未泄漏到 equal / `(0,10)`：equal 文本不含默认 ATT `-23.696%`、pre `+3.610%`、DID `-1.207%`、量能 `-0.282`、Wald `77.29`、`inv_k`；`(0,10)` 文本不含默认窗口 `[-1,+20]`、ATT `-23.696%`、DID `-1.207%`、量能 `-0.282`、换手 `-0.251`。
- `risk` 仍为 6 条字符串、`conclusion` 非空；无 DID/量能文本泄漏。

**证据**：`python agents/verify_t14_fixes.py` → `SUMMARY: 50 PASS / 0 FAIL / 50 checks`（run2；run1 仅因复核脚本自检把 TOOLS 的通用“已实现/待实现”说明误识别为 st_event_study 待实现，已修正该误报）。F1 部分在 6 个情形的 `risk[0]`/conclusion 精确比对、风险前缀与禁用词检查中全部 PASS。

## 2. F2（TOOLS.md 状态同步）— PASS

以下检查均在当前 `agents/TOOLS.md` 上执行：

| 检查 | 结果 |
|---|---|
| “待封装”残留 | 0 |
| “未完成”/“均未完成”残留 | 0 |
| “目前还没有任何一个分析 Agent 被封装”/“M2 目前只有”/“封装后须复现”/“新 Agent 名拟为” | 均 0 |
| 旧的 `8/8` 自检计数 | 0；`9/9` 出现 4 次（§3.5 状态、t12 说明、§7.3） |
| `TOOL_REGISTRY` 当前 18 项（17 数据工具 + 1 分析 Agent） | 9 行；未发现“当前共 17 项/当前 17 项”的相反表述 |
| st_event_study 状态 | 行 3/65/814/884/1077/1099/1109/1131/1191/1241/1253 一致写“已封装 @tool（t10），t11 独立验收 PASS（54/54），t12 修复 F1 文本” |
| M2 状态 | “M2 目前仅 st_event_study 已封装 @tool”，`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现；“其余 3 个待实现”；无“4 个 Agent 均未完成/均未实现”的相反表述 |
| 反向扫描 | 对 `st_event_study…待实现/未实现/待封装/未完成` 及反向顺序逐行扫描，排除含“已封装/已完成”的说明行后为空；无自相矛盾 |

**结论**：t13 已清除旧状态并统一说明；TOOLS 当前 140,175 字节（t13 交付）。F2 PASS。

## 3. F3（修复后回归）— PASS

从 `Final_Project` 运行：

| 命令 | 结果 |
|---|---|
| `python agents/selfcheck_data_tools.py` | **25 PASS / 0 FAIL / 25**，exit 0，33.40s（契约项已为“17 个数据工具均为 @tool 且已注册（子集断言，不依赖 registry 总数）”） |
| `python -m agents.selfcheck_data_tools` | **25 PASS / 0 FAIL / 25**，exit 0，33.84s（包模式 registry=18 通过） |
| `python agents/verify_data_tools.py` | **84 PASS / 0 FAIL / 84**，exit 0，127.1s；内嵌 selfcheck 两次均 25 PASS / 0 FAIL |
| `python agents/selfcheck_e_agent.py` | **9 PASS / 0 FAIL / 9**，exit 0，17.10s（含第 9 项 risk/conclusion 文本跟随参数） |
| `python agents/verify_event_agent.py` | **54 PASS / 0 FAIL / 54**，exit 0，29.8s（t11 验收脚本；已更新 §3.5 自检断言为接受 9/9） |

- t7 直接脚本与包模式均通过，F3 的原 `TOOL_REGISTRY 应有 17 个工具，实际 18` 断言已修复；t8 验收脚本仍 84/84。
- t10 自检 9/9，t11 验收 54/54；t12 新增第 9 项后 t11 验收脚本的 §3.5 自检计数断言曾需从 8/8 同步为 9/9（本次已改，见上）。
- 运行这些脚本时会生成 t7 cache CSV；命令间已清空，t8 与 t11 的只读/cache 检查最终通过；当前 `agents/cache` 为空。

## 4. 只读、副作用与总体结论

- 在 F3 全部命令前后（以 `%TEMP%\e_verify_t14\baseline.json` 为基线）核对：`market.duckdb` 的 sha256、size、mtime 均相同；`e_analysis/` 31 个文件的 hash/mtime/size 全部相同；8 个关键 agents 文件（t12/t13 的 4 个及 data_agent/tool_runtime/verify_data_tools/__init__）hash 相同；cache 为空。
- t14 复核脚本自身的内存/文本检查前后也核对：DB/e_analysis 不变；cache 空。
- 未新增阻塞发现；t11 报告中的 F1/F2/F3 均在本节关闭。`analysis_agents.py`、`selfcheck_e_agent.py`、`selfcheck_data_tools.py`、`TOOLS.md`、DB、e_analysis 在本轮复核中未被修改。

**t12–t14 最终判定：PASS — F1/F2/F3 全部修复并通过独立复核；无阻塞问题；可交付。**
**本轮交付/复核产物**：`agents/verify_t14_fixes.py`（50 checks）、`agents/event_agent_verify.md`（本节追加）；`agents/verify_event_agent.py` 仅做 9/9 自检计数断言同步（54 checks 仍 PASS）。
