# t18 独立验收：`st_exit_study` @tool（摘帽第二 E Agent）与 t16 摘帽结果

**被验收对象**：`GroupAssignment_FinancialDataAnalysis-main/Final_Project/agents/analysis_agents.py` 的 `@tool st_exit_study`（t17 封装）；t15 摘帽事件/PSM 匹配与 t16 摘帽估计结果（`e_analysis/exit_*`、`E_报告_摘帽.md`）。
**验收日期**：2026-12-15。
**验收范围**：契约、默认复现、参数真实性（equal/(0,10)/(-5,20)/include 标志）、错误处理、只读与副作用、性能、TOOLS.md 同步、旧工具回归；另按 captain 要求动态更新 `verify_t14_fixes.py`。
**验收人**：verifier（t18，attempt 1）。

**总体判定：PASS（通过独立验收）；发现 1 项低严重度文档后续项（F1：TOOLS 仍写“t18 待独立验收”），不阻塞交付。**
**本轮产物**：`agents/verify_exit_agent.py`（92 PASS / 0 FAIL）、`agents/exit_agent_verify.md`（本文件）；按 captain 要求更新 `agents/verify_t14_fixes.py`（由 47 PASS / 3 FAIL 修为 53 PASS / 0 FAIL）。未修改 t15/t16/t17 文件、DB 或 e_analysis 旧文件。

---

## 1. 结论摘要

- `agents.analysis_agents.st_exit_study` 存在、`@tool` 注册；`TOOL_REGISTRY` 当前 **19** 项 = 17 数据工具 + `st_event_study` + `st_exit_study`；`from agents import st_exit_study` 可用；签名、docstring、默认使用 `matched_exit.csv` 主样本（不是 `matched_exit_st*`）均符合 TOOLS §3.6。
- 默认输出严格 7 字段；`agent="st_exit_study"`、`as_of="2026-12-11"`；`universe` 为 **690** 个排序 `list[str]`；**116** 个 finite metrics 的键集合和逐项数值与 t16 `e_analysis/exit_results.json` **全精度 ≤1e-9**；`n=229/586/224/815` 与 t15 匹配一致；`conclusion`/`risk` 为摘帽口径（6 条 risk）。
- **独立重算**：用本脚本自己的 duckdb/numpy/pandas 代码从 `market.duckdb + events_exit.csv + matched_exit.csv` 重算事件层 CAR/SE/t、等权、pre、双向 FE DID、量能、事件研究 raw/normalized AR、参考日、近事件前、raw/归一化 Wald、样本/事件日事实；默认 **111 个可独立计算的键全部与工具一致**（其余 5 个为 CI 边界/工具别名类键；默认 116 个键已与 t16 exit_results 全量直接对账）。默认独立主值：ATT=+0.056717167302、SE=0.028632863947、t=1.980841574467、p=0.048837937404、DID=+0.005390281428/日、DID SE=0.001530343932、pre CAR=+0.003232181、raw pre Wald=65.830157660（p=0.065975899）、event-day raw AR=+0.049053497、T-1 参考日 AR=-0.010160486、log volume=0.782443804、log turnover=0.797229625、n_oneprice=32、n_extreme=5；均与工具/exit_results 一致。
- **参数真实性**：equal、`window=(0,10)`、`(-5,20)`、`include_did=False`、`include_volume=False` 的 ATT/SE/t/n、equal、pre、DID、量能、事件研究 Wald/AR、样本事实全部独立重算通过；`window` 没有偷换；`did_window` 在 `(0,10)` 自动取 `[-1,10]`；`(0,3)` 的 5 日量能门槛正确。
- **错误处理**：35 个非法/异常用例全部返回 `str` + 合法 JSON + `{"error": ...}`，0 裸异常（含 MARKET_DB 指向不存在 DB，恢复后默认调用成功）。
- **只读**：运行前后 `market.duckdb` 的 sha256/size/mtime 不变；`e_analysis/` **70** 个文件（含 t15/t16 全部 `exit_*` 新文件与旧文件）hash/mtime 不变；`agents/` 源文件/TOOLS 未变；无 `e_analysis/__pycache__`；`agents/cache` 空。t14 阶段基线中 31 个旧 e_analysis 文件与 DB hash 也仍一致。
- **性能**：默认冷调用 **6.568s**、热调用 **1.476s**；equal 1.152s、`(0,10)` 1.210s、`(-5,20)` 1.382s；全部远低于 60s。
- **文档**：TOOLS §3.6 签名/默认结果/主样本说明与实现一致；分析 Agent 已封装 2 个、registry 19；§3.5 `st_event_study` 状态未变。**F1（低）**：TOOLS 仍写 `t18 待独立验收`（本轮后应改为 t18 PASS）；属 t17 交付时的预期文本，非工具缺陷。
- **回归**：t7 自检直接/包模式 25/0；t8 验收 84/0；t10 自检 9/0；t11 验收 54/0；t14 审核脚本（已按 t17 状态动态化）53/0；t17 自检 9/0；全部 PASS。
- **t14 脚本更新**：`verify_t14_fixes.py` 原来在 t17 后为 47 PASS/3 FAIL（写死 registry=18、仅 1 个分析 Agent、旧 M2 文案）。已按 captain 要求改为动态读取：从 `selfcheck_data_tools.py` 解析 17 个数据工具，`analysis = TOOL_REGISTRY - data_tools`，断言集合恰为 `{st_event_study, st_exit_study}`、registry=19、等于数据∪分析；TOOLS 检查改为 19 项/2 分析 Agent；**现 53 PASS / 0 FAIL**。t14 报告中旧 50-check/registry=18 是 t14 时点记录，t17 后以本 t18 报告的 53/53 为准。

---

## 2. 默认主结果核对（t16 摘帽）

样本（t15）：`events_exit.csv` 350 事件；`matched_exit.csv` 229 事件 + 586 对照 = 815 行；224 个 treated-symbol 聚类；690 个唯一 symbols（`matched_exit` 主样本；未使用 `matched_exit_st*`）。

| 指标（默认 inv_k、[-1,+20]） | 工具 / t16 exit_results |
|---|---:|
| `att_car_20`（CAR[-1,+20]） | **+0.056717167302239704**（+5.672%） |
| `att_car_20_se` / `t_stat` / `p_value` | 0.02863286394697529 / 1.9808415744674808 / 0.04883793740443222 |
| `n_events` / `n_controls` / `n_symbols` / `n_obs` | 229 / 586 / 224 / 815 |
| `att_car_20_equal` | +0.05201086884011896 |
| `pre_car_m60_m11` | +0.003232180949072641 |
| `pre_car_m60_m11_equal` | +0.012131390121556854 |
| `did_coef` / `did_se` / `did_t` / `did_p` | +0.005390281428230209 / 0.0015303439317817936 / 3.5222679792994342 / 0.0005188597937923969 |
| `did_n_obs` | 17,930 |
| `did_coef_equal` / `did_se_equal` / `did_p_equal` | +0.004990886751692354 / 0.0013399712164563014 / 0.0002478422043482409 |
| pre 归一化 Wald χ²(50) / p | 117.58053978331131 / 2.2822094112554718e−07 |
| pre raw AR 水平 Wald χ²(50) / p | 65.83015765961775 / 0.06597589907438738 |
| T-1 参考日 AR（τ=-1） | -0.010160485813521244 |
| T-1 对照加权均值（-AR_ref） | +0.010160485813521244 |
| event-day raw AR（τ=0） | +0.04905349672628904 |
| event-day 归一化系数（相对 τ=-1） | +0.05921398253981028 |
| log 成交量 / log 换手 [0,+20] | +0.7824438036836006 / +0.7972296246381253 |
| T 日一字/接近涨停 / |ret|≥15% 极端 | 32 / 5 |
| 匹配率 / k 分布 | 65.4%（229/350）/ 1:36、2:29、3:164 |

- 工具默认 metrics 的 **116 键集合**与 `exit_results.json` 完全相同，逐项 diff 0（≤1e-9）；独立重算的 111 个键也与工具一致（见 `verify_exit_agent.py` 输出）。
- `n_events=229 / n_controls=586` 与 t15 `matched_exit.csv` 一致；`n_obs=815`、`n_symbols=224`、`universe=690`；`n_events_file=350`（events_exit）。
- `conclusion` 477 字符，含“在匹配样本内”“+5.672%”“+0.539%/日”“不是总体 ATE”“不主张绝对/无条件因果”，并明确提示 CAR 对 T 日一字涨停/极端复牌敏感；`risk` 6 条覆盖：raw/归一化 pre-trend 与参考日机制、极端事件敏感、T-1 全部停牌且 T 不是公告日、摘帽非随机、对照复用/退市删失、匹配率 65.4%。
- `params` 默认：`events_file="e_analysis/events_exit.csv"`、`matched_file="e_analysis/matched_exit.csv"`、`window=[-1,20]`、`did_window=[-1,20]`、`volume_window=[0,20]`、`pre_window=[-60,-11]`，`data_state="真实"`、`is_simulated=false`、`event_type` 含摘帽、`sample_counts` 与 t15 一致。

> 说明（非缺陷）：t17 的 `params` 结构相对 t16 `exit_results.json` 有工具化调整：新增 `include_did`/`include_volume`/`did_note`，`pre_trend_test` 直接给出本次 raw/normalized Wald 数值（t16 的 `pre_trend_tests` 是描述性字典），其余样本/定义字段一致。t18 的验收按任务书以 7 字段、metrics（116 项）和约定字段为准；如要求 `params` 也逐字节等同 t16，需另提 t17 owner 调整。

---

## 3. 参数真实性（独立重算）

| 调用 | ATT（请求 window） | SE | t | p | DID 窗口 / coef / SE / N | 量能 [0,hi]（log vol / log turn） |
|---|---:|---:|---:|---:|---|---|
| 默认 inv_k, (-1,20) | +0.056717167302 | 0.028632863947 | 1.980841574 | 0.048837937 | [-1,20] / +0.005390281 / 0.001530344 / 17,930 | +0.782443804 / +0.797229625 |
| equal, (-1,20) | +0.052010868840 | 0.028267895428 | 1.839927170 | 0.0671080216 | [-1,20] / +0.004990887 / 0.001339971 / 17,930 | equal +0.781268901 / +0.797881292 |
| inv_k, (0,10) | +0.063542564194 | 0.028325731639 | 2.243280597 | 0.0258616837 | [-1,10] / +0.009376892 / 0.002584210 / 9,780 | +0.928064680 / （同权重独立重算一致） |
| inv_k, (-5,20) | +0.060356947023 | 0.028517594944 | 2.116480971 | 0.0354124178 | [-5,20] / +0.002016923 / 0.001780789 / 21,190 | +0.782443804 / +0.797229625 |
| include_did=False | 同默认 ATT/SE/t/p | 同默认 | 同默认 | 同默认 | 无 did_* 键；`params.did_window=null` | 同默认 |
| include_volume=False | 同默认 ATT/SE/t/p | 同默认 | 同默认 | 同默认 | 同默认 DID | 无 log_vol/log_turn/abnormal_log_*；`volume_window=null` |

- 上述每一行的工具 metrics 与 `verify_exit_agent.py` 独立实现的全部可算键逐项一致（mismatches 为空）；包括 equal ATT/pre/DID/量能、两套事件研究序列、raw/normalized Wald、参考日/T 日 AR、near、所有计数。`pre_car_m60_m11` 不随 window 变化（inv_k +0.003232181，equal +0.012131390）；`pre` Wald 随 weighting 变（inv_k 117.580540 / 65.830158；equal 113.854778 / 63.899851）。
- `params.window` / `did_window` / `volume_window` / `pre_window` / `weighting` 与请求一致；`lo=0` 时 DID 自动改用 `[-1,hi]`；`(-5,20)` DID 使用 `[-5,20]`；`(0,3)` 且 `include_volume=True` 明确报错、`include_volume=False` 正常。
- 文本条件行为：`include_did=False` 时 conclusion/risk 不出现 DID/双向固定效应/did_*；`include_volume=False` 时不出现“异常 log/成交量/换手/量能/成交量与换手”；equal 不出现 `inv_k` 默认专属值；`(0,10)` 不出现默认窗口 `[-1,+20]`/默认 ATT 的文本泄漏。文本中的数字（ATT、SE、t、DID、pre、Wald、参考日、量能、样本数）均来自本次 metrics/params。
- 绝对路径/相对路径：默认调用在非 Final_Project cwd 解析成功（本脚本从工作区根调用）；输入路径按 `Final_Project` 解析；路径语义与 t11 相同。

---

## 4. 错误处理 — PASS

共 **35 个**非法/异常用例，全部返回可 `json.loads` 的 `{"error": "..."}`，0 裸异常：

| 组 | 用例数 | 覆盖 |
|---|---:|---|
| weighting 非法 | 5 | `"bad"`、`""`、`None`、`1`、`"EQUAL"` |
| window 格式 | 7 | 字符串、长度 1/3、浮点/bool、`None`、浮点二元组 |
| window 方向/范围/不含 0 | 6 | lo>hi、`<-60`、`>60`、`(1,20)`、`(-20,-1)` 等 |
| include 标志 | 6 | `"true"`/`1`/`None`、`"false"`/`0`/`None` |
| 文件不存在/目录 | 3 | events_exit/matched_exit 缺失、路径是目录 |
| 临时 CSV 异常 | 7 | 缺 event_date/缺 industry、空 events/matched（仅表头/0 字节）、events 缺一个 matched 事件、matched 日期不一致 |
| DB 不存在 | 1 | `MARKET_DB` 指向不存在文件（恢复后默认调用仍成功） |

临时文件在系统临时目录，用完自动删除；错误均在读文件/校验/DB/参数阶段发生，没有异常穿透。

---

## 5. 只读、副作用与性能 — PASS

- `market.duckdb`：运行前后 size/mtime/sha256 相同；且与 t14 阶段基线的 DB sha/size/mtime 仍相同。
- `e_analysis/`：当前 **70** 个文件（含 t15/t16 的 `exit_*`、`E_报告_摘帽.md`、`figures/exit_*.png`、以及旧 `events.csv`/`matched.csv`/`did_results.json` 等）在 t18 调用前后 hash/mtime/size 全部不变；无新增文件；无 `e_analysis/__pycache__`。t14 基线的 31 个旧文件 hash 仍逐个相同。
- `agents/`：除运行前的 `verify_exit_agent.py`/更新后的 `verify_t14_fixes.py` 外，t15/t16/t17 源文件、TOOLS、旧审核脚本未被调用修改；t18 脚本的 agents snapshot 前后相同（排除 `__pycache__`/cache）。
- `cache`：t18 调用前后均为空；回归命令运行产生的 4 个 t7 CSV 已在命令间清理；最终为空。
- 性能（最终脚本；单位秒）：默认冷 **6.568**、热 **1.476**；equal 1.152；`(0,10)` 1.210；`(-5,20)` 1.382；`include_did=False` 0.157；`include_volume=False` 1.119。均远低于 60s；冷调用波动约 5.4–6.9s，热调用约 1.1–1.5s。

---

## 6. 文档同步 — PASS（附 F1 低风险跟进）

- TOOLS §3.6：`st_exit_study` 签名/默认参数、`matched_exit.csv` 主样本（明确不使用 `matched_exit_st*`）、690 universe、229/586/224/815、默认 t16 结果、t17 状态与实现一致；`TOOLS` 全文已无 `待封装/未完成` 残留。
- `TOOL_REGISTRY` 当前 **19** 项（17 数据工具 + `st_event_study` + `st_exit_study`）；“分析 Agent 已封装 2 个”；`baseline_market`/`ma_backtest`/`ml_predict` 仍待实现；`st_event_study` 的 t10/t11 PASS/t12 F1 文本状态未变。
- **F1（低）**：TOOLS 多处（行 3/65/814/824/926/1111/1133/1136/1143/1165/1226/1276/1288 等）仍写 `t18 待独立验收`/`t18 待做`；本轮 t18 已独立验收 PASS，按流程应在 t18 结束后由 t17 文档维护更新为 t18 PASS（t18 本身不改 t17 文件）。该字段是 t17 交付时的预期状态，不影响工具结果。
- t14 报告中的 50-check/registry=18 是 t14 时点；t18 已将 t14 复审脚本动态化并得到 53/0（见 §7）。

---

## 7. 回归 — PASS

以当前状态（t17 后）运行，所有命令退出码 0：

| 命令（Final_Project 下） | 结果 |
|---|---|
| `python agents/selfcheck_data_tools.py` | **25 PASS / 0 FAIL / 25**，47.69s（直接模式） |
| `python -m agents.selfcheck_data_tools` | **25 PASS / 0 FAIL / 25**，48.55s（包模式 registry=19，通过子集断言） |
| `python agents/verify_data_tools.py` | **84 PASS / 0 FAIL / 84**，175.9s；内嵌 selfcheck 两次 25/0 |
| `python agents/selfcheck_e_agent.py` | **9 PASS / 0 FAIL / 9**，22.12s |
| `python agents/selfcheck_exit_agent.py` | **9 PASS / 0 FAIL / 9**，21.11s |
| `python agents/verify_event_agent.py` | **54 PASS / 0 FAIL / 54**，36.8s |
| `python agents/verify_t14_fixes.py` | **53 PASS / 0 FAIL / 53**，21.0s（t18 已按 t17 状态动态化） |
| `python agents/verify_exit_agent.py` | **92 PASS / 0 FAIL / 92** |

**t14 脚本动态化要点**（captain 要求）：不再写死 registry=18 / 仅 `st_event_study`。从 `selfcheck_data_tools.py` 解析 17 个数据工具名，令 `analysis = set(TOOL_REGISTRY) - data_tools`，断言 `analysis == {"st_event_study","st_exit_study"}`、registry=19 且等于 `data_tools ∪ analysis`；TOOLS 改为 19 项/2 个分析 Agent 状态、t17 `st_exit_study` 文档和 t18 待验收字段均纳入检查；`KEY_FILES` 增加 `selfcheck_exit_agent.py`。原 t17 后为 47/3，现为 53/0。

---

## 8. 复核边界

1. 默认 **116 个 metrics** 与 t16 `exit_results.json` 做全量直接对账（全部通过）；独立实现重算其中 **111 个可算键**（跳过 CI 边界等 5 个工具别名/区间键）。`ci95_low/high`、`did_ci95_low/high` 未独立重算，仅以 t16 JSON 直接对账。
2. 事件日 T 的一字/极端计数用独立 DB 查询 treated 事件当日 `high/low/adj_close` 计算（32/5），与工具及 t16 一致；`n_events_t_minus_2_tradable` 等 T-1/T-2 事实为独立 TRD 矩阵计数（227 等）。
3. 未重跑 t16 的 66 项稳健性/异质性/对比；t18 只独立验收工具和 t16 主结果、参数与诊断；稳健性数字只在 risk 中作为“t16 稳健性（本工具不重算）”定性引用。
4. `params` 结构相对 t16 的差异见 §2 说明；任务书要求的字段（window/did_window/volume_window/pre_window/weighting/include 标志等）与 metrics 均已核对。
5. 未运行 t19/t21 的“仍 ST 对照”匹配文件；默认明确使用 `matched_exit.csv` 主样本，`universe=690`。
6. t18 未修改 t15/t16/t17 文件；F1 的 TOOLS 状态更新留待 t17 文档 owner 在 t18 验收后同步。

**最终判定：PASS（st_exit_study 与 t16 摘帽主结果通过独立验收）；无阻塞问题；F1 低风险文档后续项。**
