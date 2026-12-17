# t39 独立验收：5 个补充事件 @tool 分析 Agent（registry 24 / E Agent 7）

**验收对象**：t38 新增的 `suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`；公共 `TOOL_REGISTRY` 19→24、E 分析 Agent 2→7；以及因此失效的旧验收断言。
**日期**：2026-12-15。**验收人**：verifier（t39，attempt 1）。**DB**：`C:\Users\86135\Desktop\第二次小组作业\market.duckdb`（`MARKET_DB`，只读；sha `c6d739110fdd73ff…`）。
**总体判定：PASS — 5 个补充事件 Agent 与 registry 24/7 适配通过；无 blocker，可交付。** 未发现数值/实现阻塞问题；仅保留既有低风险说明（t33 N1 泛称 `e_analysis/extra_*`）与性能注意（5 个默认冷调用约 84s）。

**本轮产物**：`agents/checks/selfcheck_extra_agents.py`（19/0）、`agents/checks/verify_extra_agents.py`（28/0）、本报告。只改 agents/checks 下验收脚本/报告；未改 t38 实现/文档、e_analysis 结果、C、DB。

---

## 1. Registry / Agent 新事实 — PASS

- `len(TOOL_REGISTRY)==24`；17 数据工具 + 7 E 分析 Agent。
- 7 个 E Agent：`st_event_study`、`st_exit_study`、`suspend_resume_study`、`limit_up_study`、`limit_down_study`、`extreme_up_study`、`extreme_down_study`。
- 5 个新工具均可调用、从 `agents` 导出；`agents/__init__.py` 不包含 `analysis_agents_c` / `c_analysis`，C 3 Agent 仍未自动注册；registry 中无 C Agent 名称。
- 文档：`TOOLS.md`/`README.md` 均写 24 工具、7 E Agent、5 个新名字和 5 个默认文件（TOOLS §3.6.2 表；README §2.4 指向 TOOLS）；无“补充事件非 @tool / registry 19”的旧表述。

## 2. 5 个默认调用 — PASS（默认窗口 `(-1,20)`）

每个工具默认调用均返回严格 7 字段，`universe` 为非空 `list[str]`（组内 universe 2324/4840/4701/3814/2931），metrics 全有限，`params` 默认文件/event_group 正确，conclusion/risk 非空。

| Agent | event_group | 默认 ATT (`att_car_m1_p20`) | DID (`did_coef`) | log_vol[0,+20] | log_turn[0,+20] | 默认耗时 |
|---|---|---:|---:|---:|---:|---:|
| `suspend_resume_study` | suspend_resume | +0.05944228949663919 | +0.002234178635198207 | +0.3778638883935157 | +0.36930232238080274 | 10.46s |
| `limit_up_study` | limit_up | +0.09854442673965917 | +0.004443704634225469 | +0.5002329081475635 | +0.5011739171719407 | 20.58s |
| `limit_down_study` | limit_down | −0.07689600395809165 | −0.0059166550191761 | +0.15265406737933493 | +0.1574639901558299 | 20.92s |
| `extreme_up_study` | extreme_move_pos | +0.1268323134685651 | +0.0028971425056169195 | +0.46000131434374203 | +0.44117958854127926 | 17.95s |
| `extreme_down_study` | extreme_move_neg | −0.06128062306578761 | −0.0039672577937652 | +0.09749515632007769 | +0.09309912549740304 | 12.84s |

- 上述 ATT/SE/t/p、did_coef/se/t/p/n_obs、log_vol/log_turn（含 SE/t）与 `e_analysis/results/extra_results.json` 对应组的字段全部一致（**≤1e-9**）；`selfcheck_extra_agents` 19/0（84.2s），`verify_extra_agents` 28/0（128.2s）。
- `verify_extra_agents` 对默认的 15 个指标逐项断言并在失败时列出 diffs；无差异。

## 3. 真实窗口 / 参数行为 — PASS

- **窗口真实重算**（`verify_extra_agents` 独立调用工具）：`suspend_resume_study` `(0,5)/(0,20)/(1,20)` 分别得到 ATT +0.06444599937684245 / +0.06210837905268325 / +0.02210036650054682；`limit_up_study` 同窗口 +0.10851532415028789 / +0.09612859371739095 / +0.0022466079742290146；att/SE/t 与 `extra_results` 对应 `att_car_0_p5`/`att_car_0_p20`/`att_car_1_p20` 一致。
- **equal**：`suspend_resume_study(weighting="equal")` 的 ATT +0.05937664578949096 = `extra_results.att_car_m1_p20_equal`；`att_car_20_equal` 同值。
- **include_did=False**：`did_*` 指标消失，ATT 不变；**include_volume=False**：`log_vol/log_turn` 指标消失，ATT 不变。
- **错误路径**：非法 weighting、非法 window（`(5,-1)`、`(0,61)`、`"bad"`）、不存在 events/matched 文件均返回 `{"error":...}`，6/6 不抛异常。
- 未对 `window` 做额外 ST 主工具约束；t38 补充层允许 `lo>0`（`(1,20)` 实测通过）。

## 4. 旧断言更新 — PASS

- `verify_t14_fixes.py`：analysis 集合改为 7 E Agent、registry=24、TOOLS `24 项 / 17 数据工具 + 7 分析 Agent`、`7 E Agent 已封装`、C 显式 import 未注册；self-contradiction 检查跳过含“7 个 E Agent”的说明行；t17 状态兼容 `已封装（t17）`；53/0。
- `verify_still_st.py`：registry 24/7；TOOLS §3.6.1 `registry 仍为 24`；t20 仍未注册；t18 PASS 计数改为 ≥5（t38 后为 8）；53/0。
- `verify_exit_agent.py`：registry 24 + 5 新 Agent 注册；TOOLS 7 Agent/24 项状态；92/0。
- `selfcheck_exit_agent.py`：registry 24 + 7 E Agent 集合；TOOLS `registry 24`；contract 测试通过（`registry=24 (7 E Agents)`）；**完整 9 项未重跑**（其中 st_event 回归在当前环境约 10 分钟，任务允许跳过最慢项）；`verify_exit_agent` 92/0 已覆盖摘帽默认值。
- `verify_final_e.py`：registry 24 / 7 Agent；t18 PASS 计数 ≥5；16/0。
- `verify_extra_results.py`：TOOLS §3.6.2 + README 改为 5 个补充 Agent 均为注册 `@tool`、24/7；README/TOOLS 路径与计数；53/0（含既有 N1 低风险泛称路径说明）。
- `verify_event_agent.py` 无 registry 总数旧断言，新 registry 下 54/0。

## 5. 回归汇总 — PASS

| 命令 | 结果 | 耗时 |
|---|---|---:|
| `python agents/checks/selfcheck_extra_agents.py` | **19/0** | 84.2s |
| `python agents/checks/verify_extra_agents.py` | **28/0** | 128.2s |
| `python agents/checks/selfcheck_data_tools.py` | **26/0** | 30.8s |
| `python agents/checks/verify_data_tools.py` | **86/0** | 96.9s |
| `python agents/checks/selfcheck_e_agent.py` | **9/0** | 17.1s |
| `python agents/checks/verify_event_agent.py` | **54/0** | 26.3s |
| `python agents/checks/verify_exit_agent.py` | **92/0** | 22.8s |
| `python agents/checks/verify_still_st.py` | **53/0** | 8.5s |
| `python agents/checks/verify_t14_fixes.py` | **53/0** | 12.9s |
| `python agents/checks/verify_final_e.py` | **16/0** | 4.6s |
| `MARKET_DB=... python agents/checks/verify_extra_results.py` | **53/0**（既有 N1 低） | 76.4s |
| `MARKET_DB=... python e_analysis/scripts/verify_extra.py` | **45/0** | 11.3s |

- `selfcheck_exit_agent` 完整 9 项未重复等待（见上）；`verify_exit_agent` 92/0 已覆盖摘帽默认值。补充 5 工具专项 19/0 + 28/0 全部 PASS。
- 5 个默认冷调用总耗时 84.2s（单工具 10.46/20.58/20.92/17.95/12.84s）；verify 额外窗口/参数总计 128.2s。性能高于 t38 自测（约 87s）但未超时，属于大事件表冷加载成本。

## 6. 只读 / 文件 hash

- DB：size 1,329,082,368、sha `c6d739110fdd73ff…`，前后不变。
- e_analysis：115 文件 hash/mtime 前后不变（t38 新增 5 Agent 未改旧结果；`verify_extra` 重写 `extra_verification.md` 字节相同、mtime 已恢复）。
- C：44 个 `c_analysis` 内容文件 + `analysis_agents_c.py` 未改（基线期间出现的 `c_analysis/scripts/__pycache__/c_core...pyc` 已清理；内容文件 44 个 hash 一致）。
- 主要文件 hash（sh256 前缀）：`analysis_agents_extra.py` `fe5423bd7caea66b`、`analysis_agents.py` `8a9ebdba3cec33ba`、`__init__.py` `817c4c2b3e79742a`、`TOOLS.md` `a231288aeb7b8f40`、`e_analysis/README.md` `09c0b416f077b7f4`。
- cache 空；`__pycache__` 已清理。

## 7. 发现与最终判定

- **无 blocker**。未发现 5 个 Agent 的默认/窗口数值、参数行为、registry/docs 与 C 非自动注册异常。
- **既有低风险 N1（t33/t35 遗留，非 t38 新增）**：README/TOOLS 各 1 次泛称 `e_analysis/extra_*`；按递归 wildcard 可解析，不含具体旧文件路径；不影响新 Agent。
- **性能注意**：5 个默认冷调用约 84s（limit_up/down 约 21s/工具）；`verify_extra_agents` 128s。非 blocker。

**最终判定：PASS — 5 个补充事件 @tool 与 registry 24 / E Agent 7 适配通过；新增专项 19/0、28/0；旧回归全部通过（selfcheck_exit 完整 9 项按允许跳过，contract 已通过）；无 blocker，可交付。**
