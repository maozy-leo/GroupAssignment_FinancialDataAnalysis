# 金融数据分析智能体系统评估报告（`eval_report.md`）

## 1. 评估概述与运行环境

- **评估时间**：2026-12-21 19:17:20
- **运行模式**：离线无 Key 降级模式（RESEARCH_OFFLINE=1）（无 API Key 降级 / 本地规划与本地报告链路）
- **数据底座**：本机只读 DuckDB 沪深 A 股全市场日频行情库（`database/market.duckdb`，含 `prices`、`fundamentals`、`stock_names` 三表）
- **测试用例规模**：共 **13 条**（含 9 条跨选题金融分析用例 + 4 条边界与容错拦截用例，覆盖基线、主选题 C、扩展选题 E 以及 B/D 扩展能力）
- **评估脚本**：`eval/run_eval.py`（端到端调用与网页看板一致的 `ChatService` 编排与工具层，使用独立沙箱工作区确保可复现）

## 2. 核心量化评估指标汇总

| 评估维度 | 指标定义 | 实测结果 | 目标底线 | 状态 |
| --- | --- | ---: | ---: | :---: |
| **端到端用例通过率** | 路由、指标、数值合理性与容错全部通过的比例 | **13/13 (100.0%)** | ≥ 85% | ✅ |
| **工具/Agent 路由准确率** | 实际调用工具完整命中预期核心工具链的比例 | **13/13 (100.0%)** | ≥ 90% | ✅ |
| **核心指标完整与有限率** | 必备指标齐全、无 `NaN`/`inf` 且落入金融合理区间的比例 | **13/13 (100.0%)**（无非有限值 9/9） | 100% 有限 | ✅ |
| **报告数字保真率** | 底层工具 JSON 标量指标与最终 Markdown 报告原文一致的比例 | **80/80 (100.0%)** | ≥ 95% | ✅ |
| **边界与非法输入拦截率** | 非法代码、空输入、日期倒挂、未接入模型等场景给出可读提示的比例 | **4/4 (100.0%)** | 100% | ✅ |
| **单次端到端平均耗时** | 含数据冻结、算法计算、本地复核与报告渲染的平均耗时 | **1.21 秒** | — | ℹ️ |

## 3. 全量测试用例执行明细

| 用例 | 选题 | 运行状态 | 实际调用工具链 | 数字核验 | 耗时(s) | 结果 | 备注 |
| --- | --- | --- | --- | :---: | ---: | :---: | --- |
| E01 | 基线 | `succeeded` | `prepare_dataset`, `inspect_dataset`, `analyze_stock` | 5/5 | 0.98 | ✅ PASS | 全部校验通过 |
| E02 | C | `succeeded` | `prepare_dataset`, `inspect_dataset`, `backtest_strategy`, `transaction_cost_test` | 10/10 | 0.87 | ✅ PASS | 全部校验通过 |
| E03 | C | `succeeded` | `prepare_dataset`, `inspect_dataset`, `compare_strategies`, `parameter_sensitivity` | 8/8 | 0.80 | ✅ PASS | 全部校验通过 |
| E04 | C | `succeeded` | `prepare_dataset`, `inspect_dataset`, `train_predictor`, `evaluate_predictor` | 12/12 | 0.74 | ✅ PASS | 全部校验通过 |
| E05 | C | `succeeded` | `prepare_dataset`, `inspect_dataset`, `compare_tree_models`, `tree_probability_calibration` | 8/8 | 3.63 | ✅ PASS | 全部校验通过 |
| E06 | E | `succeeded` | `event_study` | 5/5 | 1.05 | ✅ PASS | 全部校验通过 |
| E07 | E | `succeeded` | `detect_events`, `get_event_features`, `match_controls`, `matched_event_study`, `summarize_event_windows`, `estimate_matched_did` | 18/18 | 5.10 | ✅ PASS | 全部校验通过 |
| E08 | B | `succeeded` | `prepare_dataset`, `inspect_dataset`, `evaluate_allocation` | 5/5 | 0.69 | ✅ PASS | 全部校验通过 |
| E09 | D | `succeeded` | `prepare_dataset`, `inspect_dataset`, `diagnose_time_series`, `forecast_volatility` | 9/9 | 1.44 | ✅ PASS | 全部校验通过 |
| E10 | 边界容错 | `failed` | — | N/A | 0.21 | ✅ PASS | 拦截提示：研究未完成。检查行情质量，冻结股票池与样本期。2024-01-01 至 2025-12-31 无行情的标的有 999999.SH |
| E11 | 边界容错 | `failed` | — | N/A | 0.01 | ✅ PASS | 拦截提示：研究问题应为 1 到 4000 字 |
| E12 | 边界容错 | `failed` | — | N/A | 0.10 | ✅ PASS | 拦截提示：研究参数未通过校验。start=2025-12-31 不能晚于 end=2024-01-01 |
| E13 | 边界容错 | `failed` | — | N/A | 0.10 | ✅ PASS | 拦截提示：研究未完成。离线树模型支持决策树、随机森林与 GBDT，其他模型请使用在线研究 |

## 4. 报告数字保真抽查摘要

本次评估从全部正常金融分析用例中自动抽取了 **80 个关键数值指标**，逐一与最终生成的 Markdown 报告正文进行比对，命中 **80 项**（保真率 **100.00%**）。完整逐项台账见同目录 [`number_check.md`](number_check.md)。下表节选部分跨选题核心抽查样本：

| 用例 | 工具 | 指标键 | 底层计算值 | 报告展示值 | 核验状态 |
| --- | --- | --- | ---: | ---: | :---: |
| E01 | `analyze_stock` | `total_return` | -0.14226 | -14.23% | ✅ 一致 |
| E01 | `analyze_stock` | `ann_vol` | 0.228912 | 22.89% | ✅ 一致 |
| E01 | `analyze_stock` | `max_drawdown` | -0.272812 | -27.28% | ✅ 一致 |
| E01 | `analyze_stock` | `n_days` | 485 | 485 | ✅ 一致 |
| E01 | `analyze_stock` | `cagr` | -0.0766371 | -7.66% | ✅ 一致 |
| E02 | `backtest_strategy` | `annual_return` | -0.0732518 | -7.33% | ✅ 一致 |
| E02 | `backtest_strategy` | `sharpe` | -0.6938 | -0.6938 | ✅ 一致 |
| E02 | `backtest_strategy` | `max_drawdown` | -0.184023 | -18.40% | ✅ 一致 |
| E02 | `backtest_strategy` | `cost_total` | 0.01 | 1.00% | ✅ 一致 |
| E02 | `backtest_strategy` | `turnover_total` | 10 | 10.0000 | ✅ 一致 |
| E02 | `backtest_strategy` | `n_days` | 485 | 485 | ✅ 一致 |
| E02 | `backtest_strategy` | `total_return` | -0.136197 | -13.62% | ✅ 一致 |

## 5. 失败/边界案例分析与系统改进计划

### 5.1 边界场景与实测局限剖析

本次 13 条自动化测试在离线降级模式下全部通过，但在设计与压测过程中暴露出三类典型的工程边界与金融分析局限，已纳入后续迭代清单：

### 5.3 核心问题定位与改进方案

1. **离线规则路由的复合词耦合问题**：在 `orchestration/design.py` 中，离线规划器依赖正则关键词识别意图（例如同时出现「敏感」与「成本」时，为避免将「成本敏感性」误判为「参数敏感性」，规则排除了 `parameter_sensitivity`）。
   - **改进方案**：将复合意图拆解改为显式短语匹配（「参数敏感性」独立匹配，不因同句出现「成本」被屏蔽），并在网页侧补充意图解析回显，允许用户运行前确认拟调用工具。
2. **离线模式对非内置模型的边界限制（对应 E13）**：当用户请求未预置算法（如 XGBoost、自定义因子公式）时，无 Key 离线模式会主动拒绝并提示切换在线研究；而在在线模式下接入轻量模型（如 DeepSeek）生成复杂参数时偶发格式或逻辑失误。
   - **改进方案**：在现有本地硬核验（`market_validation.py`）与本地确定性填表（`report_tables.py`）之上，对在线模型的工具参数增加 Pydantic 自动重试与中文错误回灌机制，进一步压低大模型调用低级错误率。
3. **单次评估的时间与样本权衡（对应 E07）**：全市场事件研究与 1:2 倾向得分匹配在大样本下计算耗时显著上升，本次评估通过 `sample_limit=60` 平衡了回归测试速度与代表性。
   - **改进方案**：在 `eval/` 中区分「快速回归集（CI，约 1 分钟）」与「全样本复算集（对照 `notebooks/04–12` 全量事件）」，并在正式研究结论中固定使用全量样本与多窗口安慰剂稳健性检验。

## 6. 复现方式

在 `Final_Project/` 目录下激活项目 Python 环境并确保 `database/market.duckdb` 就绪后，执行：

```bash
RESEARCH_OFFLINE=1 python eval/run_eval.py
```

如需在配置好 DeepSeek API Key 后对比在线模式评估表现，可附加 `--online` 参数运行。
