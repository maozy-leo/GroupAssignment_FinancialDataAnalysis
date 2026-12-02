# 期末量化研究 Agent 系统设计

> 课程版本归档。当前股票研究系统见[衡序研究工作台](../StockResearch/DESIGN.md)。

系统支持组合配置、策略回测、时间序列预测。主选题为 **B 资产配置与组合管理**，C、D 各有独立研究入口，也参与同一个股债配置实验。用户可以用相同的请求、数据快照和交易规则复算报告，或修改一个参数观察结果如何变化。

## 1. 研究任务与默认实验

| 入口与任务 ID | 数据与默认评估期 | 实证问题与输出 |
| --- | --- | --- |
| **B 五股组合** `portfolio_comparison` | 五只股票周线、沪深 300 周度基准，2019-01-01 至 2024-11-03 | 104 周窗口、月度调仓、单资产上限 30%。比较等权与最大夏普的样本外净值，另在期末估计有效前沿、风险贡献及固定权重组合的 CAPM |
| **C 50ETF 策略** `strategy_backtest` | 50ETF 和沪深 300 日线，2025-01-02 至 2026-10-16 | 比较买入持有、20/120 双均线和滚动方向分类策略。默认逻辑回归，可选浅层决策树。给出方向预测的 AUC、F1 和三条策略的扣费表现 |
| **D 波动预测** `volatility_forecast` | 沪深 300 或 50ETF 日线，默认沪深 300，评估期同 C | 对价格及收益进行 ADF、KPSS、ACF 诊断。比较 GARCH 与滚动二阶矩的 90% 收益率预测区间，记录 AIC、条件波动率、覆盖率、宽度及最新预测 |
| **B 综合股债** `combined_allocation` | 50ETF 与政金债 ETF `511520.SH` 的共同日线，评估期同 C | 固定 60/40、滚动最大夏普、叠加波动约束、再叠加方向信号四组共用周度调仓、费用和成交日期 |

综合实验先以历史 120 条日收益优化股债权重。D 的权益波动预算将股票权重限制在“年化风险预算 ÷ 预测年化权益波动率”以内，再满足债券单资产上限。C 预测上涨概率低于阈值时，权益权重降到两资产约束允许的下限，释放的仓位转入债券。C 与 D 的风险输入对准成交后的五个交易日，实际净值按真实成交之间的持有期计算。比较表披露每次叠加相对上一组的扣费收益差。默认费率为单边 10 bp，年无风险利率研究假设为 2%。

## 2. 系统架构

```mermaid
flowchart LR
    Dash[Dash 表单与自然语言] --> Run[ResearchService]
    CLI[命令行和演示 Notebook] --> Run
    Run --> Repo[MarketRepository]
    Repo --> Store[(DuckDB 快照)]
    Run --> Recipe[四个预设研究任务]
    Recipe --> Fun[组合 策略 时序函数]
    Caller[Python 工具调用者] --> Tools[金融工具注册表]
    Tools --> Fun
    Fun --> Sim[统一回测与账本]
    Recipe --> State[(SQLite 运行状态与 CSV 表)]
    Sim --> Recipe
    State --> Report[模板或 DeepSeek 编排报告]
    Report --> Review[人工确认或退回]
    Review --> Dash
```

工作流通过 `agents.registry.execute_research` 运行完整研究。需要逐个选择、组合金融函数的调用者通过 `agents.tools.execute_tool` 传入具名表格引用。两条入口复用同一套 `analytics` 计算与回测逻辑。语言模型负责解析研究需求、选择报告重点，数值由 Python 工具产生。固定快照在本地运行，联网调用属于显式选择的功能。

## 3. 数据层与快照协议

| 数据来源 | 导入内容与处理 |
| --- | --- |
| 课程真实缓存 `price_matrix.csv` | 五股周频价格。周日作为周标签，保存原始缺价记录，对齐后取共同有效端点。质量摘要用可用的沪深 300 日线辅助辨认空周 |
| 课程真实缓存 `hw2_data/etf_510050_daily.csv` | 50ETF 前复权日线，保留开、高、低、收盘、成交量和成交额 |
| 组内 `Assignment1/data/data.duckdb` | 导入沪深 300、政金债 ETF 等日线及各期限国债收益率。周度 CAPM 将基准重采样至相同周标签，在共同端点求收益 |
| 课程模拟数据 | 在独立 `simulated_v1` 快照中保存；模拟研究的报告记录 `data_kind=simulated` |

市场快照为 `course_and_assignment1_v1`。数据库随项目交付。重建时，`data.ingest.ingest_snapshot` 核对输入校验值与转换版本，在事务中验证行情和主键、写入表及审计。相同输入可以重复导入。以同一个 ID 导入变化后的输入时返回冲突，调用者可为新版本选择新 ID。数据库结构如下。[SQL 定义](../FinalProject/data/schema.sql)

| 表 | 主键 | 主要内容 |
| --- | --- | --- |
| `data_snapshots` | `snapshot_id` | 数据类别、转换版本、来源校验值、创建时间 |
| `instruments` | `snapshot_id, instrument_id` | 名称、类别、价格口径、原生频率、来源 ID |
| `market_bars` | `snapshot_id, instrument_id, frequency, bar_date` | 行情日期、可用时间、收盘与可选 OHLCV 字段 |
| `yield_observations` | `snapshot_id, curve_id, tenor_years, observation_date` | 期限收益率小数值、观测日期、可用时间 |
| `ingestion_audit` | `snapshot_id, source_id` | 原始、接收、重复、缺失行数，覆盖区间与质量明细 |

`MarketRepository(database=...)` 默认打开 `FinalProject/group_finance.duckdb`。`catalog`、`resolve_instruments` 查询证券元数据。`load_bars` 返回长表，`align_observations` 按共同日期构造宽表。`prices(instruments, frequency, end, snapshot_id)` 返回以日期为索引、证券为列的收盘价 DataFrame，包含预热历史。`status` 披露来源、原生与共同区间、样本量和缺口，`load_yields(tenor_years, start, end, snapshot_id)` 返回 `observation_date, available_at, yield_decimal`。[数据仓库](../FinalProject/data/repository.py)

研究预设读取已登记快照，`access_mode=cache`，市场与模拟来源分别报告。请求允许模拟降级时，工作流可在沪深 300 真实价格查询因缺数失败时尝试独立模拟快照，运行状态保留原请求与实际请求。常规研究默认关闭模拟降级。需要检查在线行情时，`fetch_or_cache_closes` 调用已有的 `utils/findata_lib.py`，数据源失败时读取市场缓存并返回实际访问方式。[在线查询](../FinalProject/data/refresh.py)

## 4. 金融工具目录

`list_financial_tools()` 返回以下 13 个独立工具的名称、版本、说明及具体输入 JSON Schema。默认调用版本为 `1.0`。工具接受当前上下文的表格 ID，返回课程分析对象，并将输出 DataFrame 登记为新的 ID。单次调用可以指定 `as_of`，其值不得晚于研究请求的截止日。[金融工具注册表](../FinalProject/agents/tools.py)

| 工具 | 主要输入与结果 |
| --- | --- |
| `market_summary` | 收盘宽表 → 等额持有基线的区间收益、年化波动和最大回撤 |
| `optimize_portfolio` | 简单收益宽表、回看窗口、仓位上限、均值收缩与无风险利率 → 最大夏普与最小方差权重、有效前沿 |
| `analyze_portfolio_risk` | 价格、市场基准、优化权重表 → 波动贡献、风险份额、个股与组合 CAPM |
| `generate_allocation_targets` | 历史价格与调仓规则 → 各信号时点的滚动最大夏普目标权重 |
| `generate_rule_signals` | 单资产价格、快慢窗口 → 两条均线、收盘价及多头／现金信号 |
| `train_predict_walk_forward` | 价格、可选市场基准、分类器、窗口与预测步长 → 样本外上涨概率、预测折、标签成熟时间与实际结果 |
| `evaluate_factor` | 多资产价格、动量窗口、分组数及持有期 → 每日 Rank IC、覆盖率和分组未来收益 |
| `diagnose_series` | 价格序列 → 对数价格和收益的 ADF、KPSS，以及收益和平方收益的 ACF |
| `forecast_series` | 价格模式比较 GARCH 与滚动波动率。利率模式 `rate_levels` 比较 ARIMA(1,1,0) 与随机游走，输出水平预测和区间 |
| `evaluate_forecast` | 具名预测表 → 按模型计算覆盖率、平均区间宽度、越界次数和 RMSE |
| `build_target_weights` | 单资产均线信号或概率表、概率阈值 → 以信号日期为索引的权益目标权重，余量为现金 |
| `run_backtest` | 收盘、目标权重、策略名及费用 → 净值、持仓、交易、已执行目标及绩效 |
| `compare_backtests` | 净值表 ID 列表 → 相同估值日期下的绩效对照；直接工具产生的净值还会检查快照、费用和年化口径 |

**利率预测扩展。** 从 `load_yields` 取一个期限，将 `observation_date` 设为索引，把 `yield_decimal` 这一列注册为 `gov10`。传入下列工具调用即可获得两种模型的逐期预测、参数表和已实现区间的评估表。ARIMA 使用一阶差分的带截距 AR(1) 条件最小二乘估计，多步预测区间按创新冲击的累计传递计算。随机游走沿用信号日的利率水平。预测值、区间及实际值均为小数利率，`rmse_bps` 和 `mean_width_bps` 以基点计。

```json
{
  "tool_name": "forecast_series",
  "arguments": {
    "model_family": "rate_levels",
    "series_artifact_id": "gov10",
    "lookback_bars": 120,
    "forecast_horizon": 5,
    "interval_level": 0.90
  }
}
```

## 5. 请求、工具调用与结果协议

### 完整研究请求

表单和自然语言解析最终都经过 `validate_request`。研究请求是 JSON 字典，`task` 决定允许的参数和标的。`start`、`end` 是评估区间，各算法回读已有历史作预热。完整的五股请求如下。[预设和校验器](../FinalProject/contracts.py)

```json
{
  "schema_version": "1.0",
  "query": "比较五只股票的最大夏普组合和等权，单只股票最多30%",
  "topic": "B",
  "task": "portfolio_comparison",
  "instruments": ["600036.SH", "600690.SH", "601117.SH", "601318.SH", "300253.SZ"],
  "start": "2019-01-01",
  "end": "2024-11-03",
  "frequency": "weekly",
  "snapshot_id": "course_and_assignment1_v1",
  "allow_simulated_fallback": false,
  "parameters": {
    "lookback_bars": 104,
    "rebalance_frequency": "monthly",
    "max_weight": 0.30,
    "mean_shrinkage": 0.0,
    "cost_bps_per_side": 10,
    "risk_free_rate_annual": 0.02
  }
}
```

### 独立工具调用

用 `ToolContext(request, artifacts, run_id="interactive")` 建立运行内的具名表，再执行 `execute_tool(tool_name, arguments, context)`。下面示例中的 `weekly_training_returns` 是已登记的五股共同周简单收益宽表。

```json
{
  "tool_name": "optimize_portfolio",
  "arguments": {
    "returns_artifact_id": "weekly_training_returns",
    "as_of": "2024-10-27",
    "method": "max_sharpe",
    "lookback_bars": 104,
    "max_weight": 0.30,
    "risk_free_rate_annual": 0.02
  }
}
```

工具输出含课程七个字段 `agent, as_of, universe, params, metrics, conclusion, risk`。本例在已发布市场快照上的 `expected_sharpe` 约为 **0.780085**。独立调用追加 `tool_version, run_id, snapshot_id, arguments, artifacts`。首次调用的权重表引用为 `{"artifact_id":"optimize_portfolio.portfolio_weights.1","schema":"portfolio_weights.v1","format":"dataframe"}`，可传给风险归因工具。研究服务将分析对象与全部成果表分别存入状态的 `analysis` 和 `artifacts` 字典。

### 常用成果表

| 表或数据结构 | 列与含义 |
| --- | --- |
| `portfolio_weights` 与 `frontier` | 静态权重为 `solution_id, as_of, instrument_id, weight`。前沿为 `volatility, expected_return` |
| 均线信号与 `predictions` | 均线表有 `date, close, fast_ma, slow_ma, equity_target`。概率表有 `date, fold, classifier, train_label_end, target_start, target_end, probability, forward_return, actual` |
| `target_matrix` 与 `target_weights` | 工具间的目标矩阵以信号日期为索引、资产为列。成交后登记长表 `strategy_id, instrument_id, signal_at, effective_at, target_weight, reason`，现金用 `CASH` |
| `forecasts` 与 `coverage` | 预测原点为 `as_of`，目标日期为 `date`。另含 `model, instrument_id, horizon_bars, point_forecast, lower, upper, level, actual`。收益率模式另含 `annualized_volatility`。收盘后最新一期未来观测尚待实现 |
| `nav` | `strategy_id, date, nav, net_return, drawdown, turnover, transaction_cost` |
| `positions` 与 `trades` | 持仓有 `strategy_id, date, instrument_id, market_value, actual_weight`。交易有 `strategy_id, instrument_id, signal_at, executed_at, quantity_delta, price, fee` |
| `comparison` 与 `allocation_signals` | 绩效表一行一个策略。综合实验的信号表保留四组目标权益权重、波动预测、上涨概率、训练标签截止日及约束下限 |

## 6. 回测与数值验证

1. **信号与成交。** 在收盘后形成信号，下一共同有效行情收盘执行。成交日收盘前的收益归旧仓位，期间实际权重随价格漂移。周频实验在下一有效周价格执行。各策略初始账户净值为 1，首次买入也计费。
2. **交易账本。** 买卖按绝对成交金额乘单边费率扣费；引擎求解扣费后财富，再据此确定可购买数量，保留零利息现金。`turnover` 为双向绝对成交金额合计除以成交前财富。
3. **预测与标签。** 逻辑回归和决策树共用价格动量、波动特征和预测折，C 独立预设另加入相对沪深 300 动量。样本标签从信号后下一收盘开始，只有已经成熟的标签才进入训练。`classifier="logistic"` 在训练窗内标准化，`classifier="decision_tree"` 使用最大深度 3、叶节点至少 10 个样本、随机种子 0。两种模型均以约 20 根行情间隔重估。方向阈值来自请求。D 单独预测从信号日收盘开始，综合配置使用的波动预测会跳过成交前的首根未来行情。
4. **绩效和区间。** CAGR 依实际日历间隔换算，简单收益波动按日 252、周 52 年化。Sharpe 采用同频超额收益。最大回撤取相对峰值的最低偏离，Calmar 使用回撤绝对值。区间命中包含两个边界，同时报告覆盖率及宽度。
5. **误差解释。** 五股实验受股票池和预期收益估计误差影响。CAPM 依据末期固定权重复核风险暴露。股债实验的增量差受叠加规则顺序影响。统计区间采用估计参数与高斯创新，多期预测样本可能重叠。

## 7. 工作流、报告和 Dash

`ResearchService(directory=...)` 在该目录下建立 `runs.sqlite3`，记录请求、运行状态、日志、事实表、Markdown 报告和确认版本。每个实例用单工作线程顺序计算任务。CSV 写入该目录的 `<run_id>/`，完整写入后原子替换并登记文件名、行数和列名。默认运行目录为 `FinalProject/runs/`。[工作流实现](../FinalProject/workflow.py)

| 接口 | 行为 |
| --- | --- |
| `submit_run(request, request_id, use_llm=False, parser_mode="Fallback")` | 校验并排队，返回 `run_id`。同一幂等标识及请求、报告模式选择、解析模式返回已有 ID，参数冲突返回 `REQUEST_CONFLICT` |
| `get_run(run_id)`、`wait(run_id, timeout=300)` | 读取或等待运行。状态依次为 `queued`、`running`、`awaiting_confirmation`，失败为 `failed` |
| `history(limit=20)`、`read_artifact(run_id, artifact_id)` | 查询历史运行，按登记的 CSV 标识取回 DataFrame；Markdown 报告储存在运行状态的 `report` |
| `confirm_run(run_id, report_version, decision)` | `decision` 为 `confirmed` 或 `returned`。确认绑定当前版本，相同决定可幂等重试。过期版本返回 `VERSION_CONFLICT` |
| `close()` | 等待后台工作完成并回收工作线程 |

**报告生成。** 工具输出的每个有限数值以 `<agent>.<metric>` 生成事实 ID，报告使用六位有效数字。确定性代码从绩效或覆盖率表产生可核验结论。联网模式下，DeepSeek 从已有结论和事实中选择 ID 并排序，渲染器按原值写入报告。引用、结构或调用失败时回到模板，两种模式沿用同一份计算结果。报告包含摘要、数据说明、分析结果、风险提示和可复现说明。[报告代码](../FinalProject/agents/report.py)

**自然语言与页面。** 用户可先选预设再点击“解析问题”，核对标的、日期、参数后运行。界面分别显示解析与报告模式、实际数据覆盖、KPI、图表和日志。B 显示净值与有效前沿，C 与综合实验显示净值和回撤，D 显示实际收益、预测区间与条件波动率。点击净值图可查看对应日期的实际持仓，表格入口可检查 CAPM、时序验证、交易等明细。确认后可下载 Markdown 和 CSV。DeepSeek 配置使用 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 以及可选 `DEEPSEEK_MODEL`，分别从课程目录、仓库目录的 `.env` 和环境变量读取，后者优先。[语言适配器](../FinalProject/agents/language.py) · [Dash 页面](../FinalProject/app_dash.py)

## 8. 项目结构与验收

```text
FinalProject/
├── contracts.py                   请求、预设和数值协议
├── data/                          DuckDB schema、导入、查询及在线核对
├── analytics/                     组合、回测、策略、序列与综合实验
├── agents/                        任务与工具注册、语言接口、报告
├── workflow.py                    任务执行、状态与人工确认
├── app_dash.py、charts.py、assets/   页面、图表和样式
├── cli.py                         命令行研究入口
├── group_finance.duckdb           已发布的真实和模拟快照
├── tests/、eval/                   数值、协议与端到端验收
├── demo/                          截图和联网报告样本
├── 演示.ipynb、项目报告.md          完整演示与实证结论
├── requirements.txt、.env.example
└── runs/                          本机运行时生成的状态库与 CSV
```

四项完整研究分别验收；数值复核包括权重和与仓位上限、风险贡献、费用账本、标签成熟时间、同日历对照及区间覆盖。错误用例包括输入为空、未知标的、约束不可行、重复提交、版本校验、真实与模拟来源、模型引用异常和数据导入冲突。评估命令为 `python -m FinalProject.eval.evaluate`；注册工具、数值递推和无前视测试从仓库根目录用 `python -m unittest discover -s FinalProject/tests` 运行。[验收用例](../FinalProject/eval/eval_cases.csv) · [验收结果](../FinalProject/eval/eval_report.md) · [数字抽查](../FinalProject/eval/number_check.md)

课程资料参见[期末作业 Notebook](<../../Assignments/Group_Final_Assignment/期末综合项目_2026_round2.ipynb>)和[真实缓存说明](<../../Assignments/Group_Final_Assignment/课程真实缓存_2026/README.md>)。数据来源另见 [Assignment 1 数据说明](../Assignment1/data/数据说明.md)。
