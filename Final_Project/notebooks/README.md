# 离线研究

十二本 Notebook 都能从第一格独立运行。每本保存了一次实际执行的图表和输出，可直接阅读。01 至 06 沿用 [main 上的 C 和 E 选题](https://github.com/maozy-leo/GroupAssignment_FinancialDataAnalysis/tree/aad34d72f49b04a77aab9a9985b909c29f3215d2/Final_Project)。07 至 12 对应课程专题 12、11、09，配有[在线 Agent 研究记录](records/README.md)。计算都使用本分支的[注册工具](../docs/工具协议.md)。

## 时间序列、机器学习和资产配置

| 离线 Notebook | 对应 Agent 记录 | 核心比较 |
|---|---|---|
| [07　贵州茅台的收益和波动率预测](07_return_volatility.ipynb) | [时序诊断、AR 与波动率](records/07_return_volatility.md) | 样本外 713 日，GARCH 的 QLIKE 最低，EWMA 的 95% VaR 超损率为 5.05%。 |
| [08　银行股的配对关系](08_bank_cointegration.ipynb) | [双向协整与误差修正](records/08_bank_cointegration.md) | 训练期对数价格相关系数 0.862，两种方向的协整检验均未拒绝无协整。 |
| [09　贵州茅台的五日上涨概率](09_tree_calibration.ipynb) | [模型比较与校准](records/09_tree_calibration.md) | 随机森林校准后 Brier 从 0.26390 降至 0.26179，仍高于全量训练的 0.25645。 |
| [10　宁德时代的量价特征](10_tree_ablation.ipynb) | [同折比较与分组消融](records/10_tree_ablation.md) | 去掉成交量组使次日 Brier 上升，十日 Brier 下降。 |
| [11　八股组合的收益门槛](11_constrained_frontier.ipynb) | [均值方差与前沿](records/11_constrained_frontier.md) | 限仓下将年化样本均值门槛设为 8%，最低年化波动率上升约 0.113 个百分点。 |
| [12　调仓频率和交易成本](12_rolling_allocation.ipynb) | [滚动配置](records/12_rolling_allocation.md) | 每 21 日调仓、单边 10 bp，样本外均值方差、最小方差和等权组合的净累计收益分别为 33.60%、51.14%、27.39%。 |

## 策略、方向预测与事件研究

| 研究 | 主要工具 | 本次运行可核对的结果 |
|---|---|---|
| [01　50ETF 双均线与持有](01_etf_strategy.ipynb) | `backtest_strategy`、`compare_strategies` | 20/120 双均线的样本内夏普约 0.44，样本外约 −2.15。 |
| [02　参数和成本敏感性](02_strategy_robustness.ipynb) | `parameter_sensitivity`、`transaction_cost_test` | 分组预热时 25 组中 2 组样本外夏普为正。统一起点后 23 组有定义，其中 3 组为正。 |
| [03　五日方向预测](03_etf_prediction.ipynb) | `train_predictor`、`evaluate_predictor` | 同一批 395 条预测的五折平均 AUC 约 0.626，合并 AUC 约 0.494。 |
| [04　ST 戴帽](04_st_entry.ipynb) | 倾向得分匹配、多窗口 CAR、前趋势、安慰剂、双向固定效应 DID | 主方案 511 起事件中匹配到 355 起，完整窗口保留 354 起。 |
| [05　ST 摘帽](05_st_exit.ipynb) | `event_study` 行业基线、两套对照匹配与 DID | 350 起事件中，非 ST 对照匹配到 229 起，持续 ST 对照匹配到 157 起，两组共有 111 起。 |
| [06　复牌、涨跌停与极端涨跌](06_market_events.ipynb) | `price_limits`、最近邻匹配、多窗口 CAR | 分别匹配到 825、4,974、4,956、4,851 和 2,569 起事件。可对比含当日与剔除当日的收益。 |

## 如何运行

在 `Final_Project/` 下启用 Python 3.11 环境。首次准备依赖时执行下列命令。本机课程环境已有依赖时可直接用 `../../.venv/bin/python -m jupyter lab notebooks`。

~~~bash
python -m pip install -r notebooks/requirements.txt
python -m jupyter lab notebooks
~~~

选用安装了依赖的 Python 内核，重启内核并运行全部单元格。也可在 `Final_Project/` 执行下列命令重跑 07 至 12 并更新保存的输出。要运行全部十二本，将两个通配符替换为 `notebooks/*.ipynb`。

~~~bash
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/0[789]_*.ipynb notebooks/1[012]_*.ipynb
python -m unittest discover -s tests
~~~

运行阶段无需联网、API Key、网页服务或 Docker。每本的 [Study](offline.py) 在独立的 `MemoryContext` 中构造 `ToolRequest` 并调用 `RESEARCH_REGISTRY.invoke`。`lab.reference` 在步骤间传递产物 ID，`lab.table` 取表，`lab.image` 读取工具产生的 PNG。Notebook 负责选择实验参数、组织对照、核对结果和展示。重启内核会清空内存中的产物。

## 输入与复现

- **07 至 12** 使用本机 [database/market.duckdb](../database/README.md)，按案例设置明确的股票池和日期。与 Agent 一致，申请 300 日预热并附加基本面，模型只使用行情和交易标记。07、08、12 从 2021 年起，实际可用 243 个预热日，足以取得前收盘价。滚动配置的首个估计窗口来自研究区间内。09、10 的训练标签严格早于测试折，11 为样本内估计。固定股票池存在事后选样风险。详见[时间序列](../docs/时间序列.md)、[树模型](../docs/树模型.md)和[约束配置](../docs/约束配置.md)。

- **01 至 03** 使用随附的[课程前复权快照](inputs/etf_510050_daily.csv)，与 [C 原始文件](https://github.com/maozy-leo/GroupAssignment_FinancialDataAnalysis/blob/aad34d72f49b04a77aab9a9985b909c29f3215d2/Final_Project/c_analysis/data/etf_510050_daily.csv) 一致，覆盖 2024-01-02 至 2026-10-26 共 679 个交易日。无需股票库。该 CSV 只作为 Notebook 输入，聊天取数仍使用股票库。
- **04 至 06** 只读本机 [database/market.duckdb](../database/README.md)。数据库不随仓库分发。需要行情、交易状态及日频行业和估值，研究区间为 2021-01-01 至 2026-12-11，预热还使用 2020 年记录。数据更新可能改变结论。检测、匹配和估计均从头计算，未导入旧研究的匹配名单或结果表。
- **样本大小**　E 研究要求事件前后分别至少有 250 和 60 条个股记录，每类最多 5,000 起。随机种子为 20261217，跌停为 20261218。06 占用内存较多，可先将 `sample_limit` 调到 100 检查流程。抽样改变后，应按新输出解读结论。
- **对话复算**　交互式匹配研究默认每类最多 500 起，随访按所问窗口计算，持续 ST 至少 20 日。一般 ST 问题走原有行业基线，明确要求匹配或 DID 时使用固定对照。需要完全对齐课程参数时直接运行对应 Notebook。
- **差异与限制**　对照股固定后，停牌日收益记零，缺失报价保留缺失。与旧结果核对时，8 组主设计的 18,916 个匹配事件、74,925 条成员记录一致。完整窗口筛选使戴帽和极端下跌分别少 1 和 2 起。DID 仅剔除缺少收益的成员日，系数度量每日收益差。匹配后的差异仍可能来自样本选择和共同冲击。详见[数据与事件口径](../docs/数据与事件.md)。
