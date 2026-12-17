# Financial Core

计算库提供行情读取、特征构造、回测、风险分析和统计检验。可以在 `Final_Project/` 中直接从 Python 或 Jupyter 调用，无需配置模型。研究工具与自定义计算可以复用相同的函数。

`load_prices` 读取带评分标记的行情长表。`market_panel` 将样本按交易日和证券对齐，供特征计算使用。`run_backtest` 接受内置策略配置或调用方提供的信号。`visualization.plot_series` 将结果序列输出为 PNG。

## 数据边界

- 行情长表按 `date, symbol` 唯一。策略使用 `adj_close`。宽表以交易日为索引，列为证券。信号与指标按时间正序计算。每个标的都应覆盖评分期及预热期。
- `load_prices` 将当日收盘信息的 `available_at` 约定为交易日 15 时，时区为上海本地时间。原库未记录历史入库时间，`updated_at` 保留缺失值。
- `load_fundamentals` 返回每日估值和行业。历史披露时间未知，`available_at` 留空。`asof_join` 要求显式提供可靠的披露时刻和决策时刻，按证券向后查找截至决策时已披露的记录。更正数据必须使用对应更正公告的可用时间。
- `load_universe` 返回逐日成员，包括停牌记录。`get_trading_calendar` 返回实际有交易记录的市场日期。`get_data_snapshot(version)` 核对当前库的文件大小和修改时间。保存历史研究时应另存实际样本，精确重放依赖归档的 Parquet 文件。
- 价格对齐仅在明确标为停牌的交易日沿用最近可交易收盘价。停牌当日收益记零，复牌日计入累计价差。某股未提供报价记录时保留缺失值，避免人为延长退市后的净值。固定股票池回测要求共同有效的评分期，因子分析跳过已分组证券缺少期末报价的截面。

## 回测口径

单只股票和多资产组合统一调用 `run_backtest`，返回 `BacktestResult`。通过 `result.equity` 查看账户净值和持有基准，通过 `result.positions` 查看每只股票的持仓和费用。`result.trades` 仅列实际成交，`result.metrics` 和 `result.segments` 分别汇总全期和分段表现。

`BacktestConfig` 的内置策略有双均线、正动量和买入持有。预热期分别至少为慢线窗口、动量窗口加一、一个交易日。自定义信号覆盖每个评分日的前一个交易日，列为 `date, symbol, value`，分数非负、有限。按分数占比生成目标权重，全部为零时持有现金。超过单股目标上限的部分保留现金。行业上限可通过 `risk.limit_exposure` 独立计算。

日频模型使用上一交易日收盘信号决定下一段收盘到收盘的收益敞口，属于理想化执行假设。每日、每周或每月的第一个评分日进行调仓。停牌仓位冻结，可用资金限制其他交易。买入持有基准在各股首次可交易时等权建仓，之后权重随价格漂移。期末不强制平仓。

`commission_bps`、`slippage_bps`、`sell_tax_bps` 以基点表示。买入、卖出双向计佣金和滑点，仅卖出计税。每日净收益等于当日持仓收益减交易费用率，净值按净收益复利累计。持仓权重按毛收益漂移。年化按 252 日计算。交易明细的 `delta` 为带方向的权重变化。调仓以权重为单位，未模拟整手、涨跌停、部分成交或市场冲击。

## 分析与验证

- `features.factor_analysis` 在当日可交易截面形成分组，再计算未来收益。报告逐日 Pearson IC、秩 IC 及最高组减最低组的毛收益差。隔日以上的前瞻窗口可能重叠。中性化可使用 `features.neutralize` 按当日行业和对数市值回归取残差。
- `portfolio.optimize_portfolio` 估计非负满仓最小方差权重。用另一段数据进行样本外评价。`risk.risk_attribution` 基于样本协方差分解年化波动率，贡献可为负值。`risk.analyze_risk` 用收益率第 5 百分位数的相反数度量 VaR，并取最差 5% 样本的平均损失度量 CVaR，分位点落在观测之间时按比例分摊边界观测。
- `statistics` 提供描述统计、相关性、均值检验和循环分块自助法。`econometrics.linear_regression` 支持固定效应和聚类标准误。`estimate_did` 计算两组两期交互项及 HC1 标准误。`propensity_match` 使用逻辑回归和有放回最近邻匹配。因果解释还需考察平行趋势、协变量平衡和处理组选择等识别条件。
- `machine_learning.purged_folds` 按标签实际可得日期剔除尚未实现的训练标签。`prediction.predict` 使用其生成样本外预测及逐折对照。

## 时序预测、树模型和限仓优化

- [time_series](time_series.py) 提供平稳性、自相关及异方差诊断、滚动 AR 预测和双向协整研究所需的单向回归。[volatility](volatility.py) 按前一日可知的收益预测日方差，比较三类模型的 QLIKE 和高斯 VaR 覆盖。详见[时间序列](../docs/时间序列.md)。
- [tree_models](tree_models.py) 在 `purged_folds` 上复用量价特征，比较单棵树、随机森林、GBDT 和逻辑回归。独立时间段的概率校准在训练折内再次隔离标签。详见[模型和评分](../docs/树模型.md)。
- [constrained_portfolio](constrained_portfolio.py) 的 `MeanVariance` 支持收益下限、单股上下限、可交叉的股票组上限与二次效用。`rolling_comparison` 用前两日收盘前已实现的收益估计目标，上日收盘调仓，首个持有日计入费用和收益。详见[约束和成本](../docs/约束配置.md)。

## 行情与事件模块

- [market_checks](market_checks.py) 在既有切片上计算 `build_benchmark`、`data_quality_report` 和 `asof_lookup`。按字段追溯历史记录的日期不等同于可核验的披露时间。
- [event_detection](event_detection.py) 的 `price_limits` 接受行情长表。`detect_events` 和 `get_event_features` 从只读行情库取数，生成事件清单和同日同行业候选对照。
- [matching](matching.py) 的 `match_controls` 在候选表内做条件 Logit 或最近邻匹配，输出固定成员、平衡性检查与未匹配记录。
- [matched_events](matched_events.py) 的 `matched_paths` 将固定成员与市场日历对齐，返回异常收益长表或成员日面板。[events](events.py) 的 `event_diagnostics` 和 `summarize_windows` 分别负责逐日路径与共同样本的窗口比较。[econometrics](econometrics.py) 的 `matched_panel_did` 使用成员日面板估计加权双向固定效应。
- 通过 [L2 协议](../docs/工具协议.md)调用时，传递前一步的产物 ID 即可。可在[离线研究](../notebooks/README.md)中查看完整示例。
