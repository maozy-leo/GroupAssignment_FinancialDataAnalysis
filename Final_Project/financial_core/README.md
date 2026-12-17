# Financial Core

在 `Final_Project/` 下启动 Python 或 Jupyter。以下示例使用本地数据库，可直接在同一进程内完成，无需配置模型。

~~~python
from financial_core import BacktestConfig, run_backtest
from financial_core.data import load_prices, market_panel
from financial_core.features import rank, returns, rolling_std
from financial_core.visualization import plot_series

start = "2024-01-02"
end = "2025-12-31"
prices = load_prices(
    ["600519.SH", "600000.SH", "000001.SZ"],
    start,
    end,
    warmup=120,
)
result = run_backtest(
    prices,
    start,
    end,
    BacktestConfig(fast=20, slow=120, rebalance="weekly"),
)
print(result.metrics)
png = plot_series(result.equity, ["equity", "benchmark_equity"], "Net asset value")
~~~

用同一份行情构建独立的量价因子。自定义信号按决策日给出，执行层统一滞后一个交易日。例子中取高分股票等权持有，单股权重上限为 50%。

~~~python
close = market_panel(prices).close
momentum = rank(returns(close, 20))
volatility = rank(rolling_std(returns(close, 1), 20))
alpha = momentum - 0.5 * volatility
signal = alpha.gt(0.45).astype(float).where(alpha.notna())
custom = run_backtest(
    prices,
    start,
    end,
    BacktestConfig(max_weight=0.5),
    signal=signal.stack().rename("value").reset_index(),
)
print(custom.segments)
~~~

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
