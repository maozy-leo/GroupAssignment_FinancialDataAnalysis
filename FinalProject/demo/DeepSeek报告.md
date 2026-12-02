# 五股组合优化

## 摘要

最大夏普组合扣费后累计收益等于或低于等权基准。

依据 `compare_backtests.return_difference` = -0.284568、`compare_backtests.sharpe` = 0.383957、`compare_backtests.max_drawdown` = -0.487853

## 数据说明

标的 600036.SH, 600690.SH, 601117.SH, 601318.SH, 300253.SZ。请求区间 2019-01-01 至 2024-11-03。
实际评估区间 2019-01-06 至 2024-11-03，共同观测 298 条。数据类型 market，访问方式 cache。来源 Assignment1/index_daily, course/price_matrix.csv。

## 分析结果

### market_summary

使用共同区间首日等额投入、持有至期末的无费用基线。

| 指标 | 值 |
| --- | ---: |
| market_summary.cum_return | 0.632515 |
| market_summary.annual_vol | 0.239981 |
| market_summary.max_drawdown | -0.400061 |

### optimize_portfolio

用评估期末可见的历史收益估计最大夏普组合与受限有效前沿。

| 指标 | 值 |
| --- | ---: |
| optimize_portfolio.expected_return | 0.186345 |
| optimize_portfolio.volatility | 0.233706 |
| optimize_portfolio.expected_sharpe | 0.712598 |
| optimize_portfolio.minimum_volatility | 0.227681 |

### analyze_portfolio_risk

将期末最优权重固定后回看同一估计窗口，估计其市场暴露与风险贡献。

| 指标 | 值 |
| --- | ---: |
| analyze_portfolio_risk.beta | 1.01516 |
| analyze_portfolio_risk.alpha_annual | 0.161551 |
| analyze_portfolio_risk.r_squared | 0.733098 |
| analyze_portfolio_risk.capm_observations | 104 |
| analyze_portfolio_risk.max_risk_share | 0.341765 |

### compare_backtests

最大夏普组合扣费后累计收益等于或低于等权基准。

| 指标 | 值 |
| --- | ---: |
| compare_backtests.cum_return | 0.630911 |
| compare_backtests.annual_vol | 0.255022 |
| compare_backtests.max_drawdown | -0.487853 |
| compare_backtests.cagr | 0.0875808 |
| compare_backtests.total_turnover | 12.6285 |
| compare_backtests.total_fees | 0.0195073 |
| compare_backtests.sharpe | 0.383957 |
| compare_backtests.calmar | 0.179523 |
| compare_backtests.return_difference | -0.284568 |

## 风险提示

- 数据采用缓存的历史价格口径。
- 历史均值估计误差会放大权重集中。
- CAPM 使用沪深300作为市场代理。
- 固定权重归因描述估计窗口内的暴露。
- 成交按下一有效周收盘价模拟。
- 固定股票池可能有选择偏差。
- 历史估计受市场阶段影响。
- 成交与费用口径会影响策略比较。
- 样本覆盖与频率限制解释范围。

仅供课程研究，历史业绩不代表未来表现。

## 可复现说明

快照 `course_and_assignment1_v1`，报告模式 LLM。完整研究请求如下。

```json
{
  "schema_version": "1.0",
  "query": "比较默认五股组合的最大夏普与等权，单只股票上限30%",
  "topic": "B",
  "task": "portfolio_comparison",
  "instruments": [
    "600036.SH",
    "600690.SH",
    "601117.SH",
    "601318.SH",
    "300253.SZ"
  ],
  "frequency": "weekly",
  "start": "2019-01-01",
  "end": "2024-11-03",
  "snapshot_id": "course_and_assignment1_v1",
  "parameters": {
    "risk_free_rate_annual": 0.02,
    "cost_bps_per_side": 10,
    "lookback_bars": 104,
    "rebalance_frequency": "monthly",
    "max_weight": 0.3,
    "mean_shrinkage": 0.0
  },
  "allow_simulated_fallback": false
}
```