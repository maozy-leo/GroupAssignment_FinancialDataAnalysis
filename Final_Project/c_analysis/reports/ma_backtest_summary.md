# C 选题：20/120 双均线回测摘要

- 标的：`510050.SH`（50ETF）
- 数据：2024-01-02 ~ 2026-10-26，679 个交易日
- 参数：fast=20, slow=120
- 成本：佣金 0.0300%、卖出印花税 0.1000%、滑点 0.0200%
- 防前视：`position[t] = signal[t-1]`

| 指标 | 数值 |
|---|---:|
| 全样本 CAGR | 0.23% |
| 年化波动 | 12.22% |
| Sharpe | -0.084 |
| 最大回撤 | -13.18% |
| Calmar | 0.018 |
| 样本内 Sharpe | 0.443 |
| 样本外 Sharpe | -2.148 |
| 买入持有 CAGR | 9.56% |
| 买入持有 Sharpe | 0.499 |

**过拟合判断**：样本内 Sharpe 0.443 → 样本外 -2.148，衰减 -2.592；参数网格 25 组中仅 2 组样本外 Sharpe 为正。结论：**该策略样本外不稳健，存在过拟合/参数依赖风险**。

图：`../figures/ma_equity_vs_buyhold.png`、`../figures/ma_drawdown.png`、`../figures/ma_is_oos_comparison.png`

数据源：`results/ma_results.json`、`results/ma_equity_curve.csv`、`results/ma_trades.csv`、`results/ma_is_oos.csv`。
