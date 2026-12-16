# C 选题：未来 5 日方向预测摘要

- 标的：`510050.SH`（50ETF）
- 特征：ret_1, ret_5, ret_20, vol_20, ma_dev_20, vol_ratio_20
- 标签：未来 5 日收益 > 0 记为 1
- 模型：L2 逻辑回归（numpy IRLS/Newton，确定性）
- 时序 CV：expanding walk-forward，purge gap=horizon；5 折，每折测试块 79 条
- 有效样本：654 条；折内跳过：0

| 指标 | 数值 |
|---|---:|
| AUC | 0.626 ± 0.084 |
| F1 | 0.489 ± 0.209 |
| 准确率 | 0.478 |
| 上涨样本占比 | 0.511 |
| 多数类基准准确率 | 0.511 |
| 全猜涨基准 F1 | 0.676 |
| 最新预测日期 | 2026-10-26 |
| 最新 5 日上涨概率 | 55.8% |

**判断**：AUC 高于 0.5，但 F1/准确率低于简单基准；0.5 阈值下没有可用分类优势，不能直接作为交易信号。最新预测未经样本外验证。

图：`../figures/ml_auc_f1_by_fold.png`、`../figures/ml_metrics_vs_baseline.png`

数据源：`results/ml_results.json`、`results/ml_latest.json`、`results/ml_fold_metrics.csv`、`results/ml_fold_predictions.csv`。
