# C 选题独立复核报告

- 复核范围：`data/price_510050.csv`、`results/*`、`agents/analysis_agents_c.py`
- 复核结果：**36 PASS / 0 FAIL**（共 36 项）
- 复核方式：不调用主计算的 `compute_*` 结果做“自证”；对基线/双均线/ML 分别用独立实现复算。

## 检查明细

| # | 检查项 | 结果 | 说明 |
|---:|---|---|---|
| 1 | 结果文件 baseline 满足 7 字段契约 | PASS |  |
| 2 | 结果文件 ma 满足 7 字段契约 | PASS |  |
| 3 | 结果文件 ml 满足 7 字段契约 | PASS |  |
| 4 | baseline_market 与 results/baseline_results.json 一致 | PASS |  |
| 5 | ma_backtest 与 results/ma_results.json 一致 | PASS |  |
| 6 | ml_predict 与 results/ml_results.json 一致 | PASS |  |
| 7 | 基线累计收益独立复算 | PASS |  |
| 8 | 基线年化波动独立复算 | PASS |  |
| 9 | 基线最大回撤独立复算 | PASS |  |
| 10 | 双均线 cagr 独立复算 | PASS | result=0.0023220228977589574 independent=0.0023220228977589574 |
| 11 | 双均线 ann_vol 独立复算 | PASS | result=0.12216505714489699 independent=0.12216505714489699 |
| 12 | 双均线 sharpe 独立复算 | PASS | result=-0.08361101074972714 independent=-0.08361101074972697 |
| 13 | 双均线 max_drawdown 独立复算 | PASS | result=-0.13175885627753448 independent=-0.13175885627753448 |
| 14 | 双均线 calmar 独立复算 | PASS | result=0.01762327757967093 independent=0.01762327757967093 |
| 15 | 双均线 total_return 独立复算 | PASS | result=0.005158123115699187 independent=0.005158123115699187 |
| 16 | 双均线交易次数独立复算 | PASS |  |
| 17 | 双均线换手独立复算 | PASS |  |
| 18 | 双均线持仓比例独立复算 | PASS |  |
| 19 | 防前视：position[t] 等于 signal[t-1] | PASS | max_diff=0.0 |
| 20 | 防前视：滚动均值只用截至 t 的数据（抽样） | PASS |  |
| 21 | 净值曲线终值等于 total_return（1+r） | PASS |  |
| 22 | 回撤曲线最小值等于 max_drawdown | PASS |  |
| 23 | ML 特征无未来信息（截断重算一致） | PASS | max_abs_diff=4.440892098500626e-16 |
| 24 | ML 标签 = 未来 horizon 日收益 > 0 | PASS |  |
| 25 | walk-forward 训练/测试之间有 purge gap=horizon | PASS |  |
| 26 | 逐折 AUC/F1 独立复算 | PASS |  |
| 27 | ML AUC/ F1 等于逐折平均 | PASS |  |
| 28 | ML 样本数等于特征面板行数 | PASS |  |
| 29 | ML 折数等于逐折指标行数 | PASS |  |
| 30 | ML 最新预测日期/概率有限 | PASS |  |
| 31 | baseline metrics 全部有限 | PASS |  |
| 32 | baseline risk 非空 | PASS |  |
| 33 | ma metrics 全部有限 | PASS |  |
| 34 | ma risk 非空 | PASS |  |
| 35 | ml metrics 全部有限 | PASS |  |
| 36 | ml risk 非空 | PASS |  |

## 关键结论

- 基线、双均线、ML 的 7 字段 JSON 结构均通过；
- 双均线的 position 严格只使用 t-1 的信号，滚动均值只用截至 t 的数据；
- ML 的特征在截断数据上重算与保存面板一致，标签严格为未来 horizon 日方向；
- ML 的 walk-forward 折在训练/测试之间留有 horizon 的 purge gap；
- 失败项若存在，应优先修复后再写报告。
