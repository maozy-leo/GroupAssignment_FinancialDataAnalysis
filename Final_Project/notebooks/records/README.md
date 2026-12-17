# 六项 Agent 研究与离线复算

[工作台](../../README.md) · [Notebook 目录](../README.md) · [工具协议](../../docs/工具协议.md)

每个案例保留一个通过独立审查的会话。点击案例名可直接阅读问题、结论、实际调用参数、本地核验和报告结果表。启动本机工作台后，可在会话里查看计划、完整报告、图表及 Parquet 明细。

| 研究记录 | 本机工作台 | Notebook | 分析调用 | 工具图 |
|---|---|---|---:|---:|
| [07　贵州茅台的收益与波动率预测](07_return_volatility.md) | [打开会话](http://127.0.0.1:8050/?view=research&conversation=0b7e6261bb504a35873ae4776fad9f10) | [离线复算](../07_return_volatility.ipynb) | 3 | 2 |
| [08　工商银行与农业银行的双向协整](08_bank_cointegration.md) | [打开会话](http://127.0.0.1:8050/?view=research&conversation=cb5baff9fed747628b0a18893b12ef9d) | [离线复算](../08_bank_cointegration.ipynb) | 3 | 2 |
| [09　贵州茅台的五日概率校准](09_tree_calibration.md) | [打开会话](http://127.0.0.1:8050/?view=research&conversation=8329a130a9e94b79952f05826af7c461) | [离线复算](../09_tree_calibration.ipynb) | 2 | 2 |
| [10　宁德时代的跨期限特征消融](10_tree_ablation.md) | [打开会话](http://127.0.0.1:8050/?view=research&conversation=ee2552d5687f48f79b3660b14324284d) | [离线复算](../10_tree_ablation.ipynb) | 4 | 4 |
| [11　八只股票的约束有效前沿](11_constrained_frontier.md) | [打开会话](http://127.0.0.1:8050/?view=research&conversation=a1bedef8f8c848c9aa613ccd17db19df) | [离线复算](../11_constrained_frontier.ipynb) | 3 | 2 |
| [12　滚动配置的调仓间隔与成本](12_rolling_allocation.md) | [打开会话](http://127.0.0.1:8050/?view=research&conversation=25d4a77182454619ab8212975dcee97e) | [离线复算](../12_rolling_allocation.ipynb) | 3 | 3 |

## 如何核对

六个会话均通过项目的 ChatService 调用 DeepSeek，由 Research、Planner、Tool、Reviewer、Report 依次决策。Data 在本机准备行情并检查缺失。六份结果均获一次独立审查通过。审查角色与其他角色使用同一模型。研究记录摘录最终报告的结果表，开头结论按未舍入指标另行核对。

离线版本使用相同股票池、日期和注册工具，快照仅在当前内核中保存。按工具名和校验后的参数匹配，将内存引用对应到各自的冻结行情后，6 次取数和 18 次分析的 381 个指标字段相同。63 份表经 DuckDB 统一类型后逐格一致，15 张工具图的 SHA-256 一致。另复算了 Agent 单独调用的 6 次行情检查，共 30 个字段。Notebook 还包含按年度或样本起点拆分的检查，部分图仅在工作台提供。

原始行情留在本机。工作台会话需本机的 `runtime/research/runs.sqlite3` 和 `objects/`，离线复算需本机的 [market.duckdb](../../database/README.md)。在其他机器上无需这些文件也可阅读本目录和已执行的 Notebook。
