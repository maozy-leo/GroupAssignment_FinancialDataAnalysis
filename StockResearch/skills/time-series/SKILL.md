---
name: time-series
description: 用滚动时间序列模型得到逐日、逐股的收益或风险预测，可接入权重估计。
---

# 预测收益或风险

ar1 根据最近的日对数收益作一步预测并按 252 年化，直接用作收益输入时选择 annual_return。ar1 的 window 是估计窗口，horizon 不改变这一方法的一步定义，ewma、volatility 和 garch 生成正的年化波动率。将风险预测连接到 allocate.risk；收益预测或截面排名连接到 allocate.alpha。窗口应覆盖足够的历史交易日。解释 CAPM 时写明股票池等权市场代理。

希望比较模型时用不同 alias 生成各自的预测节点，保留下游相同的费率、日历和股票池。
