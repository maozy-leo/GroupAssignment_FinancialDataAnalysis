---
name: black-litterman-allocation
description: 把预测收益或截面分数作为逐股观点，与等权参考组合的均衡收益结合后生成有约束的权重。
---

# Black–Litterman 观点配置

在每个决策日用滚动年化协方差反推出等权参考组合的均衡收益。逐股绝对观点取自 alpha，上游预测输出年化算术收益时选 annual_return，动量等截面分数选 rank。模型使用股票池内等权参考，市值加权市场的收益需要另行估计。

view_confidence 为 0 时完全使用先验，为 1 时完全采用观点，中间值按风险与相关性更新。views 工件逐期保存先验、观点、后验，weights 可直接连接组合回测或 portfolio-comparison。研究依据为 Topic09_Portfolio_2026 的 Black–Litterman 模型。
