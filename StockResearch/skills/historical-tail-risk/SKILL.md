---
name: historical-tail-risk
description: 以日收益最差一段的平均损失估计逐股 ES，比较 VaR、偏度与尾部厚度。
---

# 历史尾部风险

输入为前复权收盘价。只使用截至当天已经观察到的连续日收益，缺口打断窗口。ES 和 VaR 以单日损失的小数记录，数值越大表示损失越重。若最差一段均盈利，两项损失均可为负。尾部边界按观测所占概率加权。

将输出绑定到 rank-selection 的 score 并设置 ascending，可检验低尾部风险选股。期末分布表给出实际样本、经验 VaR、偏度、超额峰度和 Jarque–Bera 渐近 p 值。短窗口或极小尾部概率对应很少的极端观测，解释时报告 window × probability。课程依据为 Topic05_StockMarket_2026 的收益分布和正态性检验。
