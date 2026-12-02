---
name: optimize-factor-weights
description: 用成熟的截面秩相关估计多因子组合权重，并检查权重变化。
---

# 优化因子权重

先把每个输入整理成越高越优的因子。低市净率等低值偏好可在上游增加 transform(method=negate)；在研究摘要里保留原值的方向约定。输入至少两条因子、同日三只股票。模板有两个因子绑定，底层 optimize_factors 也可直接接第三、第四个因子。

在每一估计时点，固定模块只使用当时已实现的未来收益，估计过去窗口内各因子的逐日横截面 Rank IC 均值与协方差。输出的非负权重合计为一，每个因子的上限必须允许满配。方法中的 risk_aversion 惩罚 IC 波动，与股票组合优化中的收益波动具有不同单位。

将 score 接入 strategy 或 allocate.alpha（rank 模式），另设等权因子合成为对照。逐次估计的权重见 factor_weights；fit_audit 中 last_label_date 应不晚于估计日；ic_history 记录每次诊断标签的真实到期日。多日持有的标签会重叠。一个样本内的高 IC 不能直接推断未来收益。
