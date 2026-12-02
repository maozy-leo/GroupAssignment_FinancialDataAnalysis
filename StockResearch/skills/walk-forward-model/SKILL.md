---
name: walk-forward-model
description: 将两个上游特征交给滚动机器学习模型，产生可审计的持有期收益预测。
---

# 训练滚动预测模型

绑定两个有日期的股票特征。更多特征或单特征模型可直接编辑 learn 的 feature_1 至 feature_4。研究图的 learn 工具会在每次重新拟合时只使用已经到期的未来收益标签。记录训练窗口、目标持有天数和重训间隔。

预测已按年化单位输出，允许直接接到 allocate 的 annual_return 模式或按分数排序。解释模型时从 fits 查看训练时间和样本数，从 importance 查看模型系数或重要性，并结合样本外表现。
