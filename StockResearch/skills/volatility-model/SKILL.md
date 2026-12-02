---
name: volatility-model
description: 用滚动 GARCH(1,1)、EWMA 或历史标准差生成逐股年化风险预测。
---

# 波动率建模

在收盘时点拟合并预测风险，输出为年化小数。GARCH 使用带平稳性约束的参数网格估计，保留每次拟合的参数和日期。将输出接到 allocate.risk 做风险预算，或用升序选择低波动股票。选 EWMA、历史波动率时，窗口参数控制平滑或历史区间。
