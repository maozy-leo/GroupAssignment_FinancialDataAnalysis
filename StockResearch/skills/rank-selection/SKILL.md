---
name: rank-selection
description: 按已有因子打分选取前 K 只股票，按指定频率等权或按正分数比例配置。
---

# 按因子排名选股

将截面分数连到 score。低值更优的因子先取反或以负系数合成。每月等权持有排名前三只可设置 frequency=monthly、top_k=3、mode=equal、max_weight=1。在有有效股票时，组合会按配置的上限分配；若设上限 25% 且仅选三只，其余仓位持现。

调用 portfolio-comparison，把此技能的输出 alias 绑定到 weights，可将策略与同股票池月度等权基准相比较。
