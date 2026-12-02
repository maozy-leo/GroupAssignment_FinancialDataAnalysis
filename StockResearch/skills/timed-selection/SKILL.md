---
name: timed-selection
description: 将逐股排序分数和独立择时条件组合成可执行目标权重。
---

# 把选股与择时组合

score 决定优先级，gate 大于 threshold 才能入选。均线过滤可选择 expression 的 close - mean(close,60)，再将该信号绑定到 gate。没有股票入选的调仓日持现。

核对股票数、每股上限、调仓频率；等权前 K 只与按分数比例分配可产生不同风险敞口。目标权重交给同一 backtest 模块执行，实际持仓会受到停牌与成交约束。
