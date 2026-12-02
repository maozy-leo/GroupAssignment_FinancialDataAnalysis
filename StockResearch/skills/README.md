# Quant Lab 研究技能

一个技能由同目录的 `SKILL.md` 和 `recipe.json` 共同定义。前者说明指标口径、使用条件和解释边界，后者是由 [Python 编译器](registry.py) 执行的声明式研究图片段。技能可以组合，组合后的每个节点仍使用全系统共享的计算实现。

## 从研究方法到节点

例如要把两个因子合成选股分数，在调用 `compose_skill` 时将因子节点绑定到同一个技能。

```json
{
  "name": "factor-blend",
  "alias": "value_momentum",
  "bindings": {"left": "pb", "right": "roc"},
  "options": {"method": "rank", "left_weight": -0.5, "right_weight": -0.5}
}
```

这里假定 `pb` 是原始市净率，`roc` 是 Qlib 的「20 日前价格 / 当前价格」。两项都是原值越小越优，因此权重同为负数。编译器创建两个当日排名节点及一个合成节点，下游通过 `value_momentum` 使用合成分数。若换成直接度量涨幅的因子，动量权重的方向需要随定义改变。

Agent 可把本轮已构建的片段作为 `{"use":"value_momentum"}` 写入提交的 `plan.nodes`，也可以把它与其他普通节点混合。服务保存展开后的图、实际技能版本、SHA-256 与使用轨迹。运行时按展开图执行固定的因子、权重和回测模块。

## 扩展技能

1. 新建技能目录，并在 `SKILL.md` 说明适用的研究问题、时点约束、输入输出与单位。
2. 在 `recipe.json` 登记 `title`、`description`、`version`、`bindings`、`options`、`nodes` 和 `output`。可参考[两个因子的组合技能](factor-blend/recipe.json)。
3. 在节点模板里用 `$input.<name>` 连接外部节点，用 `$node.<id>` 连接同一片段的节点，用 `$option.<name>` 读取经过 JSON Schema 验证的参数。输出节点采用调用方传入的 alias，内部节点使用该 alias 作为前缀。金融计算工具从当前工具目录中选择。可选的节点参数若未提供且技能未定义默认值，则沿用底层工具默认值。
4. 用 `compose_skill` 展开片段，接上输入节点，并通过 `engine.validate_plan` 验证整个研究图。重启服务后，新包进入技能目录。更新方法时同步调整版本；指纹同时覆盖说明、图模板和编译器代码。


## 调用协议

`GET /api/v1/skills` 列出技能及其版本指纹。`GET /api/v1/skills/{name}` 返回输入端口、参数 JSON Schema 和图模板。`POST /api/v1/skills/{name}/compose` 接收 `alias`、`bindings`、`options`，输出可执行节点及其版本。新技能会在加载时通过 [清单协议](recipe.schema.json) 校验。

在工作台发送消息的请求中，`selected_skills` 是技能标识列表。传入空列表时由 Agent 选择，省略字段时沿用会话上次的选择。手选技能必须通过其实际生成的节点进入提交的方案。运行记录会保存展开图、技能版本及指纹。

| 研究方法 | 技能 | 上游输入 | 输出 |
|---|---|---|---|
| GARCH、EWMA、历史波动率 | `volatility-model` | 股票日线 | 年化波动率 |
| AR(1)、多阶 AR($p$) 等滚动时序模型 | `time-series` | 股票日线 | 收益或风险预测 |
| 线性稀疏组合 | `elastic-net-blend` | 两个逐股因子 | 预测收益、系数与拟合日期 |
| 非线性因子组合 | `tree-factor-blend` | 两个逐股因子 | 预测收益、重要性与拟合日期 |
| 因子收益与选股检验 | `factor-backtest` | 一个逐股因子 | 策略和基准净值、成交、Rank IC 与分组收益 |
| 历史尾部风险 | `historical-tail-risk` | 复权日线 | 单日 ES 信号，期末 VaR、偏度、超额峰度和 JB 检验 |
| 平稳性与自相关 | `stationarity-tests` | 对数价格或收益 | ADF、KPSS、滞后阶数、样本长度和边界标识 |
| Black–Litterman 观点配置 | `black-litterman-allocation` | 上游预测或截面分数 | 逐期先验、观点、后验和受约束的目标仓位 |
