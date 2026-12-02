# Quant Lab 研究技能

一个技能由同目录的 `SKILL.md` 和 `recipe.json` 共同定义。前者说明指标口径、使用条件和解释边界，后者是由 [Python 编译器](../research_skills.py) 执行的声明式研究图片段。技能可以组合，组合后的每个节点仍使用全系统共享的计算实现。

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
3. 在节点模板里用 `$input.<name>` 连接外部节点，用 `$node.<id>` 连接同一片段的节点，用 `$option.<name>` 读取经过 JSON Schema 验证的参数。输出节点采用调用方传入的 alias，内部节点使用该 alias 作为前缀。金融计算工具从当前工具目录中选择。
4. 用 `compose_skill` 展开片段，接上输入节点，并通过 `engine.validate_plan` 验证整个研究图。重启服务后，新包进入技能目录。更新方法时同步调整版本；指纹同时覆盖说明、图模板和编译器代码。
