# Quant Lab · A 股量化研究

在研究台直接提问。Quant Lab 会把问题整理成一份可修改的方案，读取需要的行情和因子，执行后保留净值、持仓、成交以及逐股信号。每次修改形成一个新的实验版本，同一会话可以回看原来的结果。

![Quant Lab 研究工作台](demo/QuantLab研究工作台.png)

## 开始一次研究

1. **提出问题。** 例如「从 2022 年至 2024 年，用低市净率与 20 日动量选股票，每月选三只，与相同成本的等权组合比较」。也可以直接指定沪深股票代码。
2. **检查方案。** 页面列出股票池、研究区间、关键假设和步骤。可以先追问「动量方向怎么处理」，或要求「单只股票最多占 25%」。调整到满意后点击执行。
3. **查看结果。** 执行器复用相符的行情和因子版本。缺少数据时会按方案获取。结果显示实际覆盖区间、扣费后的收益、回撤和对照，可继续查看组合权重、个股成交与因子值。
4. **继续迭代。** 在同一会话问「最大回撤发生在哪天，当时持有哪些股票」，或「其余不变，把选股数改成四只」。前者可引用已有结果表回答，后者生成下一版待执行方案。历史研究也可以作为新会话的起点。

## 本地运行

从仓库根目录使用 Python 3.11。已有上层虚拟环境时可直接激活 `source ../.venv/bin/activate`。新环境执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r StockResearch/requirements.txt
python -m StockResearch.app --port 8050
```

打开 [Quant Lab](http://127.0.0.1:8050)。仓库根目录或其上一级目录的 `.env` 支持 `OPENAI_BASE_URL=https://api.deepseek.com`、`OPENAI_API_KEY` 和可选的 `DEEPSEEK_MODEL`。系统环境变量优先。模型运行于 DeepSeek，发问时服务端发送这次会话所需的上下文；询问已完成实验时，Agent 可以读取所选实验中有关的结果行。[配置示例](.env.example)

## 数据、技能与执行

| 入口 | 研究用途 |
| --- | --- |
| 开源因子库 | BaoStock 提供五项逐日估值或换手观测。16 个 Qlib Alpha158 特征按公开定义计算，三项技术指标使用 `ta` 原生实现。查询目录可查看单位、方向和来源。[因子口径](FACTORS.md) |
| 研究技能 | 每个技能包包含一份 `SKILL.md` 和一份版本化配方。Agent 发现技能、选择参数并组合节点，可以替换单一因子或模型。[技能目录](skills/) |
| 固定量化模块 | 时序估计、滚动监督学习、因子计算、滚动因子权重优化、受限股票组合优化、次日开盘成交和绩效计算由 Python 代码执行。目标权重和实际持仓分别保存。[计算方法](METHODOLOGY.md) |
| 外部客户端 | 会话、因子和实验可通过本地 HTTP JSON 或命令行访问，前端和外部工具使用同一个服务。[接口与设计](DESIGN.md) |

默认行情库为 `StockResearch/runtime/market.duckdb`，因子库为同目录下的 `factors.duckdb`；会话、方案与实验清单保存在 `experiments.sqlite3`，每次实验的完整结果在 `experiments/<run_id>/results.duckdb`。可用 `STOCK_RESEARCH_HOME` 改变存储目录。

## 命令行示例

```bash
python -m StockResearch.cli new --title '低估值与动量'
python -m StockResearch.cli ask SESSION_ID '在 2024 年对招商银行、贵州茅台、五粮液做低市净率组合，按月选两股，与等权比较'
python -m StockResearch.cli execute SESSION_ID
python -m StockResearch.cli ask SESSION_ID '引用成交或绩效记录，解释策略与基准的差异'
python -m StockResearch.cli session SESSION_ID

python -m StockResearch.cli factor-catalog
python -m StockResearch.cli fetch-factors --snapshot SNAPSHOT_ID --provider baostock pb_mrq pe_ttm
python -m StockResearch.cli skills
python -m StockResearch.cli holdout RUN_ID --start 2025-01-02 --end 2026-12-02
python -m StockResearch.cli export RUN_ID NODE_ID nav nav.csv
```

## 验证与研究边界

```bash
python -m unittest discover -s StockResearch/tests -v
```

测试覆盖股票行情、因子版本、估值和费用、未来数据截断、滚动训练、技能组合、研究会话与前端交互。真实市场集成测试会在没有合适快照时报告跳过。可从数据中心获取八股股票池 2020 至 2026 年的行情以运行完整测试。

当前支持沪深 A 股日线。自选股票池会带来选样和存续偏差。供应商历史数据可能被修订；内容指纹固定了本次取得的数值，更早时点能看到哪些历史版本取决于当时留存的快照。开盘成交与权益事件采用日线近似。跨实验比较时应核对股票池、评价区间、费率和因子快照。
