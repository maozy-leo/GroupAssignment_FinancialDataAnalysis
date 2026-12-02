# 衡序研究 · 股票量化工作台

在工作台里提出一个研究问题，DeepSeek 可以查看股票池和父实验结果，选择工具，提交一张可编辑的研究图。每个节点都有参数、上游输入和可导出的结果表。组合净值、风险贡献、模型训练记录和模拟成交都能追溯到同一行情版本。

![组合配置页，可按决策日查看目标权重、组合净值和风险贡献](demo/组合配置.png)

## 启动

在仓库根目录使用 Python 3.11 或更高版本。已有上层虚拟环境可直接使用 `source ../.venv/bin/activate`。新环境使用以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r StockResearch/requirements.txt
python -m StockResearch.app --port 8050
```

打开 [本地工作台](http://127.0.0.1:8050)。首次使用先在「股票数据」输入沪深 A 股代码与起止日期，点击刷新。系统向 BaoStock 下载日线、股票基础信息和交易日历。刷新完成后，在「研究工作区」选择快照，并预留模型所需的预热历史。

在线研究 Agent 从仓库根目录或上一级目录的 `.env` 读取 `OPENAI_BASE_URL=https://api.deepseek.com`、`OPENAI_API_KEY` 和可选 `DEEPSEEK_MODEL`。系统环境变量优先。示例配置见 [.env.example](.env.example)。密钥只在服务端读取。

## 从假设到实验

1. **提出问题。** 例如「对八只股票，分别按二十日动量和短期波动排名。用过去一百二十六个交易日训练梯度提升树预测五日收益，每二十一日重新训练。把预测给月度均值方差组合，用 EWMA 估计风险，单股最多 30%，并与同费率月度等权比较。」
2. **检查设计。** Agent 返回研究图后，可以打开节点编辑器修改因子公式、模型参数或上游连接。预期收益的单位会改变优化结果，排名信号使用 `alpha_mode=rank`，已年化的收益预测可选 `annual_return`。确认后运行。
3. **解释结果。** 在「预测与信号」查看特征、训练时点和 Rank IC；在「组合配置」查看每次调仓的权重、风险贡献、样本净值与估计前沿；在「策略回测」核对订单、成交、费用和现金。切换页面会保留当前实验。
4. **继续研究。** 从信号页派生组合，或让 Agent 读取父实验、只修改一处假设。可以在相同区间比较若干参数，也可以锁定计划，在父实验结束后的新区间重新建仓和评估。后者保留过往观测用于预热，原实验的净值与仓位保留在父账本。

### 一个可重放的在线实验

这份[研究图 JSON](demo/滚动股票预测与趋势过滤.json)来自在线 DeepSeek。Agent 先读取父实验的持仓权重，再保留原有的两个排名特征和滚动梯度提升模型，接入 60 日均线条件。每周从符合条件的股票中选择最多四只，单股上限 25%。原有的等权账本和五日 Rank IC 检验也保留在图中。

在 2026-12-02 获取的八股快照 `bs_a2b80c94203fd8a4f3f535e7` 上，2022-01-04 至 2024-12-31 的策略与等权基准累计收益分别为 0.70% 和 5.64%。保持研究图、行情版本与计算实现不变，从 2025-01-02 重新建仓，到 2026-12-02 的 464 个交易日内，策略与基准分别为 −11.96% 和 6.02%，模拟成交 237 和 69 笔。两段账本均已按日核对现金、股票市值和费用。行情供应商后续修订会产生不同指纹，复核这些数字需要同一快照。

## 命令行与接口

以下命令在仓库根目录执行，`SNAPSHOT_ID` 和 `RUN_ID` 分别替换为刷新与运行返回的标识。

```bash
python -m StockResearch.cli refresh --symbols 600036.SH 600519.SH 000858.SZ 000333.SZ 601318.SH 000651.SZ 600276.SH 600887.SH --start 2020-01-01 --end 2026-12-02
python -m StockResearch.cli snapshots
python -m StockResearch.cli catalog
python -m StockResearch.cli plan --snapshot SNAPSHOT_ID --start 2022-01-04 --end 2024-12-31 --prompt '用滚动CAPM估计年化收益，构造上限30%的月度组合，对比相同成本的等权组合' --output plan.json
python -m StockResearch.cli run --snapshot SNAPSHOT_ID --start 2022-01-04 --end 2024-12-31 --graph plan.json
python -m StockResearch.cli holdout RUN_ID --start 2025-01-02 --end 2026-12-02
python -m StockResearch.cli history
python -m StockResearch.cli export RUN_ID NODE_ID nav nav.csv
```

HTTP 客户端可从 [工具目录](http://127.0.0.1:8050/api/v1/catalog) 获取参数 JSON Schema 和端口类型；实验清单记录每个节点的输出表名和字段。服务与命令行共用同一套计算实现。请求结构、数据协议与开源设计参考见[系统设计](DESIGN.md)。

## 存储和验证

默认目录为 `StockResearch/runtime/`。可在启动前设置 `STOCK_RESEARCH_HOME` 指向独立目录。行情写入 `market.duckdb`，实验与在线规划记录写入 `experiments.sqlite3`，每个实验在自己的目录中发布 `results.duckdb`。新下载的日线若有修订会产生新的行情版本。新环境需要联网获取行情，历史实验与市场数据均留在本机。

```bash
python -m unittest discover -s StockResearch/tests -v
```

真实行情集成测试使用已下载的股票快照。测试完整覆盖需要上述范围和股票，空目录会报告跳过对应测试。单元测试另外检查可手算的边界，例如费用、标签到期时间与未来数据截断。

## 研究口径

当前接入的是沪深普通 A 股日线。自选股票池的结果受选股和存续偏差影响。前复权价格用于信号与收益估计，原始价格用于模拟成交。复权序列可以随后续公司行为重算，跨股票比较绝对历史复权价时应考虑这一影响。回测使用日线近似开盘成交，分红送转按等值再投资近似。这里的净值代表历史研究口径，成交队列、逐笔冲击、实际分红到账和券商资产对账需要更细的数据。模型和成交规则见[计算方法](METHODOLOGY.md)。
