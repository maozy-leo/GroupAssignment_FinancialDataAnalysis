# quant lab · 金融研究工作台

quant lab 根据用户提出的问题执行计算或实验，提供可复查的结果、图表和后续研究建议。网页和命令行共享本地对话与实验记录。网页还提供市场概览、行业对比、个股查询和手动数据同步。

## 启动

从仓库根目录执行。使用 Python 3.11，行情库放在 [database/market.duckdb](database/README.md)。数据库、模型密钥和本地实验记录均不入库。

~~~bash
cd Final_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m data_center.app
~~~

本机已有课程环境时，在 `Final_Project/` 可直接用 `../../.venv/bin/python -m data_center.app`。打开 [行情中心](http://127.0.0.1:8050/)或[智能研究](http://127.0.0.1:8050/?view=research)。

## 从问题到报告

1. 在[智能研究](http://127.0.0.1:8050/?view=research)中说明所需结果、样本、时间范围和约束。缺少必要信息时，先补充条件。
2. 直接计算按指定口径取数、计算并核对指标。需要实验时，系统根据目标和已有证据设计检验，按用户约定的条件决定是否继续。
3. 报告先给出结果，再说明数据、方法和限制。展开「研究过程」可核对实际执行的任务、审查意见和证据。未通过审查的计算不进入结论。
4. 在线报告可附带有实测依据、方法和判断标准的后续建议。选择建议会把问题填入编辑框，发送后才启动下一轮。也可以直接追问、修改条件或汇总本对话中已通过审查的研究。
5. 单次结果和汇总报告均可下载为 Markdown。单次实验的图表与原始文件保留在对应回复中。删除对话前请保存需要的文件。详见[研究界面](docs/研究界面.md)。

未指定时间时，默认使用本地行情截止日前两年。按行业抽样时，默认取期初前一个交易日可交易、非 ST 股票中总市值前 5 名，期间固定成分。报告列明实际样本和口径。行业样本不能代表完整行业，原库也缺少可靠的逐项公告及修订时间。

## 研究案例与离线复算

[十二本可独立运行的 Notebook](notebooks/README.md) 复用对话中的注册工具，均保存了实际执行输出。01 至 03 用随附 50ETF 行情研究策略、参数稳定性和方向预测。04 至 06 从本地股票库重建 ST 戴帽、摘帽、复牌、涨跌停和极端涨跌事件，比较匹配对照、异常收益及双重差分估计。

07 至 12 各有一份 [DeepSeek 研究记录和对应 Notebook](notebooks/records/README.md)。案例名链接到实测结果，工作台中的会话还提供决策过程、逐日明细和图表。

| 模块 | 两个研究案例 | 可直接发送给 Agent 的问题 |
|---|---|---|
| [时间序列](docs/时间序列.md) | [收益与波动率预测](notebooks/records/07_return_volatility.md)、[银行股双向协整](notebooks/records/08_bank_cointegration.md) | 600519.SH，2021-01-01 至 2026-12-11，样本外从 2024-01-01，做时序诊断，比较滚动 AR(5) 与零收益，并检验 GARCH、EWMA 和历史方差的 VaR 覆盖。 |
| [树模型](docs/树模型.md) | [随机森林概率校准](notebooks/records/09_tree_calibration.md)、[GBDT 特征消融](notebooks/records/10_tree_ablation.md) | 300750.SZ，2022-01-01 至 2026-12-11，预测未来 1、10 日涨跌，用 GBDT 做特征组消融。 |
| [资产配置](docs/约束配置.md) | [约束有效前沿](notebooks/records/11_constrained_frontier.md)、[滚动配置与费用](notebooks/records/12_rolling_allocation.md) | 对 600036.SH、601318.SH、600519.SH、600900.SH 做均值方差优化，2022-01-01 至 2025-12-31，单股上限 40%，600036.SH 与 601318.SH 合计上限 45%，求最小方差配置和有效前沿。 |

在智能研究中可以直接提问，例如「全市场 ST 戴帽，做 PSM 匹配、DID 和安慰剂检验，事件窗口 20 日」或「全市场涨跌停后 5 日收益，每类抽取 30 个事件」。[工具协议](docs/工具协议.md)列出输入参数和步骤间的表引用。

## 模型与 Docker

打开顶部「模型设置」，填入 DeepSeek API Key 或模型名称并保存。所有网页对话共享这份设置。每项优先使用已保存的输入，留空则读取本机环境变量或本目录的 `.env`，配置项见 [.env.example](.env.example)。点击「恢复本机配置」可清除两项输入。

两个输入框都以星号遮挡内容。刷新或切换标签页后，当前浏览器会话仍可复用设置。输入值仅保存在本机服务内存中，重启服务或结束浏览器会话后需重新设置。网页设置不会修改 `.env` 或命令行配置。连接地址限定为 DeepSeek。运行 `RESEARCH_OFFLINE=1 python -m data_center.app` 会关闭所有在线请求，包括页面覆盖设置。

在线研究记录用户要求和已完成项。独立审查可以要求补足证据、修正假设或重做错误实验。审查缺失、证据不足或预算用尽时，系统停止并说明原因。未配置密钥时保留内置工具的离线规划与本地报告。详见[工作流程与预算](docs/README.md#任务图和反馈)。

在线模式会发送本次问题、当前对话相关的研究计划、工具摘要、必要的接口说明和待审查的研究脚本。行情明细及大表留在本机。页面仅供本机使用，访问同一工作区的人均能查看会话列表。

自定义 Python 还需要启动 Docker，并从 `Final_Project/` 构建 Worker。修改计算库、工具或 Worker 后重新构建。系统不会在宿主 Python 中运行生成的脚本。

~~~bash
# 若 macOS 的 Docker Desktop 未将命令行工具加入 PATH，可先执行下一行
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
docker build -f execution/Dockerfile -t financial-research-worker:1 .
~~~

每个任务只读挂载脚本、测试和已授权行情切片，容器无外部网络。测试与正式执行各用一个新容器。详见[执行环境与权限](docs/README.md#隔离执行)。

## 命令行对话

网页和命令行都通过 [ChatService](orchestration/chat.py) 运行研究，可在两端继续同一段对话。在 `Final_Project/` 运行以下命令，将 `QUESTION`、`FOLLOW_UP` 和 `CONVERSATION_ID` 分别设为研究问题、追问内容和已有会话编号。

~~~bash
python research.py --chat "$QUESTION"
python research.py --conversations
python research.py --chat "$FOLLOW_UP" --conversation "$CONVERSATION_ID"
python research.py --catalog
~~~

`--chat` 默认创建新会话。指定 `--conversation` 可以追问已有结论或修改假设后重新研究。`--conversations` 列出本地会话，`--catalog` 只展示 Agent 可用的 [L2 工具及协议](docs/工具协议.md)。两条查询命令均不发起研究。

## 开发入口

- [研究角色、任务图与实验记录](docs/README.md)
- [Financial Core 函数和时序约定](financial_core/README.md)
- [研究工具清单、调用与错误协议](docs/工具协议.md)
- [对话、历史追问、报告下载与删除](docs/研究界面.md)
- [数据与事件口径](docs/数据与事件.md)
