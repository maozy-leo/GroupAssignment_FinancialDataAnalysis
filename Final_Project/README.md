# 金融研究工作台

网页和命令行共用一套多 Agent 研究流程。在[智能研究](http://127.0.0.1:8050/?view=research)中输入研究问题，查看计算过程、报告、图表和原始结果文件。每段对话有独立的参数和实验记录。市场、行业、个股页面及手动同步入口仍由行情中心提供。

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

## 第一次研究

1. 输入“回测贵州茅台近三年的 20/120 双均线策略”。展开「研究过程」，可核对实际样本、版本、交易成本和计算结果。
2. 追问“最大回撤是哪一天？”工作台会读取本次研究的逐日净值表。
3. 输入“滑点改为 5 个基点”。新实验会复用同口径的行情快照，前一轮结果仍然可查。如需重新读取市场库，可明确写“重新取数”。
4. 继续输入“比较第一次和第二次研究，写一份最终研究报告”。工作台会核对原始文件，汇总两次回测的费用和表现。点击「下载完整报告」保存 Markdown 文件。
5. 新建对话并尝试“比较银行、医药、科技行业双均线和动量，检验不同交易成本”。每个行业分别比较策略，并对两种策略分别测试费用变化。

在「历史对话」中可逐条删除。确认后会永久删除整段对话及专属文件，其他对话引用的文件会保留。请先下载需要留存的结果。详见[报告与对话管理](docs/研究界面.md#汇总多轮研究)。

也可研究“600519.SH、000858.SZ、600036.SH 近两年的低波动因子”或“DID 处理组 600519.SH，对照组 000858.SZ，干预日 2025-06-01”。这些是功能示例，样本和假设需按研究问题选择。

未指定时，对话使用本地行情截止日前两年。按行业抽样时，银行、医药、科技分别对应 J66 货币金融服务、C27 医药制造业、I65 软件和信息技术服务业。默认冻结期初前一个交易日非 ST、可交易股票中总市值前 5 名，可写“前 10 只”。报告列明实际样本。该样本不能代表完整行业。原库缺少可靠的逐项公告及修订时刻。

## 模型与 Docker

内置工具可以完全离线使用。运行 `RESEARCH_OFFLINE=1 python -m data_center.app` 会关闭全部在线模型请求。可按 [.env.example](.env.example) 配置本目录的 `.env`，已有文件请勿覆盖。当前提供 DeepSeek 适配，模型名由 `DEEPSEEK_MODEL` 指定。模型无响应或输出未通过结构校验时，内置研究可转为本地规则。自定义 Python 生成和独立代码审查需要可用模型。

在线模式会发送本次问题、当前对话相关的研究计划、工具摘要、必要的接口说明和待审查的研究脚本。行情明细及大表留在本机。页面仅供本机使用，访问同一工作区的人均能查看会话列表。

自定义 Python 还需要启动 Docker，并从 `Final_Project/` 构建 Worker。修改计算库、工具或 Worker 后重新构建。系统不会在宿主 Python 中运行生成的脚本。

~~~bash
# 若 macOS 的 Docker Desktop 未将命令行工具加入 PATH，可先执行下一行
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
docker build -f execution/Dockerfile -t financial-research-worker:1 .
~~~

每个任务只读挂载脚本、测试和已授权行情切片，容器无外部网络。测试与正式执行各用一个新容器。详见[执行环境与权限](docs/README.md#隔离执行)。

## 命令行对话

在 `Final_Project/` 运行以下命令。网页和命令行都通过 [ChatService](orchestration/chat.py) 运行研究，可在两端继续同一段对话。

~~~bash
python research.py --chat "回测 600519.SH 近三年 20/120 双均线，滑点 2 个基点"
python research.py --conversations
python research.py --chat "最大回撤是哪天" --conversation "替换为首次回复中的 conversation_id"
python research.py --chat "仅把滑点改为 5 个基点" --conversation "替换为同一 conversation_id"
python research.py --catalog
~~~

`--chat` 默认创建新会话。指定 `--conversation` 可以追问已有结论或修改假设后重新研究。`--conversations` 列出本地会话，`--catalog` 只展示 Agent 可用的 [L2 工具及协议](docs/工具协议.md)。两条查询命令均不发起研究。

## 回归测试

~~~bash
RESEARCH_OFFLINE=1 python -m unittest discover -s tests -v
RESEARCH_OFFLINE=1 RUN_DOCKER_TESTS=1 python -m unittest discover -s tests -v
~~~

默认测试不调用在线模型，缺少行情库时跳过依赖行情的用例。第二条命令启用真实 Docker 隔离测试，需要先构建当前版本的镜像。

### 真实模型端到端验收

准备好行情库、当前版本的 Worker 镜像和 `.env` 后，在 `Final_Project/` 下执行以下命令。它会调用计费接口，在本机研究区留下两段新对话。不要开启 `RESEARCH_OFFLINE`。

```bash
python -m tests.live_e2e
```

[在线测试](tests/live_e2e.py)通过 Dash 的发送与刷新回调提交研究，并通过产物接口下载图表和明细。它要求每个在线角色返回独立的服务端回执，拒绝被截断或未通过结构校验的输出。数据准备与已知方法的工具映射由本地代码执行。

1. 比较双均线和动量策略，核对两个策略各自的三档成本、基准收益、最大回撤、滑点及等权风险。追问须引用同一次研究。
2. 在新会话中定制连续上涨事件统计。检查 Tool 到 Code 的转交、实际断言数、测试与执行容器的退出码，以及候选工具记录。[独立复算](tests/live_oracle.py)只读取冻结行情，核对三个指标和 CSV 的每个事件日期及收益。预期值不会发给模型。

测试通过后可用输出的会话编号打开 `http://127.0.0.1:8050/?view=research&conversation=会话编号` 复查。实时模型的代码和测试可能随调用变化，执行失败时会保留实验记录。

### 复杂研究验收

另可在相同环境执行 `python -m tests.complex_live`。[复杂验收](tests/complex_live.py)会调用计费接口，提交六段独立研究、一次调费重算和一次历史追问。测试依赖本地 2023 至 2025 年行情及期前预热数据，默认单元测试不会执行它。

| 研究 | 核验内容 |
| --- | --- |
| 跨行业策略 | 三个行业各冻结四只股票，比较两种策略及 1、1.5、2 倍成本。只改变滑点后检查成分和行情快照，追问指回第一次实验。 |
| 复合因子 | 比较动量、低波动和两个截面标准分数的等权组合。按 1、5、10 日分别复算 IC、Rank IC、分组毛收益和 Newey–West 统计量。 |
| 模拟双重差分 | 核对四格日均收益、干预前趋势、中点时间安慰剂和六只证券中任选两只作为处理组的全部置换。 |
| 机器学习 | 三个预测期限各做五折扩张窗口验证。按成熟标签重建训练范围及多数类基准，用 scikit-learn 独立复算评分。 |
| 组合 | 用样本外起始日前的收益估计一次配置，独立检查单股上限、最优性、两组净值和风险贡献。 |
| 配对事件 | 通过 Code Agent 在 Docker 中生成并检验研究程序。用标准库独立核查滚动价差、持有方向、事件边界与逐行 CSV。 |

示例中的干预日期和处理组是人为设定的，置换分布仅作描述性参照。多日收益可能重叠，组合配置实验报告毛收益，历史统计不能直接解释为可交易收益。

## 开发入口

- [架构、七个角色、任务图与实验记录](docs/README.md)
- [Financial Core 函数、时序和 Notebook 示例](financial_core/README.md)
- [研究工具清单、调用与错误协议](docs/工具协议.md)
- [对话、历史追问、报告下载与删除](docs/研究界面.md)
- [数据与事件口径](docs/数据与事件.md)
