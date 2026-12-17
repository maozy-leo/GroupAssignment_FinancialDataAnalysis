# 金融研究工作台

在[智能研究](http://127.0.0.1:8050/?view=research)中输入研究问题，查看计算过程、报告、图表和原始结果文件。每段对话有独立的参数和实验记录。市场、行业、个股页面及手动同步入口仍由行情中心提供。

## 启动

从仓库根目录执行。使用 Python 3.11，行情库放在 [database/market.duckdb](database/README.md)。数据库、模型密钥和本地实验记录均不入库。

~~~bash
cd Final_Project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m data_center.app
~~~

本机已有课程环境时，在 `Final_Project/` 可直接用 `../../.venv/bin/python -m data_center.app`。打开 [行情中心](http://127.0.0.1:8050/)、[智能研究](http://127.0.0.1:8050/?view=research) 或 [参数研究](http://127.0.0.1:8050/?view=research&mode=form)。

## 第一次研究

1. 输入“回测贵州茅台近三年的 20/120 双均线策略”。展开「研究过程」，可核对实际样本、版本、交易成本和计算结果。
2. 追问“最大回撤是哪一天？”工作台会读取本次研究的逐日净值表。
3. 输入“滑点改为 5 个基点”。新实验会复用同口径的行情快照，前一轮结果仍然可查。如需重新读取市场库，可明确写“重新取数”。
4. 新建对话并尝试“比较银行、医药、科技行业双均线和动量，检验不同交易成本”。每个行业分别比较策略，并对两种策略分别测试费用变化。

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

## 命令行与测试

~~~bash
python research.py --catalog
python research.py --request docs/examples/backtest.request.json
python research.py --chat "回测 600519.SH 近三年双均线"
python research.py --conversations
python research.py --chat "最大回撤是哪天" --conversation "替换为上一步返回的对话ID"
python research.py --request docs/examples/ma-compare.request.json
RESEARCH_OFFLINE=1 python -m unittest discover -s tests -v
RESEARCH_OFFLINE=1 RUN_DOCKER_TESTS=1 python -m unittest discover -s tests -v
~~~

新 L2 JSON 请求可直接提供股票池和区间。引用先前产物时请使用持有相应权限的 [Python 上下文](docs/工具协议.md)。旧表单的 `--plan`、`--history`、`--show` 保持兼容。默认测试不调用在线模型，Docker 集成测试需显式启用。需要真实行情的测试在缺库时跳过。

## 开发入口

- [架构、七个角色、任务图与实验记录](docs/README.md)
- [Financial Core 函数、时序和 Notebook 示例](financial_core/README.md)
- [研究工具清单、调用与错误协议](docs/工具协议.md)
- [对话与手动研究界面](docs/研究界面.md)
- [数据与事件口径](docs/数据与事件.md) · [旧接口迁移](docs/复用与迁移.md)
