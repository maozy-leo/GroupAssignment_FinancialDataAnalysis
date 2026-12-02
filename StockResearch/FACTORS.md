# 股票因子库与快照

每次研究从一个行情快照选择股票与交易日。因子可按需从下列接口获取，支持不同来源合并成一份有版本的因子快照。研究图可以把同一份预先发布的因子值接入评分、选股、组合或监督学习，回放时按快照 ID 读取。

| 来源 | 可选因子 | 获取方式与单位 |
| --- | --- | --- |
| BaoStock | `pe_ttm`、`pb_mrq`、`ps_ttm`、`pcf_ncf_ttm`、`turn` | 通过在线日频接口读取提供方发布的比率。前四项单位为倍数，换手率存百分数。例如 `0.312` 表示 0.312% |
| Microsoft Qlib Alpha158 | `kmid` 和 `rocN`、`maN`、`stdN`，其中 $N$ 可取 5、10、20、30、60 | 按 v0.9.7 发布的定义，在选定快照逐股计算 16 个无量纲特征。ROC 的分子是过去收盘价，近期上涨时其值会下降 |
| Technical Analysis Library | `rsi14`、`mfi14`、`bollinger_p20` | Python 包 `ta==0.11.0` 的原生指标函数。RSI 和 MFI 取 0 至 100，布林带位置按比率展示，价格超过上下轨时可在区间 [0,1] 之外 |

完整标识由来源前缀和因子名组成，例如 `baostock.pb_mrq`、`qlib.roc20`、`ta.rsi14`。[BaoStock 日频字段说明](https://baostock.com/mainContent?file=DailyUpdates.md) · [Qlib Alpha158 定义](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/data/loader.py) · [ta 原生实现](https://github.com/bukosabino/ta/tree/0.11.0)

历史仓宽表固化以上 24 列。本地因子目录另提供 `ta.ema20` 和 `ta.williams_r14`，支持按需同步，还可登记和发布任意 `research.*` 因子。每项定义带说明、公式、单位、版本、来源、可用时点约定。可用 `fl_` 版本在研究图和独立回测之间共享同一次发布。[因子库协议与发布示例](factor_library/README.md)

## 调用示例

```python
from StockResearch.factors import FactorStore
from StockResearch.market import StockMarket

market = StockMarket()
store = FactorStore(market)
market_id = market.snapshots()[0]["snapshot_id"]
factor_id = store.materialize(market_id, ["baostock.pb_mrq", "qlib.roc20", "ta.rsi14"])
metadata = store.describe(factor_id)
pb = store.panel(factor_id, "baostock.pb_mrq", market_id)
```

`materialize` 优先复用与行情匹配的本地因子版本和已入库观测，按需获取或计算，然后验证并原子发布。相同行情、定义、计算版本与数值可复用同一 ID。每个清单含 `market_snapshot_id`、市场指纹、因子定义与单位、来源链接、版本、覆盖率、发布时间与全文 SHA-256。数值按日期、股票、因子键保存在行情库旁的 `factors.duckdb`。回放和跨期检验可以只读取 `panel`，其输出的行与列和指定行情完全对齐。不同市场快照的数据不能混接。

## 时点与质量

- 因子在日线收盘后可用于决策。市场后续调整复权序列和财务历史修订可能改变下一次抓取得到的值。一个历史下载版本代表当次取得的记录，真正的逐日历史版本需连续归档各日发布数据。
- BaoStock 提供的 PB 使用最近披露的账面权益，PCF 分母是滚动现金及现金等价物净增加额。下载时检查每个股票与交易日的键，并将返回的未复权收盘和当前行情逐项核对。供应商的空值保留，经济含义有效的负值保留。若 BaoStock 明确报告会话失效，系统在原总超时内重建一次连接，重新获取本次完整请求。持续失败时原有版本仍然可用。
- RSI、布林带、Qlib 价量特征中的价格使用前复权数据。MFI 使用原始高低收和成交股数估计每日资金流，因此需要考虑除权除息日价格变化的影响。Qlib 的 MA 与 STD 沿用其允许初始短窗口的语义，ROC 需要完整滞后。停牌日因子输出为空，后续滚动计算仍遵循来源价格序列。
- 清单覆盖率按上市股票实际交易日记录计算。上市前、停牌、缺值、预热不足和零分母均可在面板中表现为缺失。一个因子若全期都无有效观测会终止整批发布，已发布快照继续可读。

## 真实接口核对

在市场快照 `bs_a2b80c94203fd8a4f3f535e7`，八只股票、1,676 个交易日上，一次组合抓取和计算 24 个因子，归档 321,792 个因子单元（包括预热空值）。快照 `fac_c56dca2ee1aadc606e1db945` 中 2024-12-31 的招商银行市净率为 0.989082 倍，市盈率为 6.793469 倍，换手率为 0.312%，RSI14 为 59.6832。验证包括远端收盘或日期变化时拒绝混入旧行情、连续两次物化得到同一 ID、下载失败后仍能读取旧值、原生库结果逐项核对及截短未来行情后的前缀一致性。
