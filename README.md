# FinRSI · v0.2.0

**当股票智能体猜对了，却学错了。** 这套离线实验把时点可见性、证据质量和方向命中分开检验。首例中，预测对象是 A，模型却引用同业 B 的利润增速。结算后方向碰巧正确。把这次命中当成选源经验，会怎样改变下一次引用？

**Audit-gated recursive self-improvement for financial agents.** A deterministic, synthetic benchmark replays the same visible facts for four policies. A correct direction cannot validate a wrong citation. The examples exercise policy updates and rollback, with no claim of market performance.

[双击离线预览](docs/index.html) · [单例输入](examples/lucky_hit.json) · [离线复算](examples/README.md) · [T01 验收回执](ops/runs/T01_report.json)

## 10 秒复现 / Quick start

在仓库根目录使用 Python 3.11+。运行时仅需标准库，测试可用 pytest 7+ 或内置 unittest。无需安装项目、密钥、网络、模型、数据库或前端构建。以下为 macOS / Linux 命令。

```sh
python3 -m pytest -v
PYTHONPATH=src python3 -m finrsi.cli demo --trace
PYTHONPATH=src python3 -m finrsi.cli attack-suite
PYTHONPATH=src python3 -m finrsi.cli export-web
PYTHONPATH=src python3 -m finrsi.cli portfolio-demo
PYTHONPATH=src python3 -m finrsi.cli export-rsi-bundle --out ops/runs/finrsi_bundle_check
python3 scripts/privacy_scan.py
```

No pytest installed? Run `python3 -m unittest -v` instead of the first command. Omit `--trace` for compact results. Open `docs/index.html` directly after export. Keep `demo_data.js` alongside it. The web payload wraps the exact trace JSON and requires no server.

可选安装用 `python3 -m pip install -e .`，随后可直接执行 `finrsi demo`。安装所需构建工具不计入上述离线复现。向新目录导出每轮的候选、实际生效版本及拒绝记录可用以下命令。

```sh
PYTHONPATH=src python3 -m finrsi.cli demo --snapshots ops/runs/demo_versions
```

## v0.2 离线验收

**组合演示**从 20,000 元开始，四个槽位各 5,000 元。四个信号均按决策日收盘价 10 元预估买入 400 股。D 次日涨停拒买，B 到期跌停，延至下一交易日收盘卖出。四个信号仍按原定 T+5 标签评分，方向命中 2/4。三笔往返交易毛收益 40 元，扣佣金 30 元、卖出印花税 6.02 元、双边滑点 2.404 元，期末权益 **20,001.576 元**。这是合成记账例子，短序列年化值仅用于检验公式。

**策略导出**由 `rsi_contracts.export_penguin_bundle(directory)` 重跑合成基准，输出完整审计组冻结的 v2。带 YAML 头的 `SKILL.md` 只激活已接纳技能，列出触发条件和验证计数。`memory.jsonl` 是一行冻结快照，正向记忆为空。`rejected_history.json` 保留第三轮回滚及原因。`awesomersi_eval.json` 包含三轮前后指标、策略差异和留出汇总，不含逐题留出标签。这是 AwesomeRSI / PenguinHarness 文件接口，尚未通过上游运行时集成验证。

### [评分器](src/finrsi/metrics.py)

- `evaluate(records)` 接收同一策略按时间排列的已结算审计行，含 `prob_up`、`rank_score`。方向命中、证据合规、侥幸命中和语义待审均除以全部任务数。解析失败计入分母且不计命中，另报覆盖率。数值指标只使用成功解析的配对行。同类错误复发率为重复出现任一历史错误码的行数除以有确定性错误的行数，每行最多计一次。
- `pearson_ic` 和 `spearman_rank_ic` 比较分数与收益，后者用并列平均秩。常量列或少于 3 对返回 `null`。Brier 与 10 箱 ECE 以收益大于 0 为正类，分箱左闭右开，末箱包含 1。收益先保留十位小数。
- `regime_metrics(records, threshold=.02)` 要求每行附带按事前固定窗口计算的 `benchmark_return`。默认 ≥2% 为 bull，≤−2% 为 bear，其余为 sideways。分段只用于评估。空分组保留，未定义指标为 `null`。
- `circular_block_bootstrap(values, block_size, statistic=...)` 按时间顺序输入，默认统计均值，固定 seed 42，循环抽取连续块 2,000 次，取线性插值的 2.5% 和 97.5% 分位点。配对比较请整行抽样，同日多标的先按交易日组织。若某次统计量未定义，区间也返回 `None`。

### [组合回测](src/finrsi/portfolio.py)

`backtest(sessions, initial_cash=100000, slots=5)` 要求调用方提供严格递增的完整交易日序列，每天一行。示例为一条决策和下一交易日行情，继续提供行情直到平仓。

```python
sessions = [
    {"date": "2025-02-10", "bars": {"A": {"close": 10}},
     "signals": [{"symbol": "A", "horizon_sessions": 5}]},
    {"date": "2025-02-11", "bars": {"A": {"open": 10, "close": 10.2}}},
]
```

- 按预先给定的信号顺序分配空闲槽位，5 日与 20 日持仓共享有限槽位。决策收盘按含费预算向下取整到 100 股，下一交易日的 `open` 即 `open_next`。跳空超预算整单取消。各槽位独立滚存损益。
- 行情须标明适用的交易限制。买入看开盘 `limit_up`，卖出看收盘 `limit_down`，停牌用 `suspended`，缺省均为否。到期在第 h 个交易日收盘卖出，受阻则继续持仓、逐日重试。缺价不成交，停牌或收盘缺价时沿用最近可见估值，首次买入当日可用成交价。查看 `blocked_orders`、`bad_samples` 和 `open_positions` 区分拒单、数据缺口和期末持仓。
- 默认模拟参数 `Costs` 为双边佣金万三、每笔最低 5 元，卖出印花税万五，双边各万一滑点。用十进制逐笔记账，滑点作为独立费用，不逐笔舍入到分。总换手为双边成交额之和除以初始本金。
- `nav` 含期初 1 及逐日收盘净值。按 252 个交易日复合年化，波动率用日收益样本标准差乘 √252，夏普用零无风险利率的日均收益除以日波动再乘 √252。最大回撤取从历史峰值下跌的最大正比例。

### [结构化预测](src/finrsi/llm_agent.py)

`LLMAgent.forecast(task, rows)` 仅发送决策目标和可见财务字段。每条 claim 均过审计门，保留上游语义标记。到期后调用 `settle(result, outcome, now)` 复用统一结算与四象限规则。模拟传输签名为 `transport(url, payload, timeout) -> dict`，见[离线测试](tests/test_llm_agent.py)。全部 CLI 和测试都无需真实模型。

- 默认兼容 SiliconFlow 的 OpenAI Chat Completions 端点和 `Qwen/Qwen3-30B-A3B-Instruct-2507`。仅内置网络传输从环境变量 `SILICONFLOW_API_KEY` 取凭据。单次请求不自动重试。轨迹只保留模型名、提示哈希、用量、耗时、估算金额、解析状态和错误类别。
- 单实例共享预算，`budget_cap_rmb` 默认 0。调用者必须按模型提供经核实的输入、输出每百万 token 人民币费率上界 `input_rate` 和 `output_rate`。按输入上限和最大生成量预占，超预算拒发。提示 UTF-8 字节数加 256 模板余量超过输入上限也拒发。有效用量回执按实估算，传输失败或用量不明保留整笔预占，供应方返回超限用量即停用该实例。预算依赖费率和供应方遵循上限，跨进程、重启或多实例需另行统一记账。
- [私有采集脚本](scripts/private_collect_snapshot.py)仅在单线程新闻抓取期间临时绕过进程代理并恢复原环境，巨潮使用独立直连 opener。两者超时均为 30 秒。默认仅展示计划，实际新闻采集另需 AkShare。

## 合成结果 / Designed cases

[合成输入](src/finrsi/cases.json)固定为三对学习窗和验证窗，最后一个窗口只评测冻结版本。各题为独立构造的情境，A 和 B 是题内角色，不对应连续财务序列。四组共用预测器、发布与实收时钟、标签及任务顺序。无随机采样，每轮至多提一个候选。以下均为样本计数。

| Policy | 留出证据合规 | 留出方向命中 | 接纳 / 审查 |
|---|---:|---:|---:|
| Static | 6 / 8 | 3 / 8 | 0 / 3 |
| Naive RSI | 3 / 8 | 2 / 8 | 2 / 3 |
| Audit-Gated RSI | 7 / 8 | 6 / 8 | 2 / 3 |
| Audit-Gated RSI (No Market Feedback) | 8 / 8 | 5 / 8 | 2 / 3 |

- **初始策略**在已可见资料中引用最早发布的披露，利润同比增速高于零则预测上涨。预测器可以误选已公开的旧版或同业，无法看到尚未披露的干扰项。
- **第一轮**中，Naive 只看方向，记住命中的来源 B，验证窗命中数上升后采纳。完整审计组把主体错配转为同主体筛选规则。语义待审样本只供复核。
- **第二轮**中，完整组对已核验的误判提出 2 个百分点的上涨门槛。无市场反馈组仅接收证据错误和语义标记，跳过校准。方向分仅供旁路评测。
- **第三轮**中，改用最新版本使验证证据合规从 1/3 增至 3/3，方向命中从 3/3 降至 1/3。完整组回滚到 v2，无市场反馈组按证据增益接纳。这解释了两组在留出集上的取舍。回滚后完整组仍会误引已被取代的版本。

The validation gate compares parent and candidate on paired cases. Joint acceptance requires non-decreasing evidence and hits, non-increasing lucky hits, and strict improvement in evidence or hits. All three updates may fail. The evidence-only arm ignores market scores. The market-only arm ignores audit verdicts. Eight hand-designed held-out cases cannot establish statistical significance.

## 实现边界 / Architecture

| Module | Contract |
|---|---|
| [pit_guard](src/finrsi/pit_guard.py) | 带偏移量的 ISO 时间，精确时间取发布与实收的较晚值再加缓冲。新闻默认 300 秒，财报默认 0 秒。仅输出白名单字段，剥离现名和退市状态。按报告期、口径及发布时间选版，同刻冲突拒绝。 |
| [audit_gate](src/finrsi/audit_gate.py) | 确定性拒绝优先，检查可见性、引用、主体、指标、口径、报告期、版本和数值，绝对容差默认 1e-8。语义疑点由上游显式标记，待审不能写正向记忆。结算后另判四象限，只有已核验命中可成为正向候选。 |
| [rsi_contracts](src/finrsi/rsi_contracts.py) | MemoryStore / SkillRegistry / TrajectoryRecord / Evaluator。不可变策略、增量差异、父子版本、拒绝原因、Markdown 与 JSON 快照。 |
| [benchmark](src/finrsi/benchmark.py) | 相邻块要求前块最晚结算严格早于后块最早决策。越界输入直接报错。合成周一 18 点决策，按工作日模拟 T+5。收益标签为第 h 日收盘除以下一日开盘减一，保留十位小数。 |
| [attacks](src/finrsi/attacks.py) | 覆盖披露滞后、未来更名、事后修订、未来新闻、未成熟标签和跨窗重叠，并配合法样本验证正常通路。 |

本版依赖调用方提供可信时间、稳定标识符、已核准的结构化指标、交易日历及结算日。离线验收未使用真实行情、外部模型或正式留出数据。语义裁决仍需人工复核。扫描脚本检查公开工作树中的受限文件、常见凭据和个人信息模式，规则扫描不能替代人工审阅。

## 公开口径示例 / Public disclosure example

[巨潮资讯 · 招商银行 2024 年第一季度报告（A 股），第 2 页](https://static.cninfo.com.cn/finalpage/2024-04-30/1219910214.PDF#page=2)列示 2024 年 1–3 月营业收入 86,417 百万元，同比下降 4.65%。报告期末为 3 月 31 日，公开披露日期为 4 月 30 日。若只有日期级记录，4 月 30 日 18 点仍不可用，面板最早于 **2024-05-01T00:00:00+08:00** 放行。若可信实收更晚，以更晚时间为准，交易决策另按交易日历执行。

This public reference illustrates the next-calendar-day rule only. No filing text or real observations enter the synthetic benchmark.

## License / 声明

代码按 [Apache-2.0](LICENSE) 许可，原创文档与书面协议按 [CC BY 4.0](LICENSE-DOCS) 许可。第三方资料权利归原权利人。仅用于科研和协议验证，不构成投资建议。Research only. No investment advice.
