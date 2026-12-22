# FinRSI · Pre-Kickoff Prototype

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
python3 scripts/privacy_scan.py
```

No pytest installed? Run `python3 -m unittest -v` instead of the first command. Omit `--trace` for compact results. Open `docs/index.html` directly after export. Keep `demo_data.js` alongside it. The web payload wraps the exact trace JSON and requires no server.

可选安装用 `python3 -m pip install -e .`，随后可直接执行 `finrsi demo`。安装所需构建工具不计入上述离线复现。向新目录导出每轮的候选、实际生效版本及拒绝记录可用以下命令。

```sh
PYTHONPATH=src python3 -m finrsi.cli demo --snapshots ops/runs/demo_versions
```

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

**AwesomeRSI / PenguinHarness alignment.** Memory and skills are separate from trajectories and evaluators. Each group exports candidate and active Markdown plus JSON decisions and a rejected log. This is interface-level alignment only. No upstream runtime, verified adapter or official integration is included.

本版依赖调用方提供可信时间、稳定标识符、已核准的结构化指标及结算日。支持校验 5 / 20 期标签，未接入真实交易日历、真实行情、自动语义裁决、外部大模型或正式留出数据。扫描脚本检查工作树中的受限文件、常见凭据和个人信息模式，单列冻结规程中禁令原文的命中。规则扫描不能替代人工审阅。

## 公开口径示例 / Public disclosure example

[巨潮资讯 · 招商银行 2024 年第一季度报告（A 股），第 2 页](https://static.cninfo.com.cn/finalpage/2024-04-30/1219910214.PDF#page=2)列示 2024 年 1–3 月营业收入 86,417 百万元，同比下降 4.65%。报告期末为 3 月 31 日，公开披露日期为 4 月 30 日。若只有日期级记录，4 月 30 日 18 点仍不可用，面板最早于 **2024-05-01T00:00:00+08:00** 放行。若可信实收更晚，以更晚时间为准，交易决策另按交易日历执行。

This public reference illustrates the next-calendar-day rule only. No filing text or real observations enter the synthetic benchmark.

## License / 声明

代码按 [Apache-2.0](LICENSE) 许可，原创文档与书面协议按 [CC BY 4.0](LICENSE-DOCS) 许可。第三方资料权利归原权利人。仅用于科研和协议验证，不构成投资建议。Research only. No investment advice.
