# FinRSI · v0.6.0

**当股票智能体猜对了，却学错了。** 这套离线实验把时点可见性、证据质量和方向命中分开检验。首例中，预测对象是 A，模型却引用同业 B 的利润增速。结算后方向碰巧正确。把这次命中当成选源经验，会怎样改变下一次引用？

**Audit-gated recursive self-improvement for financial agents.** A deterministic, synthetic benchmark replays the same visible facts for four policies. A correct direction cannot validate a wrong citation. The examples exercise policy updates and rollback, with no claim of market performance.

[双击离线预览](docs/index.html) · [魔搭创空间](https://modelscope.cn/studios/Miumiu35/FinRSI) · [在线交互演示](https://bowen-tian-0305.github.io/FinRSI/) · [单例输入](examples/lucky_hit.json) · [离线复算](examples/README.md) · [T01 验收回执](ops/runs/T01_report.json)

## 10 秒复现 / Quick start

在仓库根目录使用 Python 3.11+。运行时仅需标准库，全量测试使用 pytest 7+。无需安装项目、密钥、网络、模型、数据库或前端构建。以下为 macOS / Linux 命令。

```sh
python3 -m pytest -v
PYTHONPATH=src python3 -m finrsi.cli demo --trace
PYTHONPATH=src python3 -m finrsi.cli attack-suite
PYTHONPATH=src python3 -m finrsi.cli ledger-demo
PYTHONPATH=src python3 -m finrsi.cli skill-demo
PYTHONPATH=src python3 -m finrsi.cli export-web
PYTHONPATH=src python3 -m finrsi.cli portfolio-demo
PYTHONPATH=src python3 -m finrsi.cli export-rsi-bundle --out ops/runs/finrsi_bundle_v06
python3 scripts/privacy_scan.py
```

Omit `--trace` for compact results. Open `docs/index.html` directly. It embeds the synthetic trace and works offline on its own. `export-web` writes a separate copy to `docs/demo_data.js`.

可选安装用 `python3 -m pip install -e .`，随后可直接执行 `finrsi demo`。安装所需构建工具不计入上述离线复现。向新目录导出每轮的候选、实际生效版本及拒绝记录可用以下命令。

```sh
PYTHONPATH=src python3 -m finrsi.cli demo --snapshots ops/runs/demo_versions
```

## v0.6.0 可执行结构化技能算子与跨模型复核

[R08 三模型配对复盘](docs/prompt_comparison.md)中，`v3_decoupled` 的 75/75 次调用解析成功，71/72 份预测通过证据审计。加入自由文本 Critic 规则后，两款模型的验证命中数下降，另一款的 RankIC 从 +0.731 降至 −0.528。三条规则均回滚。每个验证窗只有 8 题，结果只用于诊断，无法证明样本外收益。

[Executable Structured Skill Operators](src/finrsi/skills.py) 把五种操作编码为可校验、可哈希的策略字符串。用 `skill-demo` 可以离线核对两次原始引用审计、一次校准接纳和一次回滚。

- `op:filter_same_issuer`、`op:filter_latest_vintage` 只筛选进入提示的事实。审计始终读取完整可见原件，保留同行干扰项和历史修订。
- `op:align_direction_prob` 将相互矛盾的方向与概率调至中性。`op:shrink_confidence:alpha=0.5` 把概率向 0.5 收缩一半，`op:cap_confidence:max_dev=0.2` 将概率限制在 [0.3, 0.7]。这些操作只改 `prob_up`，复用原预测并重新审计，无需额外模型调用。
- 每轮先处理主体错配和过期引用。只有当轮学习窗中解析成功、审计通过的已结算预测能参与校准，至少四条才能拟合收缩或限幅参数。两种算子各最多接纳一次。
- 联合验证门先禁止证据通过数或命中数下降、侥幸命中数上升。前两项任一增加即可接纳。三项持平且双方都有 Brier 时，降低至少 0.01 才接纳，恶化超过 1e-12 以 `brier_regressed` 回滚，其余记为 `no_strict_gain`。缺少 Brier 时沿用原有计数规则。

### R11 · 跨模型复核 · 4 个匿名行业 × 3 轮滚动验证 + HeldOut

两款模型按 `v3_decoupled` 协议运行四组实验，使用完全相同的 56 个冻结任务（4 个行业 × 14 个决策日）和同一份只读新闻归档。任务与新闻的校验值分别一致。Qwen3-14B 的四组结果沿用 R09。

与各自的 Static 相比，可执行技能组在两款模型上的 HeldOut Brier 和 ECE 均下降，证据通过数（EvOK）、方向命中数（Hits）和 RankIC 均未变。

滚动验证按 `Val_1 → Val_2 → Val_3` 排列。接纳当轮的验证数据也用于选择策略。Brier 和 ECE 越低越好。

| 模型 | 实验组 | 接纳/评审 | 滚动 Brier | 滚动 ECE | HeldOut Brier | HeldOut ECE | HeldOut EvOK | HeldOut Hits | HeldOut RankIC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-14B` | Static | 0/0 | 0.1359 → 0.3900 → 0.3431 | 0.2438 → 0.4750 → 0.4250 | 0.4031 | 0.5250 | 8/8 | 4/8 | -0.193 |
| `Qwen/Qwen3-14B` | Naive Prompt | 0/3 | 0.1359 → 0.3900 → 0.3431 | 0.2438 → 0.4750 → 0.4250 | 0.4031 | 0.5250 | 8/8 | 4/8 | -0.193 |
| `Qwen/Qwen3-14B` | Audit-Gated Prompt | 1/3 | 0.1359 → 0.3900 → 0.3675 | 0.2438 → 0.4750 → 0.5000 | 0.4106 | 0.5375 | 8/8 | 4/8 | -0.368 |
| `Qwen/Qwen3-14B` | Audit-Gated Executable Skill | 1/3 | 0.1359 → 0.3900 → 0.2605 | 0.2438 → 0.4750 → 0.0563 | 0.2713 | 0.4125 | 8/8 | 4/8 | -0.193 |
| `Qwen/Qwen2.5-32B-Instruct` | Static | 0/0 | 0.2588 → 0.3150 → 0.2737 | 0.2125 → 0.3750 → 0.1875 | 0.2475 | 0.4500 | 8/8 | 5/8 | -0.647 |
| `Qwen/Qwen2.5-32B-Instruct` | Naive Prompt | 0/3 | 0.2588 → 0.3150 → 0.2737 | 0.2125 → 0.3750 → 0.1875 | 0.2475 | 0.4500 | 8/8 | 5/8 | -0.647 |
| `Qwen/Qwen2.5-32B-Instruct` | Audit-Gated Prompt | 0/3 | 0.2588 → 0.3150 → 0.2737 | 0.2125 → 0.3750 → 0.1875 | 0.2475 | 0.4500 | 8/8 | 5/8 | -0.647 |
| `Qwen/Qwen2.5-32B-Instruct` | Audit-Gated Executable Skill | 1/3 | 0.2388 → 0.2541 → 0.2491 | 0.1219 → 0.0625 → 0.0469 | 0.2405 | 0.3750 | 8/8 | 5/8 | -0.647 |

两款模型各接纳一次概率收缩算子  `op:shrink_confidence:alpha=0.25`。Qwen3-14B 到第 3 轮才接纳该算子。Qwen2.5-32B-Instruct 在第 1 轮就接纳了它，随后两轮的 Brier 和 ECE 均低于同期 Static。两个文本组的 12 条提案中，只有 Qwen3-14B 在第 2 轮接纳了 1 条，留出集上的 Brier 和 ECE 随后均高于 Static。

**两款模型共用同一批 HeldOut 任务，每款仅 n=8（4 个行业 × 2 个决策日）。样本过小，无法据此认定差异具有统计显著性或推断样本外交易超额收益（alpha）。**

### 配对消融运行说明

[私有脚本](scripts/private_run_exec_rsi.py)默认预检。以下命令只读本地 FactorLab 面板，需 PyArrow，可通过 `--factorlab-dir` 或 `FACTORLAB_DIR` 指定根目录。预检不访问数据库、不请求模型、不创建运行目录。

```sh
python3 scripts/private_run_exec_rsi.py --dry-run --no-db
```

在 2026-04-01 至 2026-11-19 的交易日历内固定选取 14 个互不重叠的决策日，每日从四个匿名行业各选一个目标，共 56 题。每题附一个同行干扰事实。每两日为一块，依次完成三对 Learn / Val，最后单独评估 HeldOut。脚本的 `blocks` 记录进入各块时的策略成绩，`rounds` 另列候选成绩。上表按 R11 展示滚动验证结果，接纳当轮列出获选策略的成绩。

默认模型为 `Qwen/Qwen3-14B`，`--model` 可选 R08 三款模型之一。默认运行全部四组，`--arms` 可指定子集。静态组 `static` 固定 V0，`naive_prompt` 使用全部方向反馈且只看验证命中数，`gated_prompt` 使用受审计约束的文本提案，`gated_exec` 在本地提出算子。后两组采用联合验证门。相同模型和提示摘要共享一次响应。

只有显式 `--live` 才会使用宿主的 SiliconFlow 凭据并产生费用。实跑默认只读本机新闻库，按实收时间加 300 秒、回看 7 天，每题最多取 3 条脱敏摘要。加 `--no-db` 可使用空新闻。指定 `--reuse-v0 <run_dir>` 时沿用已归档的新闻，仅接受专属目录内完成静态组的运行，复核模型、计划摘要、任务、新闻及 V0 预测，拒绝不匹配的归档。

**预算账本按模型隔离。** 在 `local_private/t09_exec_rsi/` 下，默认模型 `Qwen/Qwen3-14B` 沿用 `budget.log`，其他模型使用 `budget_<slug>.log`（将模型名中的 `/` 换成 `_`），例如 `budget_Qwen_Qwen2.5-32B-Instruct.log`。同一模型跨运行加锁累计，每个模型的硬上限为 ¥20，各模型互不占用额度。

默认 `--timeout 60`、单次运行 `--budget-cap 16`。每次按输入 10,240、输出 1,024 token 和每百万 token ¥30/¥60 预占 ¥0.36864，未知用量保留预占。实跑前须核实费率，预算不足可能提前结束。运行子目录保存 `plan.json`、冻结输入和各组私有轨迹。先查 `summary_exec_rsi_sanitized.json` 的 `complete`，再比较汇总指标。文本规则仅以摘要标识，留出集仅报告汇总。

## v0.4.0 预测与审计分工

`schema_mode="v3_decoupled"` 将预测输出限定为 `direction`、`prob_up`、`rank_score`、`claims`、`counter_evidence`、`falsification_condition`、`uncertainty_notes`。额外字段会导致解析失败。一般风险备注只供校准。逐条核对引用时，确定性错误优先拒绝。其余样本仅在目标主体的同一指标、同一报告期出现多个可见口径，或可信上游提供 `context_conflicts` 时待审。外部标注可用代码列表或含 `code` 的对象列表，后者可附 `citation` 和 `reason`，均不进入模型提示。旧版协议继续可用。

### 私有三模型配对

以下命令只做离线预检，依赖 PyArrow、私有历史归档和 FactorLab 快照。可通过 `FACTORLAB_DIR` 指定根目录。公开合成示例不需要这些依赖。

```sh
python3 scripts/private_run_multimodel.py 20261223T081245-6be9b58fc0 --dry-run \
  --expect-sha256 a19199b6010c35e1848e721583d229fd8831c4e87150fbd29efd8776c5c74f78
python3 scripts/private_run_forward_v0.py freeze --dry-run
python3 scripts/private_run_forward_v0.py commit --dry-run
```

[多模型脚本](scripts/private_run_multimodel.py)核验归档、16 个历史任务、76 条脱敏新闻及 25 次原请求。预检输出共同消息与各模型的请求摘要。默认依次评测 `Qwen/Qwen3-14B`、`Qwen/Qwen2.5-14B-Instruct`、`Qwen/Qwen2.5-32B-Instruct`，可用 `--models` 后接空格分隔的子集。每个模型独立完成 8 次学习预测、一次 Critic 提案和 8 对验证。证据通过数与方向命中数都不能下降，侥幸命中数不能上升，且前两项至少一项改善才接纳。提案无效时只补完父策略评估，标为未完成。传输中断按失败回滚，不自动重试。

真实调用需显式将 `--dry-run` 改为 `--live`，保留上述指纹，并在宿主配置 SiliconFlow 凭据。默认 `--timeout 60`，`--budget-cap 10`。独立预算文件 `local_private/t08_multimodel/budget.log` 跨模型、跨运行锁定累计上限 10 元。沿用每百万输入和输出 token 分别 30 元和 60 元的保守计费上界，实跑前须核对费率。每次预占 0.36864 元，有效回执按用量修正，未知用量保留预占。预算不足会提前终止。每次运行在该目录下新建子目录，详细轨迹仅供私有复核。`summary_multimodel_sanitized.json` 按模型与窗口汇总 Audit-Gated RSI 的证据、命中、相关性、校准、耗时和成本。先看 `complete`，再比较指标。本脚本未另跑 Naive 组。

### 冻结 V0 前瞻

[前瞻脚本](scripts/private_run_forward_v0.py)默认只预览。写入操作逐个加 `--live`，只有预测承诺会请求模型。私有目录为 `local_private/forward_v0/`，预算与三模型实验分开。预检中的 `blockers` 列出尚未具备的实跑条件。

1. `freeze` 固定模型、协议摘要、空技能集和真实冻结时间，首次写入 `policy_v0.json` 后禁止改绑。默认使用 Qwen3-14B，首次冻结可用 `--model` 指定其他候选。预览不会冻结。
2. `commit --date YYYY-MM-DD --limit-symbols 2` 按采集器固定顺序取前两只，省略参数时取北京时间当天与全部 20 只。须在决策日 18:00 前冻结，在该截点至次交易日 09:30 之间承诺。通过 `--calendar-path`、`FINRSI_CALENDAR` 或私有目录的 `sessions.json` 提供可信的完整交易日升序 JSON 数组，日期格式为 `YYYY-MM-DD`。否则尝试 FactorLab 虚拟环境中的本地 AkShare 日历。缺少决策日或随后五个交易日时拒绝实跑，不按工作日推算。
3. 输入使用截点前完成的最新 FactorLab 快照，核对文件摘要，日期级财报须在披露次日且快照已可见。仅处理当日已完成且校验通过的采集分片，新闻取发布时间与实收时间中较晚者再加 300 秒。模型只接收按标的去重的提及次数，缺少可见分片时传 `null`，18:10 的采集不能回填。账本仅含承诺白名单和链式校验字段。预测原件、审计结果和输入依据另存私有目录，解析成功的预测均承诺，避免事后挑选。
4. `settle` 只处理已到期项，交叉核对行情交易序列，按 `P[t+5] / O[t+1] - 1` 追加结算。数据滞后或缺价时保留待结算状态。`verify` 只读验链，可加 `--expected-head` 对照外部留存链头。三个账本命令默认使用 `ledger.jsonl`，也可用 `--ledger-path` 指向同一独立脱敏账本。切换路径会切换账本，公开前仅复制已验链的 JSONL。

## 合成演示与离线验收

**8 项诊断**保留披露滞后、未来更名、事后修订、未来新闻、未成熟标签和跨窗重叠六项检查。新增两项均含正对照。互换 A 和 B 的主体标识后，新主体的引用应通过，原引用应被拒绝。将财报值从 5 调高 `1.01e-8` 后，旧值应被拒绝，复算值应通过。扰动 `0.99e-8` 时旧值仍在容差内。8/8 只反映这些构造样例的检查结果。

**冻结版本前瞻账本**用 `ledger-demo` 演示冻结节点 v2 预测上涨、到期收益 −1%、承诺行保持原样，以及篡改预测方向后验证失败。演示只写临时合成文件。调用[账本接口](src/finrsi/forward_ledger.py)时，每个独立版本树使用单独的 JSONL 文件。

1. 从已接纳节点取 `policy_node_id` 和 `policy_sha256`。向 `commit_prediction` 提供真实冻结时间、预测、下一交易日开盘和第 5 或 20 个交易日收盘，要求 `frozen_at < as_of ≤ committed_at < open_at < due_at`。同一节点、截点、别名和周期只能承诺一次。节点的摘要和冻结时间不得变更。
2. 由独立行情源按固定期限计算收益。仅在 `now ≥ settled_at = due_at` 时，`settle_prediction` 按原 `entry_id` 追加一次结果。实际运行时保留系统时钟，显式传入 `now` 仅供受控回放。
3. `verify_ledger` 从头复算每行除 `payload_sha256` 外的规范 JSON 摘要，包含前一行摘要 `prev_hash`，并重查时序和唯一性。成功返回承诺、已结算、待结算数量与链头，失败抛出 `ValueError`。写入使用 POSIX 文件锁。须在账本之外独立保存最新链头，传入 `expected_head` 才能识别整段删尾或全链重写。真实冻结时刻、交易日历与收益来源仍由调用方核验。

**组合演示**从 20,000 元开始，四个槽位各 5,000 元。四个信号均按决策日收盘价 10 元预估买入 400 股。D 次日涨停拒买，B 到期跌停，延至下一交易日收盘卖出。四个信号仍按原定 T+5 标签评分，方向命中 2/4。三笔往返交易毛收益 40 元，扣佣金 30 元、卖出印花税 6.02 元、双边滑点 2.404 元，期末权益 **20,001.576 元**。这是合成记账例子，短序列年化值仅用于检验公式。

### 三区记忆与版本树

`export-rsi-bundle` 重跑合成基准，导出完整审计组的冻结策略 v2。三个区域有各自的写入条件。

| 文件 | 写入条件 | 本例 |
|---|---|---|
| `validated_memory.jsonl` | 引用主体匹配、证据通过、方向命中且跨期验证接纳 | 一行快照，正向记忆为空。Naive 组误记的 B 不进入此区 |
| `forbidden_patterns.jsonl` | 学习窗确定性拒绝，按错误码去重，附规避规则 | `wrong_symbol`、`superseded` |
| `rejected_proposals.json` | 独立验证未通过，保留差异、前后指标和原因 | 第三轮回滚 `latest_version`，保留以后复验资格 |

`version_tree.json` 记录根节点、父子关系、不可变策略、SHA-256、审查决策和当前节点。`VersionStore.branch_from(node_id)` 仅把当前指针移至已接纳节点，下一次审查从该节点扩展，保留原分支。因引用已被修订的事实而记录 `superseded`，和因验证命中数下降而回滚修正提案，是两个独立决定。

`SKILL.md` 只激活已接纳技能。`awesomersi_eval.json` 含审查轨迹和留出汇总，不含逐题留出标签。`memory.jsonl` 与 `rejected_history.json` 分别保留正向快照与回滚档案的兼容副本。文件接口尚未通过 AwesomeRSI / PenguinHarness 上游运行时集成验证。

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

`LLMAgent.forecast(task, rows)` 仅发送决策目标和可见财务字段。每条 claim 均过审计门，保留上游语义标记。到期后调用 `settle(result, outcome, now)` 复用统一结算与四象限规则。模拟传输签名为 `transport(url, payload, timeout) -> dict`，见[离线测试](tests/test_llm_agent.py)。公开 CLI 和测试均无需真实模型。

**语义分级**先检查确定性错误，再处理语义冲突。旧 `semantic_flags` 非空仍待审。`schema_mode="v2_enum"` 要求以下两个数组，允许为空。

```json
{
  "uncertainty_notes": ["市场情绪可能在披露后反转"],
  "semantic_conflicts": [
    {"code": "ambiguous_issuer", "citation": "F1", "reason": "担保责任主体尚未厘清"}
  ]
}
```

一般市场不确定性仅供校准。冲突须绑定同次预测中某条 claim 的引用及具体原因。允许 `ambiguous_issuer`、`conflicting_basis`、`unverified_event_stage`、`unlinked_claim`。未知码保留原值，标记 `unknown_conflict_code` 并待审。模型输出缺失绑定或格式错误计解析失败。两种情况都禁止正向学习。程序检查结构，仍需人审核对模型是否将实质冲突错写为普通备注。

**提示词对照**的设计和脱敏历史结果见[试点复盘](docs/prompt_comparison.md)。v2_enum 真实配对在第四次请求中断，R08 和 R09 记录了 v3 的配对结果。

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
| [attacks](src/finrsi/attacks.py) | 六类时点泄露检查，加上反事实主体互换和数值扰动诊断。 |

本版依赖调用方提供可信时间、稳定标识符、已核准的结构化指标、交易日历及结算日。公开合成测试不使用真实行情、外部模型或正式留出数据。私有预检读取冻结历史行情和本地快照。语义裁决仍需人工复核。扫描脚本检查公开工作树中的受限文件、常见凭据和个人信息模式，规则扫描不能替代人工审阅。

## Related Work & Positioning

**当市场奖励了错误推理，哪些经验值得保留？** FinRSI 在同一批预测上分开计算证据错误、命中和待审，再观察后续窗口中错误是否复发。判断审计误杀需要独立人审，单凭待审率下降无法回答。下表比较研究问题与机制，各文献的样本、任务和指标不同，不能据此排序。

| 工作 | 已有贡献 | FinRSI 的研究切入点 |
|---|---|---|
| [FactorMiner (2026)](https://arxiv.org/abs/2602.14670) | 在因子挖掘中用模块化技能和经验记忆积累成功模式与失败约束 | 区分确定性证据错误与暂未通过跨期验证的提案 |
| [X-Alpha (2026)](https://arxiv.org/abs/2607.08332) | 用持久研究记忆连接假设生成、因子实现与实验反馈 | 追踪一次错引却命中的反馈，检验它是否污染后续选源 |
| [AQuA (2026)](https://arxiv.org/abs/2608.12841) | 固定数据划分与评估器，在受限空间中迭代因子或模型配置 | 在相同验证窗上逐轮比较父子策略，允许连续回滚 |
| [FinForesight (2026)](https://arxiv.org/abs/2611.01621) | 在限时点检索下评估预测，并单列反事实和财务计算诊断 | 对引用做主体互换与数值扰动，观察错误能否通过学习门 |
| [Darwin Gödel Machine (2025)](https://arxiv.org/abs/2505.22954) | 保存编码智能体档案，从历史版本继续演化并评测修改 | 仅存策略节点，手动选取已接纳父节点，不修改源码或自动搜索 |
| [McLean & Pontiff (Journal of Finance, 2016)](https://doi.org/10.1111/jofi.12365) | 比较股票收益预测变量在样本内、样本外及发表后的表现 | 分开报告历史回放和版本冻结后的事前承诺，按各自冻结时点起算 |

## 公开口径示例 / Public disclosure example

[巨潮资讯 · 招商银行 2024 年第一季度报告（A 股），第 2 页](https://static.cninfo.com.cn/finalpage/2024-04-30/1219910214.PDF#page=2)列示 2024 年 1–3 月营业收入 86,417 百万元，同比下降 4.65%。报告期末为 3 月 31 日，公开披露日期为 4 月 30 日。若只有日期级记录，4 月 30 日 18 点仍不可用，面板最早于 **2024-05-01T00:00:00+08:00** 放行。若可信实收更晚，以更晚时间为准，交易决策另按交易日历执行。

This public reference illustrates the next-calendar-day rule only. No filing text or real observations enter the synthetic benchmark.

## License / 声明

代码按 [Apache-2.0](LICENSE) 许可，原创文档与书面协议按 [CC BY 4.0](LICENSE-DOCS) 许可。第三方资料权利归原权利人。仅用于科研和协议验证，不构成投资建议。Research only. No investment advice.
