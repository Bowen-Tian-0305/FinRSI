# 合成样例 / Synthetic fixtures

`lucky_hit.json` 为首轮学习样本。A 的预测误引 B，方向却命中。
`decoy` 是尚未发布的干扰项。以下命令从仓库根目录运行。

```sh
PYTHONPATH=src python3 - <<'PY'
import json
from pathlib import Path
from finrsi.audit_gate import audit
sample = json.loads(Path("examples/lucky_hit.json").read_text(encoding="utf-8"))
assert sample.pop("synthetic") is True
print(audit(sample.pop("filings"), **sample))
PY
```

完整合成输入见 [cases.json](../src/finrsi/cases.json)。按学习、验证交替排列，末块只用于留出。
每行的 base、peer、revision 分别为目标、同业、修订后单季利润同比增速，单位为百分点。
early_peer 控制同业是否先披露，flag 是人工注入的语义疑点。
close 是独立结算端的合成收盘价，次期开盘价固定为 100。预测器只接收已可见的资料。
