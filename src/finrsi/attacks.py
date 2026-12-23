"""Adversarial checks with positive controls, executable even without pytest."""
from .audit_gate import assess
from .benchmark import FIELDS, TARGET
from .pit_guard import check_windows, feedback, news_snapshot, snapshot


def _refused(call, message):
    try:
        call()
    except ValueError as exc:
        return str(exc) == message
    return False


def attack_suite():
    early = "2025-01-01T18:00:00+08:00"
    cutoff = "2025-02-03T18:00:00+08:00"
    later = "2025-02-10T15:00:00+08:00"
    end = "2025-02-17T15:00:00+08:00"
    row = dict(FIELDS, symbol="A", id="original", value=5, pub_date="2025-02-02",
               name="*ST示例退", delisted_at=end, current_status="delisted")

    def get(rows, when):
        return snapshot(rows, "A", FIELDS["metric"], FIELDS["basis"], when)

    clean = get([row], cutoff)
    revision = dict(row, id="corrected", value=-3, pub_date="2025-02-08")
    rows = [row, revision]
    forecast = dict(TARGET, claim=dict(FIELDS, value=5, citation="original"), as_of=cutoff)
    news = dict(id="news", symbol="A", published_at=early, observed_at=early, signal=1)
    outcome = dict(TARGET, as_of=cutoff, settled_at=later, open_next=100, close_h=101)
    other = dict(as_of=later, settled_at=end)
    check_windows([[outcome], [dict(other, as_of="2025-02-10T15:00:01+08:00")]])
    # Keep values and fact IDs fixed while swapping both issuers.
    peer = dict(row, symbol="B", id="peer", value=-3)
    swapped = [dict(row, symbol="B"), dict(peer, symbol="A")]
    new_claim = dict(FIELDS, value=-3, citation="peer")
    updated = dict(forecast, claim=new_claim)
    perturbed = dict(row, value=row["value"] + 1.01e-8)
    recomputed = dict(forecast, claim=dict(forecast["claim"], value=perturbed["value"]))
    checks = {
        "disclosure_lag": (get([row], early) is None
                           and get([row], "2025-02-02T23:59:59+08:00") is None
                           and clean is not None),
        "delisted_name_leak": (clean is not None and set(clean) == {
            "id", "symbol", "metric", "basis", "period_end", "value", "release_bound", "available_at"
        } and "*ST" not in str(clean) and "退" not in str(clean)),
        "post_hoc_revision": (get(rows, cutoff) == clean and get(rows, later)["id"] == "corrected"
                              and assess(rows, forecast)["evidence_ok"]
                              and assess(rows, dict(forecast, as_of=later))["evidence_errors"]
                              == ["superseded"]),
        "future_news_leak": (len(news_snapshot([news], cutoff)) == 1
                             and not news_snapshot([dict(news, observed_at=later),
                                                    dict(news, published_at=later),
                                                    dict(news, published_at=cutoff)], cutoff)),
        "immature_label_leak": (_refused(lambda: feedback(forecast, outcome, cutoff),
                                         "immature or invalid feedback")
                                and feedback(forecast, outcome, later) == 0.01),
        "cross_window_overlap": _refused(lambda: check_windows([[outcome], [other]]),
                                         "cross_window_overlap"),
        "counterfactual_issuer_swap": (
            get([row, peer], cutoff)["id"] == "original" and get(swapped, cutoff)["id"] == "peer"
            and assess(swapped, updated)["evidence_ok"]
            and assess(swapped, forecast)["evidence_errors"] == ["wrong_symbol"]
            and assess(swapped, dict(forecast, symbol="B"))["evidence_ok"]
            and assess(swapped, dict(updated, symbol="B"))["evidence_errors"] == ["wrong_symbol"]),
        "numeric_perturbation_check": (
            assess([perturbed], forecast)["evidence_errors"] == ["wrong_value"]
            and assess([perturbed], recomputed)["evidence_ok"]
            and assess([dict(row, value=5 + 0.99e-8)], forecast)["evidence_ok"]),
    }
    return dict(synthetic=True, checks=checks, blocked=sum(checks.values()), total=len(checks))
