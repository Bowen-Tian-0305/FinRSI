"""Controlled clock, file-backed ledger and synthetic issuer facts. No external services."""
from datetime import timedelta
import json
from types import SimpleNamespace

import pytest

from scripts import private_run_forward_v0 as f
from tests.test_qwen_pilot import offline, response, reply, user

DATES = ["2026-04-13", "2026-04-14", "2026-04-15", "2026-04-16", "2026-04-17", "2026-04-20"]
SYMBOL = next(iter(f.UNIVERSE))
CUTOFF = DATES[0] + "T18:00:00+08:00"
DUE = DATES[-1] + "T15:00:00+08:00"


def shard(folder, times):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "170000-test.jsonl"
    records = []
    for i, (stamp, received) in enumerate(times):
        payload = {"标题": f"{SYMBOL[:6]} synthetic private text {i}"}
        records.append(dict(payload=payload, full_content_sha256=f.fingerprint(payload),
                            received_at_utc8=received, persisted_at_utc8=received,
                            published_at_raw=stamp, source="新浪", fetch_status="ok", schema_version=1))
    path.write_bytes(b"".join(f.capture.canonical(r) + b"\n" for r in records))
    manifest = dict(file=path.name, sha256=f.digest(path.read_bytes()), records=len(records),
                    started_at_utc8=DATES[0]+"T17:00:00+08:00", finished_at_utc8=CUTOFF, schema_version=1)
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    private = tmp_path / "private"
    root = private / "forward_v0"
    monkeypatch.setattr(f.capture, "PRIVATE", private)
    monkeypatch.setattr(f, "ROOT", root)
    monkeypatch.setattr(f, "NEWS", private / "live_snapshots")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "offline-only")
    monkeypatch.delenv("FINRSI_CALENDAR", raising=False)
    state = SimpleNamespace(clock=f.pit.instant(CUTOFF)-timedelta(hours=1), root=root,
                            path=root / "ledger.jsonl", calls=[], fields=[])
    monkeypatch.setattr(f.p, "now", lambda: state.clock)
    monkeypatch.setattr(f.ledger, "_clock", lambda now: now or state.clock.isoformat())
    monkeypatch.setattr(f, "panel_before", lambda root, cutoff: (cutoff, tmp_path, {}))

    def rows(panel, key, columns):
        state.fields.append(key)
        if key.startswith("pro/"):
            return [dict(ts_code=SYMBOL, end_date="20251231", ann_date=ann, or_yoy=value)
                    for ann, value in [("20260412", 1), ("20260413", 2), ("20260414", 3)]]
        return [{"trade_date": d, SYMBOL: 10 if key == "A_O.parquet" else 11} for d in DATES]

    def send(url, payload, timeout):
        state.calls.append(payload)
        body = json.loads(response(payload, improve=False)["choices"][0]["message"]["content"])
        body.pop("semantic_flags")
        return reply(dict(body, uncertainty_notes=["private notes"]))

    monkeypatch.setattr(f, "panel_rows", rows)
    monkeypatch.setattr(f.llm, "_send", send)
    return state


def prepare(env):
    assert f.main(["freeze", "--live"]) == 0
    (env.root / "sessions.json").write_text(json.dumps(DATES))
    env.clock = f.pit.instant(CUTOFF) + timedelta(minutes=1)


COMMIT = ["commit", "--limit-symbols", "1", "--live"]


def test_preview_never_creates_or_sends(env, tmp_path):
    assert f.main(["freeze"]) == 0
    cal = tmp_path / "sessions.json"
    cal.write_text(json.dumps(DATES))
    assert f.main(["commit", "--dry-run", "--limit-symbols", "1", "--calendar-path", str(cal)]) == 0
    assert not env.root.exists() and not env.calls


def test_full_lifecycle_and_privacy(env, capsys):
    prepare(env)
    received = DATES[0]+"T17:55:00+08:00"
    shard(f.NEWS / DATES[0], [(received, received)])
    assert f.main(COMMIT) == f.main(COMMIT) == 0
    assert len(env.calls) == 1
    body = user(env.calls[0])
    assert body["news"] == {"visible_mentions": 1} and "active_skill" not in body
    assert [r["value"] for r in body["facts"]] == [1]
    assert all(x not in str(body) for x in (SYMBOL[:6], "synthetic private", "close_h"))
    assert all(k.startswith("pro/") for k in env.fields)
    raw = env.path.read_text()
    row = json.loads(raw)
    assert set(row) == f.ledger.COMMIT and row["due_at"] == DUE
    assert row["policy_sha256"] == f.load_policy()["policy_sha256"]
    assert list((env.root / "details").glob("*/*json"))
    assert not any(x in raw for x in (SYMBOL, "notes", "facts", "news", "private", "claims"))
    env.fields.clear()
    env.clock = f.pit.instant(DUE) - timedelta(seconds=1)
    assert f.main(["settle", "--live"]) == 0 and not env.fields
    env.clock += timedelta(seconds=1)
    assert f.main(["settle"]) == 0 and env.path.read_text() == raw
    assert f.main(["settle", "--live"]) == f.main(["settle", "--live"]) == 0
    assert env.path.read_text().startswith(raw)
    settled = json.loads(env.path.read_text().splitlines()[1])
    assert set(settled) == f.ledger.SETTLE and settled["realized_return"] == .1
    assert f.main(["verify", "--expected-head", settled["payload_sha256"]]) == 0
    assert f.main(["verify", "--expected-head", row["payload_sha256"]]) == 1
    env.path.write_text(env.path.read_text().replace('"up"', '"down"'))
    assert f.main(["verify"]) == 1
    assert "private" not in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["late", "early", "expired", "missing", "tamper", "overspend"])
def test_no_call_on_invalid_preconditions(env, problem):
    if problem == "late":
        env.clock += timedelta(hours=1)
    prepare(env)
    if problem == "early":
        env.clock -= timedelta(minutes=2)
    if problem == "expired":
        env.clock += timedelta(hours=16)
    if problem == "missing":
        (env.root / "sessions.json").write_text(json.dumps(DATES[:-1]))
    if problem == "tamper":
        frozen = f.load_policy()
        (env.root / "policy_v0.json").write_text(json.dumps(dict(frozen, skills=["extra"])))
    extra = ["--budget-cap", "11"] if problem == "overspend" else []
    assert f.main(COMMIT + ["--date", DATES[0], *extra]) == 1
    assert not env.calls and not env.path.exists()


def test_visible_shards_and_hash_guards(env):
    folder = f.NEWS / DATES[0]
    early, late = (DATES[0]+t+"+08:00" for t in ("T17:55:00", "T17:55:01"))
    file = shard(folder, [(early, early), (late, early), (early, late), ("17:30", early)])
    (folder / "181005-later.manifest.json").write_text("never open a later shard")
    cutoff = f.pit.instant(CUTOFF)
    assert f.news_counts(cutoff)[0] == {SYMBOL[:6]: 1}
    file.write_bytes(file.read_bytes()+b" ")
    with pytest.raises(ValueError):
        f.news_counts(cutoff)


def test_panel_completion_clock_blocks_future_vintage(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for clock, created in [("070000", "07:40:00"), ("175900", "18:01:00"), ("190000", "19:30:00")]:
        panel = data / f"snapshot_20260413_{clock}_abc"
        panel.mkdir()
        path = panel / "manifest.json"
        path.write_text(json.dumps(dict(snapshot=panel.name, created=DATES[0]+"T"+created, files={})))
    (data / "active.txt").write_text(panel.name)
    path.write_text("never open future panel")
    assert "070000" in f.panel_before(tmp_path, f.pit.instant(CUTOFF))[1].name


def test_custom_ledger_and_policy_immutable(env, tmp_path):
    prepare(env)
    assert f.main(["freeze", "--model", f.MODELS[-1], "--live"]) == 1
    location = ["--ledger-path", str(tmp_path / "export.jsonl")]
    assert f.main(COMMIT + location) == 0 and not env.path.exists()
    assert f.main(["verify"] + location) == 0
    assert f.main(COMMIT + ["--ledger-path", str(f.NEWS / "example.jsonl")]) == 1
    assert len(env.calls) == 1


def test_lagging_panel_does_not_touch_outcomes(env, monkeypatch):
    prepare(env)
    assert f.main(COMMIT) == 0
    env.clock = f.pit.instant(DUE)
    env.fields.clear()
    monkeypatch.setattr(f, "panel_before", lambda *_: (env.clock - timedelta(seconds=1), None, {}))
    assert f.main(["settle", "--live"]) == 0
    assert not env.fields and f.ledger.verify_ledger(env.path)["pending"] == 1


def test_calendar_mismatch_cannot_move_exit(env, monkeypatch):
    prepare(env)
    (env.root / "sessions.json").write_text(json.dumps(DATES[:-1] + ["2026-04-17"]))
    assert f.main(COMMIT) == 1
    assert not env.calls
    (env.root / "sessions.json").write_text(json.dumps([DATES[0], "2026-04-15", "2026-04-16",
                                                       "2026-04-17", "2026-04-20", "2026-04-21"]))
    assert f.main(COMMIT) == 0
    env.clock = f.pit.instant("2026-04-22T12:00:00+08:00")
    before = env.path.read_bytes()
    assert f.main(["settle", "--live"]) == 0  # The price panel has not reached the stated due date.
    monkeypatch.setattr(f, "panel_rows", lambda *_: [
        {"trade_date": d, SYMBOL: 10} for d in DATES + ["2026-04-21"]])
    assert f.main(["settle", "--live"]) == 1  # Full panel now contradicts the commitment.
    assert env.path.read_bytes() == before
