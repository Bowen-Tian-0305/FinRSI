"""Append-only JSONL for frozen policies. Clocks and session bounds are trusted inputs."""
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

from .pit_guard import CN, code, instant, number

GENESIS = "0" * 64
COMMON = {"kind", "entry_id", "prev_hash", "payload_sha256"}
COMMIT = COMMON | {"policy_node_id", "policy_sha256", "frozen_at", "as_of", "symbol_alias",
                   "horizon_sessions", "direction", "prob_up", "rank_score", "committed_at",
                   "open_at", "due_at"}
SETTLE = COMMON | {"settled_at", "recorded_at", "realized_return"}


def _encode(row):
    return json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _digest(row):
    payload = {k: v for k, v in row.items() if k != "payload_sha256"}
    return hashlib.sha256(_encode(payload)).hexdigest()


def _clock(value):
    return datetime.now(CN).isoformat() if value is None else value


class _Chain:
    """Replay the same invariants for existing lines and proposed appends."""

    def __init__(self, now):
        self.now = instant(_clock(now))
        self.head = GENESIS
        self.predictions = {}
        self.settled = set()
        self.targets = set()
        self.policies = {}
        self.last_cutoff = self.last_write = None

    def accept(self, row):
        if not isinstance(row, dict) or row.get("kind") not in ("commit", "settle"):
            raise ValueError("invalid ledger event")
        commit = row["kind"] == "commit"
        if set(row) != (COMMIT if commit else SETTLE):
            raise ValueError("invalid ledger fields")
        if row["prev_hash"] != self.head or row["payload_sha256"] != _digest(row):
            raise ValueError("broken hash chain")
        entry = code(row["entry_id"])
        when = instant(row["committed_at" if commit else "recorded_at"])
        if when > self.now or (self.last_write is not None and when < self.last_write):
            raise ValueError("future or backdated write")
        if commit:
            self._commit(row, entry, when)
        else:
            prediction = self.predictions.get(entry)
            if prediction is None or entry in self.settled:
                raise ValueError("unknown or settled entry")
            settled = instant(row["settled_at"])
            if not instant(prediction["due_at"]) == settled <= when:
                raise ValueError("immature or mismatched settlement")
            if number(row["realized_return"]) < -1:
                raise ValueError("invalid realized return")
            self.settled.add(entry)
        self.head = row["payload_sha256"]
        self.last_write = when

    def _commit(self, row, entry, when):
        node = code(row["policy_node_id"])
        digest = row["policy_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid policy digest")
        frozen = instant(row["frozen_at"])
        cutoff, opening, due = (instant(row[k]) for k in ("as_of", "open_at", "due_at"))
        if not frozen < cutoff <= when < opening < due:
            raise ValueError("invalid freeze, forecast or execution clock")
        if self.last_cutoff is not None and cutoff < self.last_cutoff:
            raise ValueError("backdated forecast")
        horizon = row["horizon_sessions"]
        if type(horizon) is not int or horizon not in (5, 20):
            raise ValueError("invalid horizon")
        if row["direction"] not in ("up", "down", "flat") or not 0 <= number(row["prob_up"]) <= 1:
            raise ValueError("invalid prediction")
        number(row["rank_score"])
        target = (node, cutoff, code(row["symbol_alias"]), horizon)
        if entry in self.predictions or target in self.targets:
            raise ValueError("duplicate commitment")
        if self.policies.setdefault(node, (digest, frozen)) != (digest, frozen):
            raise ValueError("changed frozen policy")
        self.predictions[entry] = row
        self.targets.add(target)
        self.last_cutoff = cutoff

    def read(self, stream):
        for line in stream:
            row = json.loads(line)
            # Require the original canonical bytes, including the final newline.
            if line != _encode(row) + b"\n":
                raise ValueError("noncanonical or incomplete ledger line")
            self.accept(row)
        return self


def _append(path, payload, now):
    import fcntl

    with Path(path).open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        chain = _Chain(now).read(stream)
        # Sample the write clock after acquiring the lock and replaying the file.
        clock = _clock(now)
        chain.now = instant(clock)
        field = "committed_at" if payload["kind"] == "commit" else "recorded_at"
        if payload.get(field) is None:
            payload[field] = clock
        row = dict(payload, prev_hash=chain.head)
        row["payload_sha256"] = _digest(row)
        chain.accept(row)
        if row["kind"] == "commit" and chain.now >= instant(row["open_at"]):
            raise ValueError("execution window already opened")
        stream.write(_encode(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return row


def commit_prediction(path, *, entry_id, policy_node_id, policy_sha256, frozen_at, as_of,
                      symbol_alias, horizon_sessions, direction, prob_up, rank_score,
                      open_at, due_at, committed_at=None, now=None):
    """Use a trusted calendar for next open and horizon close. Inject clocks for replay."""
    return _append(path, dict(
        kind="commit", entry_id=entry_id, policy_node_id=policy_node_id,
        policy_sha256=policy_sha256, frozen_at=frozen_at, as_of=as_of, symbol_alias=symbol_alias,
        horizon_sessions=horizon_sessions, direction=direction, prob_up=prob_up,
        rank_score=rank_score, open_at=open_at, due_at=due_at,
        committed_at=committed_at), now)


def settle_prediction(path, *, entry_id, realized_return, settled_at, now=None):
    """Append an independently obtained outcome, preserving the original commitment."""
    return _append(path, dict(kind="settle", entry_id=entry_id, realized_return=realized_return,
                              settled_at=settled_at), now)


def _read_chain(path, now):
    import fcntl

    with Path(path).open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return _Chain(now).read(stream)


def verified_entries(path, *, now=None):
    """Read commitments and settled IDs in one verified snapshot under the same lock."""
    chain = _read_chain(path, now)
    return list(chain.predictions.values()), chain.settled


def verify_ledger(path, *, now=None, expected_head=None):
    """Raise ValueError on failure. Pin an external head to detect tail removal."""
    chain = _read_chain(path, now)
    if expected_head is not None and expected_head != chain.head:
        raise ValueError("ledger head mismatch")
    count, settled = len(chain.predictions), len(chain.settled)
    return dict(verified=True, commitments=count, settlements=settled,
                pending=count - settled, head_hash=chain.head)
