"""Offline worktree check. Emit paths and categories, never matched content."""

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REPORT = "ops/runs/T01_report.json"
PATTERNS = {
    "local_path": r"/(?:Users|home|opt|usr/(?:local/)?bin|private/var)/",
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "mobile": r"(?<![a-zA-Z0-9])1[3-9]\d{9}(?![a-zA-Z0-9])",
    "identity": r"(?<![a-zA-Z0-9])\d{17}[\dxX](?![a-zA-Z0-9])",
    "key": r"(?:sk-[a-zA-Z0-9_-]{16,}|gh[pousr]_[a-zA-Z0-9]{20,}|github_pat_\w{16,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)",
    "credential": r"""(?i)\b(?:api[_-]?key|password|access[_-]?token|secret|authorization)["']?\s*[:=]\s*["']?[\w./+-]{8,}""",
    "personal_terms": "\u7b80\u5386|\u624b\u673a\u53f7|\u90ae\u7bb1|\u8eab\u4efd\u8bc1",
}


def public_paths():
    for root, dirs, files in os.walk(ROOT):
        if Path(root) == ROOT:
            dirs[:] = sorted(set(dirs) - {".git", "local_private", "ops"})
            report = ROOT / PUBLIC_REPORT
            for path in (ROOT / "ops", report.parent, ROOT / "local_private"):
                if path.is_symlink():
                    yield path
                    break
            else:
                if report.exists() or report.is_symlink():
                    yield report
        for name in sorted(dirs + files):
            yield Path(root) / name


def scan():
    findings, notices = [], []
    count = 0
    patterns = {k: re.compile(v) for k, v in PATTERNS.items()}
    # Never open private data. Check the index too, including forced additions.
    if (ROOT / ".git").exists():
        visible = subprocess.check_output(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                "local_private",
                "ops",
            ],
            cwd=ROOT,
        )
        if any(p and p != PUBLIC_REPORT.encode() for p in visible.split(b"\0")):
            findings.append(["private_tree", "visible_to_git"])
        probes = [
            "local_private/probe",
            "ops/tasks/probe",
            "ops/reviews/probe",
            "ops/SPEC.md",
            "ops/PROPOSAL_AND_RECRUIT.md",
            "ops/runs/T02_report.json",
        ]
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", *probes], cwd=ROOT, stdout=subprocess.PIPE
        )
        if ignored.returncode or ignored.stdout.decode().splitlines() != probes:
            findings.append(["private_tree", "missing_ignore"])
    for path in public_paths():
        relative = path.relative_to(ROOT)
        name = relative.as_posix()
        if (
            path.is_symlink()
            or path.name.startswith(".env")
            or path.name == "local_private"
            or path.suffix.lower() in {".db", ".parquet", ".sqlite", ".pem", ".key", ".docx", ".pdf"}
            or patterns["personal_terms"].search(path.name)
        ):
            findings.append([name, "restricted_path"])
            continue
        if not path.is_file():
            continue
        count += 1
        if path.stat().st_size > 1_000_000:
            findings.append([name, "oversize"])
            continue
        if "__pycache__" in path.parts and path.suffix == ".pyc":
            continue
        raw = path.read_bytes()
        try:
            lines = raw.decode("utf-8").splitlines()
        except UnicodeError:
            findings.append([name, "binary"])
            continue
        for line_no, line in enumerate(lines, 1):
            for kind, pattern in patterns.items():
                if not pattern.search(line):
                    continue
                findings.append([name, line_no, kind])
    return dict(files=count, violations=findings, frozen_policy_mentions=notices)


if __name__ == "__main__":
    result = scan()
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(bool(result["violations"]))
