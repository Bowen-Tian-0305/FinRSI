"""CLI and local-file preview share the same strict JSON serializer."""
import argparse
import json
from pathlib import Path

from .attacks import attack_suite
from .benchmark import run


def encode(report):
    return json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False)


def export_web(path):
    payload = encode(run(trace=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("window.FINRSI = " + payload + ";\n").encode("utf-8"))
    return {"synthetic": True, "path": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("--trace", action="store_true")
    demo.add_argument("--snapshots", type=Path, help="export per-group version history")
    commands.add_parser("attack-suite")
    web = commands.add_parser("export-web")
    web.add_argument("--output", type=Path, default=Path("docs/demo_data.js"))
    args = parser.parse_args()
    if args.command == "attack-suite":
        report = attack_suite()
        print(encode(report))
        return int(report["blocked"] != report["total"])
    if args.command == "export-web":
        print(encode(export_web(args.output)))
    else:
        print(encode(run(args.trace, args.snapshots)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
