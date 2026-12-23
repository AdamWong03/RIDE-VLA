"""Print a luban job's console log.

`luban offline` has no log subcommand. The platform API does serve pod logs, and the
`luban-training` skill's helper reaches it — but that needs an appId and an instanceId, which is a
round trip per look and easy to get wrong under time pressure. This wraps it:

    python tools/luban_log.py <jobId> [--tail N] [--grep PATTERN]

Credentials come from ``LUBAN_USER`` / ``LUBAN_TOKEN`` (the platform's own variables, also read by
the skill helper). Paths to the CLI and the helper are machine-specific, so they are env-overridable:
``LUBAN_CLI`` and ``LUBAN_TOOL``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

CLI = os.environ.get("LUBAN_CLI", "/mnt/common/luban-client/luban")
TOOL = os.environ.get("LUBAN_TOOL", "/home/luban/.agents/skills/luban-training/scripts/luban_local.py")


def run(argv: list[str]) -> dict:
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{argv[0]} {' '.join(argv[1:])} failed: {result.stderr.strip()[:400]}")
    payload = json.loads(result.stdout)
    # the CLI reports success as 1000, the skill helper as 0
    if payload.get("code") not in (0, 1000, None):
        raise SystemExit(f"platform returned: {payload}")
    return payload["data"]


def app_id(job: str) -> str:
    return run([CLI, "offline", "get", "--id", job])["appId"]


def instance_id(app: str) -> str:
    return run([sys.executable, TOOL, "instances", "--app-id", app])["instances"][0]["instanceId"]


def log_lines(app: str, instance: str) -> list[str]:
    payload = run([sys.executable, TOOL, "log", "--app-id", app, "--instance-id", instance])
    lines: list[str] = []
    for hit in payload["hits"]["hits"]:
        lines += [line for line in hit["_source"]["log"].splitlines() if line.strip()]
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="job id, as printed by luban offline submit")
    parser.add_argument("--tail", type=int, default=40, help="lines to print (default 40)")
    parser.add_argument("--grep", default=None, help="only lines containing this text")
    parser.add_argument("--all", action="store_true", help="print every retrieved line")
    args = parser.parse_args(argv)

    app = app_id(args.job)
    lines = log_lines(app, instance_id(app))
    if args.grep:
        lines = [line for line in lines if args.grep in line]
    print("\n".join(lines if args.all else lines[-args.tail :]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
