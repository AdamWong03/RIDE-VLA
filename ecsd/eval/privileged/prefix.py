"""Can a known-command prefix test avoid rewriting other instructions? No outcomes or models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from ecsd.eval.libero_plus import INSTANCES, read_tasks
from ecsd.eval.privileged.language import words
from ecsd.eval.privileged.retrieval import BANK, digest
from ecsd.eval.privileged.stats import load_csv


def activate(text, commands):
    """A command must match whole words. No benchmark category is used here."""
    value = words(text) + " "
    return not any(value.startswith(cmd + " ") for cmd in commands)


def audit(inputs, commands, known_queries):
    gate = {uid: activate(prompt, commands) for uid, prompt, _ in inputs}
    if not commands or "" in commands or len(gate) != len(inputs):
        raise ValueError("Duplicate case or invalid command bank")
    checked = {}
    inventory = Counter()
    active = Counter()
    missed, outside = [], []
    fingerprint = hashlib.sha256()
    for uid, prompt, category in inputs:
        inventory[category] += 1
        enabled = gate[uid]
        active[category] += int(enabled)
        fingerprint.update(f"{uid} {digest(prompt)} {int(enabled)}\n".encode())
        if category == "Language Instructions":
            checked[uid] = digest(prompt)
            if not enabled:
                missed.append(uid)
        elif enabled:
            outside.append(uid)
    if checked != known_queries:
        raise ValueError("Language inventory or text mismatch")
    return {
        "command_count": len(commands),
        "cases": len(gate),
        "text_and_gate_sha256": fingerprint.hexdigest(),
        "by_category": {c: {"n": n, "active": active[c]} for c, n in sorted(inventory.items())},
        "keep_language": sorted(missed),
        "active_outside_language": sorted(outside),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    args = p.parse_args()
    commands = {words(t) for t in json.loads(BANK.read_text())}
    inputs = []
    for suite, n in INSTANCES.items():
        tasks = read_tasks(args.plus, suite)
        if len(tasks) != n or [t.task_id for t in tasks] != list(range(1, n + 1)):
            raise ValueError("Invalid registry")
        inputs.extend((f"{suite}-{t.task_id:04d}", t.instruction, t.track) for t in tasks)
    known = {r["uid"]: r["query_sha256"] for r in load_csv(args.docs / "retrieval.csv")}
    result = audit(inputs, commands, known)
    result["commands_sha256"] = hashlib.sha256(BANK.read_bytes()).hexdigest()
    (args.docs / "prefix_coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["by_category"])
    print("kept language", len(result["keep_language"]), "active elsewhere", len(result["active_outside_language"]))


if __name__ == "__main__":
    main()
