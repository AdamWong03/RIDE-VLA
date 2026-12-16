"""Can a known-command prefix test avoid rewriting other instructions? No outcomes or models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from aefd.eval.libero_plus import INSTANCES, read_tasks
from aefd.eval.privileged.language import words
from aefd.eval.privileged.retrieval import BANK, digest
from aefd.eval.privileged.routing import consensus
from aefd.eval.privileged.stats import load_csv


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


def replay(inputs, decisions, predictions, keep):
    """Compare a text-only replay to the prompts whose outcomes were measured."""
    methods = ("prefix_gte", "prefix", "prefix_guarded")
    changed = {k: [] for k in methods}
    overrides = {k: {} for k in methods}
    index = {r["uid"]: r for r in decisions}
    for (uid, text, _), result in zip(inputs, predictions, strict=True):
        if result["query_sha256"] != digest(text):
            raise ValueError("Different instruction order")
        if uid in index and uid not in keep:
            item = index[uid]
            if item["query_sha256"] != result["query_sha256"]:
                raise ValueError("Inconsistent query")
            agreed = consensus(float(item["ab"]), float(item["ba"]))
            reference = (item["gte"], item["choice"], item["choice"] if agreed else text)
        else:
            reference = (text,) * 3
        for method, prior in zip(methods, reference, strict=True):
            if result[method] != prior:
                changed[method].append(uid)
                # Preserve the output actually produced. It need not match any measured command.
                overrides[method][uid] = digest(result[method])
    return {"cases": len(inputs), "changed": changed, "changed_output_sha256": overrides}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", type=Path, required=True)
    p.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    p.add_argument("--prompts", type=Path, help="Export a JSON list of strings with no benchmark metadata")
    p.add_argument("--replay", type=Path, help="Compare independently normalized strings to the rollout inputs")
    args = p.parse_args()
    commands = {words(t) for t in json.loads(BANK.read_text())}
    inputs = []
    for suite, n in INSTANCES.items():
        tasks = read_tasks(args.plus, suite)
        if len(tasks) != n or [t.task_id for t in tasks] != list(range(1, n + 1)):
            raise ValueError("Invalid registry")
        inputs.extend((f"{suite}-{t.task_id:04d}", t.instruction, t.track) for t in tasks)
    if args.prompts:
        args.prompts.write_text(json.dumps([t for _, t, _ in inputs], ensure_ascii=False) + "\n")
    decisions = load_csv(args.docs / "retrieval.csv")
    known = {r["uid"]: r["query_sha256"] for r in decisions}
    result = audit(inputs, commands, known)
    result["commands_sha256"] = hashlib.sha256(BANK.read_bytes()).hexdigest()
    (args.docs / "prefix_coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["by_category"])
    print("kept language", len(result["keep_language"]), "active elsewhere", len(result["active_outside_language"]))
    if args.replay:
        report = replay(inputs, decisions, json.loads(args.replay.read_text()), set(result["keep_language"]))
        report["output_sha256"] = hashlib.sha256(args.replay.read_bytes()).hexdigest()
        (args.docs / "prefix_replay.json").write_text(json.dumps(report, indent=2) + "\n")
        print({name: len(cases) for name, cases in report["changed"].items()})


if __name__ == "__main__":
    main()
