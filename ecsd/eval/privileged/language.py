"""A separate, fixed language-only comparison on native Plus instructions."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecsd.eval.libero_plus import init_state_for, read_tasks
from ecsd.eval.privileged.manifest import NOMINAL, SEED, grouped_draw, read, write_csv
from ecsd.eval.privileged.setup import digest


def body(text):
    """Exact match of non-whitespace BDDL content after removing the instruction."""
    return "".join(re.sub(r"\(:language .*?\)", "", text).split())


def words(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def sample(groups):
    rng = np.random.default_rng(SEED)
    rows = []
    for split, n in (("primary", 8), ("reserve", 16)):
        part = []
        for group, remaining in sorted(groups.items()):
            selected = grouped_draw(remaining, min(n, len(remaining)), rng)
            part.extend(dict(split=split, sample=len(selected), **r) for r in selected)
            groups[group] = [r for r in remaining if r not in selected]
        rng.shuffle(part)
        rows.extend(part)
    # Preserve the original draws and their order. A separate last block makes
    # it possible to validate a finding on the rest of this finite inventory.
    rest = [dict(split="rest", sample=len(g), **r) for _, g in sorted(groups.items()) for r in g]
    rng.shuffle(rest)
    rows.extend(rest)
    return [dict(order=i, **r) for i, r in enumerate(rows)]


def prepare(plus, root, docs):
    catalog = json.loads((root / "catalog.json").read_text())
    source = {(r["suite"], r["task"]): catalog[r["uid"]] for r in read(docs / "manifest.csv")}
    bank = json.loads(Path("data/paraphrases_libero_v1.json").read_text())
    base = plus / "libero/libero"
    registry = json.loads((base / "benchmark/task_classification.json").read_text())
    groups = defaultdict(list)
    metadata = {}
    for suite, entries in sorted(registry.items()):
        tasks = read_tasks(plus, suite)
        for entry in entries:
            if entry["category"] != "Language Instructions":
                continue
            index = entry["id"]
            uid = f"{suite}-{index:04d}"
            task = tasks[index - 1]
            filename = entry["name"]
            if not filename.endswith(f"_view_{NOMINAL}_initstate_0") or Path(task.bddl).stem != filename:
                raise ValueError(("Unexpected physical change", entry))
            name = filename.partition("_language_")[0]
            folder = base / "bddl_files" / suite
            original = (folder / (name + ".bddl")).read_text()
            variant = (folder / (filename.partition("_view_")[0] + ".bddl")).read_text()
            if body(original) != body(variant):
                raise ValueError(("Nonlanguage variation", uid))
            canonical = source[suite, name]["prompt"].partition(" view ")[0]
            matched = words(task.instruction) in {words(p) for p in [canonical, *bank[canonical]]}
            state = init_state_for(plus, suite, task.bddl, index)
            if digest(state) != source[suite, name]["state_hash"]:
                raise ValueError(("Different physical start", uid))
            metadata[uid] = {"bddl": Path(task.bddl).name, "prompt": task.instruction, "state": state.tolist()}
            groups[suite, name].append(
                {
                    "uid": uid,
                    "suite": suite,
                    "task_id": index,
                    "task": name,
                    "track": "language",
                    "subtype": str(entry["difficulty_level"]),
                    "level": entry["difficulty_level"],
                    "view": NOMINAL,
                    "noise": 0,
                    "canonical": canonical,
                    "bank_match": str(int(matched)),
                }
            )
        print(suite, len(metadata), flush=True)
    if len(groups) != 40 or len(metadata) != 1537:
        raise ValueError("Incomplete language registry")
    for group in groups.values():
        for row in group:
            row["population"] = len(group)
    print("all bank matches", sum(int(r["bank_match"]) for g in groups.values() for r in g))
    rows = sample(groups)
    path = docs / "language.csv"
    if path.exists():
        previous = read(path)
        if previous != rows and previous != [r for r in rows if r["split"] != "rest"]:
            raise ValueError("Changed language sample")
    write_csv(path, rows)
    (root / "language_catalog.json").write_text(json.dumps(metadata, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--plus", type=Path, default=os.environ.get("PLUS"))
    args = parser.parse_args()
    prepare(args.plus.resolve(), args.root, args.docs)


if __name__ == "__main__":
    main()
