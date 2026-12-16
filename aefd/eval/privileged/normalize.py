"""Offline prompt normalization for a *known* vocabulary. Takes only a JSON string list and local text models."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from aefd.eval.privileged.language import words
from aefd.eval.privileged.prefix import activate
from aefd.eval.privileged.retrieval import BANK, choose, cosine, digest, rank
from aefd.eval.privileged.routing import consensus


def normalize(texts, bank, score, judge=None):
    """Preserve order and duplicate requests. Only unmatched prompts need text-model calls."""
    if not isinstance(texts, list) or not all(isinstance(s, str) and words(s) for s in texts):
        raise ValueError("Expected nonempty instruction strings in a JSON list")
    known = {words(k) for k in bank}
    if len(known) < 2 or "" in known:
        raise ValueError("Need at least two known commands")
    active = sorted({s for s in texts if activate(s, known)})
    ranking = rank(active, bank, score) if active else []
    leaders = {r["query_sha256"]: r for r in ranking}
    if judge and active:
        gc.collect()
        choices = {r["query_sha256"]: r for r in judge(active, ranking)}
    output = []
    for s in texts:
        key = digest(s)
        record = {"query_sha256": key}
        if key not in leaders:
            record["prefix_gte"] = s
            if judge:
                record.update(prefix=s, prefix_guarded=s)
        else:
            best = leaders[key]
            record["prefix_gte"] = best["prediction"]
            if judge:
                row = choices[key]
                answer = row["prediction"]
                if answer not in (best["prediction"], best["runner_up"]):
                    raise ValueError("Unexpected command from text model")
                record.update(prefix=answer, prefix_guarded=answer if consensus(row["ab"], row["ba"]) else s)
        output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins", dest="docs", type=Path, default=Path("docs/experiments/2026-12-15-privileged"))
    parser.add_argument("--gte", type=Path, required=True)
    parser.add_argument("--judge", type=Path, help="Add the two-way choice and its order-agreement fallback")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(method="gte")
    args = parser.parse_args()
    pins = ["gte.json"] + (["judge.json"] if args.judge else [])
    if not all((args.docs / f).is_file() for f in pins) or args.input.resolve() == args.output.resolve():
        parser.error("Supply the pinned text weights and separate input and output paths")
    start = time.monotonic()

    def score(queries, targets):
        return cosine(args, queries, targets)

    def rerank(queries, ranking):
        return choose(args, queries, ranking)

    results = normalize(
        json.loads(args.input.read_text()), json.loads(BANK.read_text()), score, rerank if args.judge else None
    )
    args.output.write_text(json.dumps(results, ensure_ascii=False) + "\n")
    print("normalized", len(results), "prompts in", round(time.monotonic() - start, 2), "s")


if __name__ == "__main__":
    main()
