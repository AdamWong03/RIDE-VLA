"""Where did language normalization help? No policy calls. Original task predicate in every cell."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ecsd.eval.privileged.manifest import read, write_csv
from ecsd.eval.privileged.stats import POPULATION, Clusters, load_csv, records, rounded


def consensus(ab, ba):
    """Logit margins are for the first-listed option, which changes on reversal."""
    if not np.isfinite([ab, ba]).all():
        raise ValueError("Invalid two-way margins")
    return ab * ba < 0


def decisions(rows, guesses, keep=()):
    """The fallback uses only two prompt-level scores, never the canonical label or a rollout."""
    index = {r["uid"]: r for r in guesses}
    if len(index) != len(guesses) or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicated language cases")
    for r in rows:
        t = index[r["uid"]]
        if any(t[k] != r[k] for k in ("split", "canonical")):
            raise ValueError("Missing language correspondence")
        ab, ba = float(t["ab"]), float(t["ba"])
        chosen = t["gte"] if ab >= ba else t["second"]
        if t["choice"] != chosen:
            raise ValueError("Unexpected two-way selection")
        correct = int(t["choice"] == t["canonical"])
        agree = int(consensus(ab, ba))
        for model in ("fm30", "sd30"):
            key = model + "_choice"
            p, c, b = (int(r[model + "_" + k]) for k in ("p", "c", "choice"))
            if (r[key + "_source"] == "c") != bool(correct) or (correct and b != c):
                raise ValueError("Incorrect reuse on a matched prompt")
            yield {
                "uid": r["uid"],
                "model": model,
                "agree": agree,
                "correct": correct,
                "p": p,
                "c": c,
                "choice": b,
                "guarded": b if agree else p,
                "prefix": p if r["uid"] in keep else b,
                "prefix_guarded": b if r["uid"] not in keep and agree else p,
            }


def summarize(rows, guesses, coverage):
    keep = set(coverage["keep_language"])
    language = coverage["by_category"]["Language Instructions"]
    if (
        coverage["cases"] != POPULATION
        or coverage["active_outside_language"]
        or language["n"] != len(guesses)
        or language["n"] - language["active"] != len(keep)
        or not keep.issubset({g["uid"] for g in guesses})
    ):
        raise ValueError("Prefix gate has unmeasured cases or different coverage")
    logs = list(decisions(rows, guesses, keep))
    tables, counts = [], []
    blocks = {s: [r for r in rows if r["split"] == s] for s in sorted({r["split"] for r in rows})}
    if len(blocks) > 1:
        blocks["pooled"] = rows
    for name, block in blocks.items():
        keys = {r["uid"] for r in block}
        design = Clusters(block, population=True)
        for model in ("fm30", "sd30"):
            sample = [r for r in logs if r["uid"] in keys and r["model"] == model]
            if [r["uid"] for r in block] != [r["uid"] for r in sample]:
                raise ValueError("Changed row order")
            meta = {"split": name, "model": model}
            for a, b in (
                ("p", "choice"),
                ("p", "guarded"),
                ("choice", "guarded"),
                ("guarded", "c"),
                ("p", "prefix"),
                ("p", "prefix_guarded"),
                ("prefix", "prefix_guarded"),
                ("choice", "prefix"),
                ("prefix", "c"),
                ("prefix_guarded", "c"),
            ):
                tables.append(
                    {
                        **meta,
                        "baseline": a,
                        "intervention": b,
                        **design.pair([r[a] for r in sample], [r[b] for r in sample]),
                    }
                )
            for ok in (0, 1):
                for same in (0, 1):
                    cell = [r for r in sample if r["correct"] == ok and r["agree"] == same]
                    counts.append(
                        {
                            **meta,
                            "correct": ok,
                            "agree": same,
                            "n": len(cell),
                            **{k: sum(r[k] for r in cell) for k in ("p", "c", "choice", "guarded")},
                            "wins": sum(r["choice"] > r["p"] for r in cell),
                            "losses": sum(r["choice"] < r["p"] for r in cell),
                        }
                    )
    return rounded(tables), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rows, _ = records(read(args.docs / "language.csv"), args.files)
    coverage = json.loads((args.docs / "prefix_coverage.json").read_text())
    tables, counts = summarize(rows, load_csv(args.docs / "retrieval.csv"), coverage)
    write_csv(args.docs / "language_routing.csv", tables)
    write_csv(args.docs / "language_decisions.csv", counts)


if __name__ == "__main__":
    main()
