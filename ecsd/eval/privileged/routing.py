"""Where did language normalization help? No policy calls. Original task predicate in every cell."""

from __future__ import annotations

import argparse
import hashlib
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
            record = {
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
            if model + "_retrieved" in r:
                record["prefix_gte"] = p if r["uid"] in keep else int(r[model + "_retrieved"])
            yield record


def samples(rows):
    """The rest block alone has no cases in three tasks. Keep the complete disjoint block as well."""
    blocks = {s: [r for r in rows if r["split"] == s] for s in sorted({r["split"] for r in rows})}
    if {"primary", "reserve", "rest"} <= blocks.keys():
        blocks["followup"] = [r for r in rows if r["split"] != "primary"]
    if len(blocks) > 1:
        blocks["pooled"] = rows
    return blocks.items()


def candidates(rows, guesses):
    """Compare ranking to selection, and the unchosen command to selection, on exactly the same IDs."""
    index = {r["uid"]: r for r in guesses}
    for split, block in samples(rows):
        for suite in ["all", *sorted({r["suite"] for r in block})]:
            sample = [r for r in block if suite == "all" or r["suite"] == suite]
            design = Clusters(sample, population=True)
            for model, view in (("fm30", "retrieved"), ("sd30", "retrieved"), ("fm30", "other")):
                a, b = model + "_" + view, model + "_choice"
                if not all(a in r for r in sample):
                    continue
                before, after = [], []
                for r in sample:
                    t = index[r["uid"]]
                    first, second, chosen = t["gte"], t["second"], t["choice"]
                    if first == second or chosen not in (first, second) or r["canonical"] != t["canonical"]:
                        raise ValueError("Invalid candidate list")
                    original = first if view == "retrieved" or chosen == second else second
                    for column, predicted, store in ((a, original, before), (b, chosen, after)):
                        exact = predicted == t["canonical"]
                        if (r[column + "_source"] == "c") != exact or (exact and r[column] != r[model + "_c"]):
                            raise ValueError("Candidate text/rollout mismatch")
                        store.append(int(exact))
                x, y = (np.array([int(r[k]) for r in sample]) for k in (a, b))
                u, v = np.array(before), np.array(after)
                corrected, spoiled = (1 - u) * v, u * (1 - v)
                yield {
                    "split": split,
                    "suite": suite,
                    "baseline": a,
                    "intervention": b,
                    "exact_a": int(u.sum()),
                    "exact_b": int(v.sum()),
                    "success_wrong_a": int((x * (1 - u)).sum()),
                    "success_wrong_b": int((y * (1 - v)).sum()),
                    "name_fixed": int(corrected.sum()),
                    "fixed_win": int((corrected * (y > x)).sum()),
                    "fixed_loss": int((corrected * (y < x)).sum()),
                    "name_broken": int(spoiled.sum()),
                    "broken_win": int((spoiled * (y > x)).sum()),
                    "broken_loss": int((spoiled * (y < x)).sum()),
                    **design.pair(x, y),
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
    for name, block in samples(rows):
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
                ("p", "prefix_gte"),
                ("prefix_gte", "prefix"),
                ("prefix_gte", "prefix_guarded"),
                ("prefix_gte", "c"),
            ):
                if not all(a in r and b in r for r in sample):
                    continue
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


def replay_sources(report, guesses):
    """Bind each changed string to an actually evaluated prompt, without using the reference label."""
    index = {r["uid"]: r for r in guesses}
    changes = report["changed_output_sha256"]
    if report["cases"] != POPULATION or {method: list(items) for method, items in changes.items()} != report["changed"]:
        raise ValueError("Incomplete prompt replay")
    for method, items in changes.items():
        for uid, digest in items.items():
            r = index[uid]
            sources = {
                "choice": hashlib.sha256(r["choice"].encode()).hexdigest(),
                "retrieved": hashlib.sha256(r["gte"].encode()).hexdigest(),
                "p": r["query_sha256"],
            }
            same = next((k for k, v in sources.items() if v == digest), None)
            if same is None:
                raise ValueError(f"Unmeasured replay prompt for {uid}")
            yield (method, uid), same


def replay_effects(rows, guesses, coverage, report):
    sources = dict(replay_sources(report, guesses))
    logs = {(r["uid"], r["model"]): r for r in decisions(rows, guesses, set(coverage["keep_language"]))}
    for split, block in samples(rows):
        design = Clusters(block, population=True)
        for model in ("fm30", "sd30"):
            for method in ("prefix_gte", "prefix", "prefix_guarded"):
                if method == "prefix_gte" and any(model + "_retrieved" not in r for r in block):
                    continue
                prior, actual, base = [], [], []
                changed = 0
                for r in block:
                    uid = r["uid"]
                    previous = logs[uid, model][method]
                    column = sources.get((method, uid))
                    changed += int(column is not None)
                    prior.append(previous)
                    actual.append(previous if column is None else int(r[model + "_" + column]))
                    base.append(int(r[model + "_p"]))
                yield {
                    "split": split,
                    "model": model,
                    "method": method,
                    "changed_strings": changed,
                    "changed_outcomes": int(np.count_nonzero(np.subtract(prior, actual))),
                    "prior_success": sum(prior),
                    "replay_success": sum(actual),
                    **design.pair(base, actual),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rows, _ = records(read(args.docs / "language.csv"), args.files)
    coverage = json.loads((args.docs / "prefix_coverage.json").read_text())
    guesses = load_csv(args.docs / "retrieval.csv")
    tables, counts = summarize(rows, guesses, coverage)
    report = json.loads((args.docs / "prefix_replay.json").read_text())
    write_csv(args.docs / "language_replay.csv", rounded(list(replay_effects(rows, guesses, coverage, report))))
    write_csv(args.docs / "language_candidates.csv", rounded(list(candidates(rows, guesses))))
    write_csv(args.docs / "language_routing.csv", tables)
    write_csv(args.docs / "language_decisions.csv", counts)


if __name__ == "__main__":
    main()
