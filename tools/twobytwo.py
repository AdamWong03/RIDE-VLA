"""The 2x2's paired statistics, from the evaluation directories alone.

Every arm evaluates the same units (`from<k>_10`) under the same seed, so a comparison is paired per
unit and the uncertainty that matters is over units, not over instances. This script reads the
result JSONs an evaluation leaves behind, so it can be pointed at any set of arms without touching
the runs themselves.

    python tools/twobytwo.py --plus runs/eval_aefd_s2_plus_ema --plus runs/eval_fullfm_s2_plus_ema
    python tools/twobytwo.py --libero runs/eval_aefd_s2_ema --libero runs/eval_fullfm_s2_ema

`--plus` / `--libero` take `name=dir` pairs (a bare path uses the directory name). With four arms
named `aefd`, `frozen_fm`, `direct_vel`, `full_fm` it also prints the freeze effect, the distillation
effect and the interaction, which is the point of the design.
"""

import argparse
import collections
import itertools
import json
import pathlib
import random
import sys

TRACKS = {
    "Background Textures", "Camera Viewpoints", "Language Instructions", "Light Conditions",
    "Objects Layout", "Robot Initial States", "Sensor Noise",
}


def short(category: str) -> str:
    """A column label: the suite for plain LIBERO, the track name otherwise."""
    return category[len("libero_"):] if category.startswith("libero_") else category


def resolve(root: pathlib.Path) -> pathlib.Path:
    """The directory holding the per-unit JSONs: the path given, or its `results/`, or a bench's."""
    # `protocol.json` sits next to nothing in particular: only per-unit files count, and they
    # are the ones named after their unit (`libero_10_from101_10.json`)
    if any(root.glob("*_from*.json")):
        return root
    for candidate in (root / "results", root / "libero" / "results", root / "libero_plus" / "results"):
        if candidate.is_dir() and any(candidate.glob("*_from*.json")):
            return candidate
    return root


def unit_counts(root: pathlib.Path) -> tuple[dict[str, tuple[int, int]], collections.Counter]:
    """Per-unit (successes, instances) and the per-category totals that come with them."""
    root = resolve(root)
    units: dict[str, list[int]] = {}
    cats: collections.Counter = collections.Counter()
    for path in sorted(root.glob("*_from*.json")):
        result = json.loads(path.read_text())
        unit = path.stem.rsplit("_from", 1)[0] + ":" + path.stem
        counts = units.setdefault(unit, [0, 0])
        for category, block in result.get("categories", {}).items():
            counts[0] += block.get("success_count", 0)
            counts[1] += block.get("total_count", 0)
            for key in ("total_count", "success_count", "timeout_count"):
                cats[(category, key)] += block.get(key, 0)
    return {k: (v[0], v[1]) for k, v in units.items()}, cats


def paired(a: dict[str, tuple[int, int]], b: dict[str, tuple[int, int]], draws: int = 20000):
    """Difference in success rate with a bootstrap interval over the units both arms evaluated."""
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("the two arms share no units; are the protocols the same?")
    diffs = [a[u][0] / a[u][1] - b[u][0] / b[u][1] for u in shared]
    point = sum(a[u][0] for u in shared) / sum(a[u][1] for u in shared) \
        - sum(b[u][0] for u in shared) / sum(b[u][1] for u in shared)
    rng = random.Random(0)
    n = len(diffs)
    bootstrap = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return 100 * point, 100 * bootstrap[int(0.025 * draws)], 100 * bootstrap[int(0.975 * draws)], n


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plus", nargs="+", default=[], help="[name=]dir of LIBERO-Plus results")
    parser.add_argument("--libero", nargs="+", default=[], help="[name=]dir of plain LIBERO results")
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args(argv)

    for flag, entries in (("LIBERO-Plus", args.plus), ("plain LIBERO", args.libero)):
        if not entries:
            continue
        arms = {}
        for entry in entries:
            name, _, path = entry.partition("=")
            if not path:
                name, path = pathlib.Path(name).name, name
            units, cats = unit_counts(pathlib.Path(path))
            total = sum(v[1] for v in units.values())
            if not total:
                raise SystemExit(f"no results under {path}")
            print(f"\n{flag}: {name}  {sum(v[0] for v in units.values()) / total * 100:5.2f}%"
                  f"  ({sum(v[0] for v in units.values())}/{total})  units {len(units)}")
            arms[name] = units
            line = "  ".join(f"{short(t)} {cats[(t, 'success_count')] / cats[(t, 'total_count')] * 100:5.1f}%"
                             for t in sorted({c for c, _ in cats}))
            if line:
                print(f"    {line}")

        print(f"\n  paired differences on {flag} (bootstrap over units, 95% CI)")
        for a, b in itertools.permutations(arms, 2):
            if a < b:
                continue
            point, lo, hi, n = paired(arms[a], arms[b], args.draws)
            print(f"    {a} − {b}: {point:+.2f} pp [{lo:+.2f}, {hi:+.2f}] over {n} units")

        cells = {"aefd", "frozen_fm", "direct_vel", "full_fm"}
        if cells <= set(arms):
            print(f"\n  the 2x2 on {flag}")
            for label, x, y in (
                ("frozen expert  (frozen_fm − full_fm)", "frozen_fm", "full_fm"),
                ("distillation, frozen expert  (aefd − frozen_fm)", "aefd", "frozen_fm"),
                ("distillation, trainable expert  (direct_vel − full_fm)", "direct_vel", "full_fm"),
            ):
                point, lo, hi, _ = paired(arms[x], arms[y], args.draws)
                print(f"    {label}: {point:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
            # interaction: (aefd − frozen_fm) − (direct_vel − full_fm), paired by unit
            shared = sorted(set(arms["aefd"]) & set(arms["frozen_fm"]) & set(arms["direct_vel"]) & set(arms["full_fm"]))
            diffs = [(arms["aefd"][u][0] / arms["aefd"][u][1] - arms["frozen_fm"][u][0] / arms["frozen_fm"][u][1])
                     - (arms["direct_vel"][u][0] / arms["direct_vel"][u][1] - arms["full_fm"][u][0] / arms["full_fm"][u][1])
                     for u in shared]
            rng = random.Random(0)
            n = len(diffs)
            boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.draws))
            mean = sum(diffs) / n
            print(f"    interaction  (aefd − frozen_fm) − (direct_vel − full_fm): {100 * mean:+.2f} pp "
                  f"[{100 * boot[int(0.025 * args.draws)]:+.2f}, {100 * boot[int(0.975 * args.draws)]:+.2f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
