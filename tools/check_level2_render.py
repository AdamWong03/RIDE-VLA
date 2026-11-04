"""Check that a Level-2 re-render perturbation still images the *same* physical state.

Two things have to be true before camera/lighting/background perturbations may produce a
training pair, and both are cheap to measure:

1. the perturbation is strong enough to be worth a second forward (an image the policy can
   already handle trains nothing), and
2. it is not so strong that the frame stops being the same scene (a black frame, a cropped
   table, or a recoloured task object would make the labels wrong, not the model robust).

So this prints, per category, the mean absolute pixel difference against the unperturbed
render of one state, plus the fraction of "near-black" pixels (a crude way to catch a
render that lost its lighting) and the render time per frame. It also re-renders the
unperturbed state afterwards and checks it is bit-identical again, i.e. that ``restore()``
really undoes the change: a leaked ``cam_pos`` would perturb every later rollout silently.

Usage::

    export LIBERO_HOME=... MUJOCO_GL=egl
    export PYTHONPATH="$LIBERO_HOME:$(pwd)"

    python tools/check_level2_render.py \
        --suite libero_goal --task "put the cream cheese in the bowl" \
        --resolution 224 --repeats 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ride_vla.data.scene_renderer import (  # noqa: E402
    RENDER_CATEGORIES,
    LiberoSceneRenderer,
    sample_perturbation,
)
from ride_vla.data.trajectory_retargeter import read_init_states  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task", default="put the cream cheese in the bowl")
    parser.add_argument("--libero-home", default=os.environ.get("LIBERO_HOME"))
    parser.add_argument("--bddl-root", default=None,
                        help="default: $LIBERO_HOME/libero/libero/bddl_files")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--repeats", type=int, default=4, help="perturbations per category")
    parser.add_argument("--severity", default=None, choices=["mild", "moderate"],
                        help="force one severity; default: draw it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.libero_home:
        raise SystemExit("LIBERO_HOME (or --libero-home) is required")
    bddl_root = Path(args.bddl_root or Path(args.libero_home) / "libero" / "libero" / "bddl_files")
    bddl = bddl_root / args.suite / f"{args.task.replace(' ', '_')}.bddl"
    if not bddl.is_file():
        matches = sorted((bddl_root / args.suite).glob(f"*_{args.task.replace(' ', '_')}.bddl"))
        if not matches:
            raise SystemExit(f"no bddl for {args.suite}/{args.task}")
        bddl = matches[0]

    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=str(bddl),
                             camera_heights=args.resolution,
                             camera_widths=args.resolution)
    env.reset()
    states = read_init_states(args.suite, args.task, Path(args.libero_home))
    state = np.asarray(states[0], dtype=np.float64)
    objects = [getattr(obj, "name", "") for obj in (getattr(env.env, "objects", None) or [])]
    renderer = LiberoSceneRenderer(env, protected_objects=objects)
    print(f"[render] {renderer.describe()}")

    base = renderer.render(state)
    import time

    start = time.time()
    for _ in range(20):
        renderer.render(state)
    per_frame = (time.time() - start) / 20
    print(f"[render] both cameras @{args.resolution}: {per_frame * 1000:.1f} ms/frame")

    rng = np.random.default_rng(args.seed)
    rows = []
    for category in RENDER_CATEGORIES:
        for _ in range(max(args.repeats, 1)):
            perturbation = sample_perturbation(
                rng, {"category_probs": {c: float(c == category) for c in RENDER_CATEGORIES}}
            )
            if args.severity:
                perturbation.severity = args.severity
            renderer.apply(perturbation)
            try:
                changed = renderer.render(state)
            finally:
                renderer.restore()
            row = {"category": category, "severity": perturbation.severity,
                   "params": {k: (round(v, 3) if isinstance(v, float) else v)
                              for k, v in perturbation.parameters.items()}}
            for name in base:
                diff = np.abs(changed[name].astype(np.float32) - base[name].astype(np.float32))
                row[f"mae_{name}"] = round(float(diff.mean()), 2)
                row[f"dark_{name}"] = round(float((changed[name].max(axis=2) < 10).mean()), 4)
            rows.append(row)

    # restore() must be exact, or every later rollout in this process is perturbed
    again = renderer.render(state)
    leaked = {name: float(np.abs(again[name].astype(np.float32) - base[name].astype(np.float32)).max())
              for name in base}
    if args.json:
        print(json.dumps({"per_frame_ms": round(per_frame * 1000, 2), "rows": rows,
                          "restore_max_abs_diff": leaked}, indent=2))
    else:
        columns = [k for k in rows[0] if k.startswith("mae_")]
        print(f"{'category':<12}{'severity':<10}" + "".join(f"{c:>18}" for c in columns)
              + "  params")
        for row in rows:
            print(f"{row['category']:<12}{row['severity']:<10}"
                  + "".join(f"{row[c]:>18.2f}" for c in columns)
                  + f"  {row['params']}")
        print(f"restore max |diff|: {leaked}")
    failures = [name for name, value in leaked.items() if value > 0]
    if failures:
        print(f"[render] restore() is not exact for {failures}", file=sys.stderr)
        return 1
    weakest = min(min(row[c] for c in row if c.startswith("mae_")) for row in rows)
    return 0 if weakest > 0.5 else 2


if __name__ == "__main__":
    sys.exit(main())
