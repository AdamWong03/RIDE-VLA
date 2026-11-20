"""LIBERO-plus evaluation: one command, every card, no shard arithmetic.

    python -m ecsd.eval.libero_plus --ckpt "$CKPT" --norm-stats "$STATS" --gpus 8 --out runs/eval

What it does: cut each suite's instances into small units, start one worker per GPU, and let the
workers claim units from a shared queue (``ecsd.eval.workqueue``). Every worker owns its own GPU,
its own model copy and its own simulators, and calls the policy in-process -- there is no policy
server, no port, no batching window and no IPC on the request path.

Why not a server: on this benchmark the per-GPU throughput is set by the MuJoCo + EGL env step, not
by the policy. With six clients per GPU the server's mean batch stayed at 1.0, because requests
arrive ~500 ms apart and a 15 ms window never collects two. A server therefore buys batching that
does not happen, and pays for it with a serialisation hop on every query.

Why not shards: a failing episode runs to the suite's step cap, so the cost per task spans two
orders of magnitude, and contiguous per-GPU ranges produced a 9h25m tail on a 12h run. With units
of ~10 tasks the tail is bounded by one unit.

Protocol (LIBERO-plus README: "almost identical to LIBERO", ``num_trials_per_task`` 1):

===================  ============================================================
trials per instance  1
wait steps           10, holding [0,0,0,0,0,0,-1]
step cap             220 spatial/object, 300 goal, 520 libero_10, 400 libero_90
seed                 7 (``np.random.seed`` and ``env.seed``)
preprocessing        ``obs[::-1, ::-1]``, resize-with-pad 224
action execution     the model's chunk of 8, open loop, then re-query
success              ``env.step`` -> ``done``
===================  ============================================================

One deviation is required and it is not cosmetic. LIBERO-plus realises the Robot-Initial-States
track with 1000 ``OnTheGroundPandaN`` classes carrying their own ``init_qpos``, and its env wrapper
maps ``..._initstate_N`` to that variant. The stock ``set_init_state`` then looks the init file up
by a name with ``_initstate_N`` stripped and writes the standard pose over the variant, which
erases the perturbation: measured on all 1550 Robot-Init instances, that alone moved the track from
62.7% to 83.0%. So the benchmark's init state is applied to everything *except* the robot joints,
which keep whatever ``env.reset()`` produced.

Not verified on this machine: everything below the model call. There is no LIBERO-plus install and
no LeRobot dataset here, so the env glue compiles and its bookkeeping is unit-tested against a fake
env, but no episode has been run through it.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ecsd.eval import actors as actors_module
from ecsd.eval import libero_env
from ecsd.eval import workqueue as queue

#: Instances per suite, from the benchmark's own ``task_classification.json``. They are stated here
#: so ``--dry-run`` can plan without an install; ``--counts`` overrides them.
INSTANCES = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}

SEED = libero_env.SEED
TRACKS = ("Camera Viewpoints", "Robot Initial States", "Objects Layout", "Light Conditions",
          "Language Instructions", "Background Textures", "Sensor Noise")


@dataclass(frozen=True)
class Task:
    """One benchmark instance: a suite, a 1-based task id, and its track."""

    suite: str
    task_id: int
    track: str
    bddl: str
    instruction: str


def read_tasks(libero_plus: Path, suite: str) -> list[Task]:
    """The benchmark's own list: one ``task_classification.json`` keyed by suite.

    Each entry is ``{id, name, category, difficulty_level}``; ``name`` is the bddl stem, so the
    instance's perturbation is encoded in the file name (``..._table_1``, ``..._add_10``,
    ``..._initstate_7``) and the instruction lives in the bddl itself.
    """
    root = Path(libero_plus) / "libero" / "libero"
    payload = json.loads((root / "benchmark" / "task_classification.json").read_text())[suite]
    tasks = []
    for entry in payload:
        name = str(entry["name"])
        bddl = root / "bddl_files" / suite / f"{name}.bddl"
        tasks.append(Task(suite=suite, task_id=int(entry["id"]), track=str(entry["category"]),
                          bddl=str(bddl), instruction=language_from_bddl(loadable_bddl(bddl))))
    return tasks


def loadable_bddl(path: Path) -> Path:
    """The file that exists for an instance whose name carries a camera/init variant.

    LIBERO-plus encodes two tracks in the *file name* -- ``..._view_<params>_initstate_<n>`` -- and
    its env wrapper splits that suffix off before opening anything, re-applying the camera and the
    robot variant itself. So the name is passed through untouched, but the file to read for the
    instruction is the base one.
    """
    stem = Path(path).stem
    if "_view_" in stem and "_initstate_" in stem:
        return Path(path).with_name(stem.split("_view_", 1)[0] + ".bddl")
    return Path(path)


def language_from_bddl(path: Path) -> str:
    """The task's instruction, as the bddl states it."""
    match = re.search(r':language\s+"?([^")\n]+)"?', Path(path).read_text())
    if match is None:
        raise ValueError(f"no :language in {path}")
    return match.group(1)


def plan(suites: list[str], *, unit: int, counts: dict[str, int],
         tracks: dict[str, list[str]] | None = None) -> list[queue.Unit]:
    """The work list: every instance, or the first ``unit`` of each track when ``tracks`` is given.

    ``--per-track N`` is the cheap way to touch every code path -- seven tracks times four suites in
    a couple of minutes instead of the full 10030 -- without pretending it is a headline number.
    """
    units: list[queue.Unit] = []
    for suite in suites:
        if tracks is None:
            units.extend(queue.units(suite, counts[suite], size=unit))
        else:
            units.extend(queue.units_by_track(suite, tracks[suite], size=unit))
    return units


@functools.cache
def suite_object(suite: str):
    """One benchmark suite object, built once per suite.

    Two reasons it is cached and narrowed to the suite asked for. Asking for init states prints
    ``[info] using task orders [0, 1, ..., 2590]`` -- 2591 numbers per call, once per environment,
    which turned a twenty-instance run into a 300 KB log of nothing. And building *every* suite
    constructs ``libero_100``, which this checkout of LIBERO-plus does not define (it calls it
    ``libero_10``), so a registry of all suites raises ``KeyError: 'libero_100'`` before any episode.
    """
    from libero.libero import benchmark

    with contextlib.redirect_stdout(io.StringIO()):
        return benchmark.get_benchmark_dict()[suite]()


def init_state_for(libero_plus: Path, suite: str, bddl: str, task_id: int) -> tuple[np.ndarray | None, bool]:
    """The benchmark's own start state for one instance, and whether to keep the robot's pose.

    LIBERO-plus ships 50 init rows per task family and its evaluation applies ``init_states[0]``
    (one trial per instance), so the state comes from the benchmark registry rather than from
    guessing a row. Getting this wrong is silent and expensive: without it every episode starts
    from a default reset pose, which measured 0/2 on two instances whose expected rate is ~98%.

    The Robot-Initial-States track is the exception. Those instances map to a registered
    ``OnTheGroundPandaN`` class carrying its own ``init_qpos``, and ``set_init_state`` looks the file
    up by a name with ``_initstate_N`` stripped, writing the standard pose over the variant -- so
    there the robot joints keep whatever ``env.reset()`` produced.
    """

    with contextlib.redirect_stdout(io.StringIO()):
        states = suite_object(suite).get_task_init_states(task_id - 1)
    state = np.asarray(states[0], dtype=np.float64)
    return state, "_initstate_" in Path(bddl).stem


def run_unit(tasks: list[Task], policy, *, suite: str, libero_plus: Path, envs_per_gpu: int,
             make_env=None, run_pool=None, replan_steps: int = 0) -> dict[str, dict[str, int]]:
    """Score one unit, one environment per instance, tallying per track.

    Each instance gets its **own** environment, built from the instance's own bddl file. LIBERO-plus
    reads every perturbation out of that file name at construction -- ``_view_<h>_<v>_<scale>_<rot>
    _<vert>`` sets the camera and ``_initstate_<n>``/``_noise_<n>`` the robot variant and the noise
    (``LIBERO-plus/libero/libero/envs/env_wrapper.py:208``) -- so an environment reused across
    instances silently evaluates every later instance in the first one's camera, robot and noise.
    Reusing it across *tasks* scores them in the wrong scene. Both were live bugs here: the first
    full run of this arm read 7.8% on ``libero_goal`` while ``libero_spatial`` read 89%, and the
    reference checkpoint that ships with this repo read 46.8% on ``libero_goal`` where the paper's
    coverage protocol puts it near 75%.

    The environments still run in lockstep, so one policy forward serves ``envs_per_gpu`` queries --
    the batching is what the pool was for, and it does not need shared environments to work.
    """
    make_env = make_env or libero_env.make_env
    run_pool = run_pool or actors_module.run_pool
    rows: dict[str, dict[str, int]] = {}
    for offset in range(0, len(tasks), envs_per_gpu):
        batch = tasks[offset: offset + envs_per_gpu]
        envs = [make_env(Path(task.bddl), seed=SEED + index) for index, task in enumerate(batch)]
        try:
            actors = []
            for env, task in zip(envs, batch, strict=True):
                state, keep_robot_pose = init_state_for(libero_plus, suite, task.bddl, task.task_id)
                actors.append(actors_module.Actor(
                    env=env, prompt=task.instruction,
                    max_steps=libero_env.max_steps_for(suite),
                    init_state=state, preserve_robot_pose=keep_robot_pose))
            results = (run_pool(actors, policy) if replan_steps is None
                       else run_pool(actors, policy, replan_steps=replan_steps))
        finally:
            for env in envs:
                with contextlib.suppress(Exception):
                    env.close()
        for task, (ok, _steps) in zip(batch, results, strict=True):
            row = rows.setdefault(task.track, {"total_count": 0, "success_count": 0})
            row["total_count"] += 1
            row["success_count"] += int(ok)
    return rows


def worker(gpu: int, args: argparse.Namespace, units: list[queue.Unit]) -> int:
    """One GPU: its own model copy, its own simulators, and units pulled from the queue."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)

    # Load MagickWand *before* torch. LIBERO's env_wrapper imports `wand.api` unconditionally (it
    # needs `MagickMotionBlurImage` for the segmentation renderer, which this client never uses), and
    # once torch has loaded its own libstdc++/CUDA libraries that dlopen fails -- wand then reports
    # "MagickWand shared library not found" and lists every candidate path it tried, none of which is
    # the problem. Importing it first is the whole fix; it must stay above the torch import.
    import wand.api  # noqa: F401

    from ecsd.audit import load_teacher
    from ecsd.model import load_norm_stats

    model = load_teacher(args.ckpt, action_horizon=args.action_horizon, device="cuda",
                         discrete_state_input=bool(getattr(args, "discrete_state", True)))
    stats = load_norm_stats(args.norm_stats or checkpoint_stats(args.ckpt))
    policy = make_policy(model, stats, args)
    tasks_by_suite = {suite: read_tasks(Path(args.libero_plus), suite) for suite in args.suites}
    for unit in queue.pending(Path(args.out), units):
        tasks = tasks_by_suite[unit.suite][unit.start - 1: unit.start - 1 + unit.count]
        queue.report(Path(args.out), unit,
                     run_unit(tasks, policy, suite=unit.suite, libero_plus=Path(args.libero_plus),
                              envs_per_gpu=args.envs_per_gpu, replan_steps=args.replan_steps))
    return 0


def unnormalize_actions(chunk: np.ndarray, norm_stats: dict) -> np.ndarray:
    """Model output -> the controller's own action space, for every action the client executes.

    One transform, silent if skipped: the model emits actions in openpi's quantile space
    (``2*(x-q01)/(q99-q01)-1``), so the inverse is applied with the *action* stats.

    No gripper remap. The openpi LIBERO dataset stores actions in the controller's own ``OSC_POSE``
    space, which the shipped quantiles confirm -- the gripper channel's q01/q99 are -1.0/0.919, not
    the 0/1 that a ``{0=closed, 1=open}`` dataset would have. Flipping it anyway maps a closed
    command to ~+3, which the controller clamps to +1 and so still closes: the sign survives the
    clamp and the bug hides, while every magnitude in between is destroyed.
    """
    stats = norm_stats["actions"]
    q01 = np.asarray(stats.q01, dtype=np.float64)
    q99 = np.asarray(stats.q99, dtype=np.float64)
    # ``+ 1e-6`` matches openpi's ``Unnormalize``: the reference numbers were measured with it, and
    # on the gripper channel (q01 -1.0) it is the difference between -1.0 and -0.999999, not 0.
    value = (np.asarray(chunk, dtype=np.float64) + 1.0) / 2.0 * (q99 - q01) + q01 + 1e-6
    return value.astype(np.float32)


def checkpoint_stats(ckpt: str | Path) -> Path:
    """The checkpoint's own ``norm_stats.json``, wherever the saver put it.

    ``ecsd.train`` writes it under openpi's asset id (``assets/physical-intelligence/libero``), which
    is where ``serve_policy.py`` looks; a checkpoint converted elsewhere may keep it directly under
    ``assets``. Both are tried, and an ambiguous one raises instead of picking.
    """
    root = Path(ckpt) / "assets"
    direct = root / "norm_stats.json"
    if direct.is_file():
        return direct
    # one level (`assets/libero/`) for the checkpoints on this disk, two (`assets/<org>/<id>/`) for
    # the ones this trainer writes
    for pattern in ("*/norm_stats.json", "*/*/norm_stats.json"):
        found = sorted(root.glob(pattern))
        if len(found) == 1:
            return found[0]
    raise FileNotFoundError(
        f"{root}: expected norm_stats.json under assets/, or under exactly one assets/<id>/ or "
        f"assets/<org>/<id>/; found {sorted(str(path.relative_to(root)) for path in root.rglob('norm_stats.json'))}")


def make_policy(model, norm_stats: dict, args):
    """``policy(queries) -> (B, H, 7)``: one forward for every environment that needs a chunk."""
    from ecsd.model import Inputs, sample_actions

    inputs = Inputs(norm_stats=norm_stats, action_dim=model.config.action_dim,
                    max_token_len=args.max_token_len,
                    discrete_state=bool(getattr(args, "discrete_state", True)))

    def policy(queries: list[tuple[np.ndarray, np.ndarray, str]]) -> np.ndarray:
        images = np.stack([query[0] for query in queries])
        states = np.stack([query[1] for query in queries])
        prompts = [query[2] for query in queries]
        batch = {"images_perturbed": images, "state": states, "prompt": prompts,
                 "actions": np.zeros((len(queries), 1, 7), dtype=np.float32)}
        observation = inputs.observation(batch, image_key="images_perturbed", device="cuda")
        chunks = sample_actions(model, observation, seeds=1, num_steps=args.flow_steps)[:, 0]
        return np.stack([unnormalize_actions(chunk, norm_stats) for chunk in chunks.cpu().numpy()])

    return policy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="openpi PyTorch checkpoint directory")
    parser.add_argument("--norm-stats", default=None, help="norm_stats.json; default: next to --ckpt")
    parser.add_argument("--libero-plus", required=True, help="LIBERO-plus checkout")
    parser.add_argument("--out", required=True, help="results directory (claims/, results/)")
    parser.add_argument("--gpus", type=int, default=8, help="one worker per card")
    parser.add_argument("--per-track", type=int, default=None,
                        help="first N instances of every track, to touch each code path cheaply")
    parser.add_argument("--unit", type=int, default=queue.DEFAULT_UNIT, help="instances per unit")
    parser.add_argument("--no-discrete-state", dest="discrete_state", action="store_false",
                        help="leave the state out of the prompt. pi0.5 has no other path for "
                             "proprioception, so this evaluates a proprio-blind policy; measured "
                             "-4.4 points on the released checkpoint, kept for the ablation")
    parser.add_argument("--replan-steps", type=int, default=0,
                        help="actions executed open-loop before re-querying; 0 = the model's whole "
                             "chunk (the previous arms' setting), 5 = openpi's own LIBERO client")
    parser.add_argument("--envs-per-gpu", type=int, default=1,
                        help="environments in flight per worker; the ceiling is CPU cores, not memory")
    parser.add_argument("--suites", nargs="+", default=list(INSTANCES))
    parser.add_argument("--max-tasks", type=int, default=0, help="cap per suite (smoke)")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, default=8,
                        help="chunk length the checkpoint was trained as (§6/§7: 8)")
    parser.add_argument("--config", default="pi05_libero")
    parser.add_argument("--max-token-len", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    parser.add_argument("--report-only", action="store_true", help="aggregate what is finished")
    parser.add_argument("--progress", action="store_true", help="count finished units, never raise")
    parser.add_argument("--worker-gpu", type=int, default=None,
                        help="internal: run one worker for this card instead of launching them")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    counts = {suite: (args.max_tasks or INSTANCES[suite]) for suite in args.suites}
    if args.per_track:
        tracks = {suite: [task.track for task in read_tasks(Path(args.libero_plus), suite)]
                  for suite in args.suites}
        units = plan(args.suites, unit=args.per_track, counts=counts, tracks=tracks)
    else:
        units = plan(args.suites, unit=args.unit, counts=counts)

    if args.progress:
        print(queue.progress(out, units))
        return 0

    if args.report_only:
        print(queue.summary(queue.aggregate(out, args.suites)))
        return 0
    if args.dry_run:
        print(f"{len(units)} unit(s) over {args.gpus} worker(s), {sum(counts.values())} instances")
        for unit in units[:5]:
            print(f"  {unit.name}")
        print("  ..." if len(units) > 5 else "")
        print("remaining:", len(queue.missing(out, units)))
        return 0

    if args.worker_gpu is not None:
        return worker(args.worker_gpu, args, units)

    # One subprocess per card rather than multiprocessing: the worker needs the parent's whole
    # environment (EGL vendor dir, MAGICK_HOME, PYTHONPATH) and it must not re-import __main__,
    # which is what `spawn` does and what made the first attempt fail on a library that the parent
    # could import. A subprocess also keeps each card's output separable.
    import subprocess

    base = [argument for argument in sys.argv[1:] if not argument.startswith("--worker-gpu")]
    workers = []
    for gpu in range(args.gpus):
        command = [sys.executable, "-m", "ecsd.eval.libero_plus", *base, "--worker-gpu", str(gpu)]
        workers.append(subprocess.Popen(command, env=dict(os.environ)))
    failed = [process.wait() for process in workers]
    failed = [code for code in failed if code != 0]
    if failed:
        print(f"error: {len(failed)} worker(s) exited non-zero: {failed}", file=sys.stderr)
        return 1
    print(queue.summary(queue.aggregate(out, args.suites)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
