"""LIBERO-plus evaluation with one in-process policy worker per GPU.

Instances are allocated by a resumable work queue. Each instance gets a separate
environment. Input settings are read from the checkpoint and execution settings are
recorded in protocol.json. See the evaluation protocol in docs/AEFD.md.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aefd.eval import actors as actors_module
from aefd.eval import libero_env
from aefd.eval import workqueue as queue

#: Instances per suite, from the benchmark's own ``task_classification.json``. They are stated here
#: so ``--dry-run`` can plan without an install; ``--counts`` overrides them.
INSTANCES = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}

SEED = libero_env.SEED
TRACKS = ("Camera Viewpoints", "Robot Initial States", "Objects Layout", "Light Conditions",
          "Language Instructions", "Background Textures", "Sensor Noise")


@dataclass(frozen=True)
class Task:
    """One benchmark instance: a suite, a 1-based task id, and its track.

    ``init_state`` is set when the caller already knows the start state -- standard LIBERO carries
    fifty per task and one trial is one of them -- and is looked up in the benchmark registry when
    it is not, which is what LIBERO-plus needs (its instances are one trial each).
    """

    suite: str
    task_id: int
    track: str
    bddl: str
    instruction: str
    init_state: np.ndarray | None = None


def read_tasks(libero_plus: Path, suite: str) -> list[Task]:
    """The benchmark's own list, in the benchmark's own order, with the benchmark's own prompt.

    ``task_classification.json`` supplies the instance ids and the perturbation category. The
    instruction comes from the suite object -- ``task.language`` -- because that is what the
    reference client passes (openpi ``examples/libero/main.py``: ``task_description = task.language``)
    and therefore what every published LIBERO-plus number was measured with.

    For a variant whose name encodes the perturbation instead of a ``_language_`` file, LIBERO-plus
    derives that language by splitting the file name
    (``benchmark/__init__.py:grab_language_from_filename``), so the string ends with the descriptor:
    ``pick up the black bowl ... on the plate view 0 0 100 0 0 initstate 12``. It is benchmark noise,
    not an instruction, and removing it is worth about +1 point overall (LIBERO-plus issues #61,
    #65) -- but the published table includes it, so reproducing the reference means keeping it.
    """
    root = Path(libero_plus) / "libero" / "libero"
    payload = json.loads((root / "benchmark" / "task_classification.json").read_text())[suite]
    bench = suite_object(suite)
    tasks = []
    for entry in payload:
        name = str(entry["name"])
        task_id = int(entry["id"])
        tasks.append(Task(suite=suite, task_id=task_id, track=str(entry["category"]),
                          bddl=str(root / "bddl_files" / suite / f"{name}.bddl"),
                          instruction=bench.get_task(task_id - 1).language))
    return tasks


#: Standard LIBERO: ten tasks per suite and fifty published start states each. Counts are the
#: episode totals the published headline numbers are quoted over (10 tasks x trials).
STANDARD_INSTANCES = {"libero_spatial": 500, "libero_object": 500, "libero_goal": 500,
                      "libero_10": 500, "libero_90": 500}


def standard_suite(suite: str):
    """The plain LIBERO benchmark object, built once per process and narrowed to one suite."""
    return suite_object(suite)


def standard_tasks(libero_home: Path, suite: str, trials: int) -> list[Task]:
    """Standard LIBERO as a flat instance list: task ``t`` trial ``j`` is one episode.

    The published LIBERO protocol is fifty trials per task from fifty recorded start states, so an
    episode is a ``(task, trial)`` pair and not a task. The track label is the suite itself: this
    benchmark has no perturbation categories, and mixing it into one of LIBERO-plus's would make
    two different measurements look like one.
    """
    import contextlib as _contextlib
    import io as _io

    bench = standard_suite(suite)
    tasks: list[Task] = []
    for task_id in range(1, bench.get_num_tasks() + 1):
        task = bench.get_task(task_id - 1)
        bddl = Path(libero_home) / "libero" / "libero" / "bddl_files" / task.problem_folder / task.bddl_file
        with _contextlib.redirect_stdout(_io.StringIO()):
            states = np.asarray(bench.get_task_init_states(task_id - 1), dtype=np.float64)
        for trial in range(min(trials, len(states))):
            tasks.append(Task(suite=suite, task_id=len(tasks) + 1, track=suite,
                              bddl=str(bddl), instruction=task.language,
                              init_state=states[trial]))
    return tasks


def plan(suites: list[str], *, unit: int, counts: dict[str, int],
         tracks: dict[str, list[str]] | None = None,
         wanted: list[str] | None = None,
         full_tracks: bool = False) -> list[queue.Unit]:
    """The work list: every instance, a track subset, or the first ``unit`` of each track.

    ``--per-track N`` is the cheap way to touch every code path -- seven tracks times four suites in
    a couple of minutes instead of the full 10030 -- without pretending it is a headline number.
    When ``full_tracks`` is true, every instance of each selected track is cut into ``unit`` chunks.
    """
    units: list[queue.Unit] = []
    for suite in suites:
        if tracks is None:
            units.extend(queue.units(suite, counts[suite], size=unit))
        elif full_tracks:
            units.extend(queue.units_for_tracks(suite, tracks[suite], size=unit, wanted=wanted))
        else:
            units.extend(queue.units_by_track(suite, tracks[suite], size=unit, wanted=wanted))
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


def init_state_for(libero_plus: Path, suite: str, bddl: str, task_id: int,
                   preset: np.ndarray | None = None) -> np.ndarray | None:
    """The benchmark's own start state for one instance.

    ``preset`` is a state the caller already holds -- plain LIBERO ships fifty per task and one trial
    is one of them -- in which case no registry lookup happens.

    LIBERO-plus ships one row per instance and its protocol is one trial, so the row comes from the
    benchmark registry (`get_task_init_states`), which also knows that the Objects Layout track keeps
    its states under ``init_files/libero_newobj/``. Getting this wrong is silent and expensive:
    without it every episode starts from a default reset pose, measured at 0/2 on two instances whose
    expected rate is ~98%.
    """
    if preset is not None:
        return np.asarray(preset, dtype=np.float64)
    with contextlib.redirect_stdout(io.StringIO()):
        states = suite_object(suite).get_task_init_states(task_id - 1)
    return np.asarray(states[0], dtype=np.float64)


def run_unit(tasks: list[Task], policy, *, suite: str, libero_plus: Path,
             make_env=None, run_pool=None, replan_steps: int = 0,
             max_steps: int | None = None,
             width: int = 1, fast_sim: bool = False) -> dict[str, dict[str, int]]:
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

    The environments still run in lockstep, so one policy forward serves ``width`` queries --
    the batching is what the pool was for, and it does not need shared environments to work.
    """
    scenes = libero_env.fast_simulation() if fast_sim and make_env is None else contextlib.nullcontext()
    make_env = make_env or libero_env.make_env
    budget = libero_env.max_steps_for(suite) if max_steps is None else max_steps
    rows: dict[str, dict[str, int]] = {}

    def record_result(task: Task, ok: bool, steps: int) -> None:
        row = rows.setdefault(task.track, {"total_count": 0, "success_count": 0})
        row["total_count"] += 1
        row["success_count"] += int(ok)
        # a failure that ends exactly at the cap is a timeout, not a wrong action; the budget
        # has to be defensible before the rate is
        if not ok and steps >= budget:
            row["timeout_count"] = row.get("timeout_count", 0) + 1

    if run_pool is None:
        def make_actor(task: Task) -> actors_module.Actor:
            env = make_env(Path(task.bddl), seed=SEED, horizon=budget + libero_env.NUM_STEPS_WAIT)
            try:
                state = init_state_for(libero_plus, suite, task.bddl, task.task_id,
                                       getattr(task, "init_state", None))
            except Exception:
                with contextlib.suppress(Exception):
                    env.close()
                raise
            return actors_module.Actor(env=env, prompt=task.instruction, max_steps=budget,
                                       init_state=state, seed=SEED,
                                       query_rgb_only=fast_sim and libero_env.can_hold_rgb(env))

        factories = [functools.partial(make_actor, task) for task in tasks]
        with scenes:
            results = actors_module.run_refill_pool(
                factories, policy, width=width,
                replan_steps=0 if replan_steps is None else replan_steps)
        for task, (ok, steps) in zip(tasks, results, strict=True):
            record_result(task, ok, steps)
        return rows

    for offset in range(0, len(tasks), width):
        batch = tasks[offset: offset + width]
        envs = [make_env(Path(task.bddl), seed=SEED,
                         horizon=budget + libero_env.NUM_STEPS_WAIT)
                for task in batch]
        try:
            actors = []
            for env, task in zip(envs, batch, strict=True):
                state = init_state_for(libero_plus, suite, task.bddl, task.task_id,
                                       getattr(task, "init_state", None))
                actors.append(actors_module.Actor(
                    env=env, prompt=task.instruction,
                    max_steps=budget,
                    init_state=state,
                    seed=SEED, query_rgb_only=fast_sim and libero_env.can_hold_rgb(env)))
            results = (run_pool(actors, policy) if replan_steps is None
                       else run_pool(actors, policy, replan_steps=replan_steps))
        finally:
            for env in envs:
                with contextlib.suppress(Exception):
                    env.close()
        for task, (ok, steps) in zip(batch, results, strict=True):
            record_result(task, ok, steps)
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

    from aefd.model import build_model, load_norm_stats, model_config

    config = model_config(action_horizon=args.action_horizon,
                          discrete_state_input=bool(args.discrete_state))
    model = build_model(config, args.ckpt, "cuda").eval()
    stats = load_norm_stats(args.norm_stats or checkpoint_stats(args.ckpt))
    policy = make_policy(model, stats, args)
    tasks_by_suite = {suite: read_tasks(Path(args.libero_plus), suite) for suite in args.suites}
    for unit in queue.pending(Path(args.out), units):
        tasks = tasks_by_suite[unit.suite][unit.start - 1: unit.start - 1 + unit.count]
        queue.report(Path(args.out), unit,
                     run_unit(tasks, policy, suite=unit.suite, libero_plus=Path(args.libero_plus),
                              width=args.envs_per_shard, replan_steps=args.replan_steps,
                              fast_sim=args.fast_sim,
                              max_steps=getattr(args, "max_steps", 0) or None))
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

    ``aefd.train`` writes it under openpi's asset id (``assets/physical-intelligence/libero``), which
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
    from aefd.model import Inputs, camera_keys, sample_actions

    wrist_mask = bool(getattr(args, "wrist_mask", False))
    inputs = Inputs(norm_stats=norm_stats, action_dim=model.config.action_dim,
                    max_token_len=args.max_token_len,
                    discrete_state=bool(args.discrete_state), wrist_mask=wrist_mask)

    sampler = None
    if getattr(args, "graph_batches", None):
        from aefd.eval.graphs import EvalGraphs

        sampler = EvalGraphs(model, args.graph_batches)

    def policy(queries: list[tuple[np.ndarray, np.ndarray, str]]) -> np.ndarray:
        batch = policy_batch(queries)
        observation = inputs.observation(batch, image_key="images_perturbed", device="cuda")
        chunks = sample_actions(model, observation, seeds=1, num_steps=args.flow_steps,
                                image_keys=camera_keys(wrist_mask), sampler=sampler)
        return unnormalize_actions(chunks[:, 0].cpu().numpy(), norm_stats)

    return policy


def policy_batch(queries: list[tuple[np.ndarray, np.ndarray, str]]) -> dict:
    """Evaluation uses the same raw-state contract as PairedDataset."""
    return {"images_perturbed": np.stack([query[0] for query in queries]),
            "state": np.stack([query[1] for query in queries]),
            "prompt": [query[2] for query in queries]}


# Exact, commonly used pool and server sizes. Only sizes actually requested are captured.
DEFAULT_GRAPH_BATCHES = tuple(range(1, 17))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="openpi PyTorch checkpoint directory")
    parser.add_argument("--norm-stats", default=None, help="norm_stats.json; default: next to --ckpt")
    parser.add_argument("--libero-plus", default=None, help="LIBERO-plus checkout")
    parser.add_argument("--libero-home", default=None, help="plain LIBERO checkout")
    parser.add_argument("--bench", default="both", choices=["libero_plus", "libero", "both"],
                        help="which benchmark; 'both' runs plain LIBERO then LIBERO-plus")
    parser.add_argument("--out", required=True, help="results directory (claims/, results/)")
    parser.add_argument("--gpus", type=int, default=8, help="servers, one per card")
    parser.add_argument("--shards", type=int, default=8,
                        help="environment processes per card; the simulator, not the model, is the "
                             "bottleneck, so this is the throughput knob")
    parser.add_argument("--socket", default=None, help="socket a server binds or a shard connects to")
    parser.add_argument("--server-wait", type=float, default=300.0, metavar="SECONDS",
                        help="how long a shard waits for its policy server's socket; a server loads "
                             "a 3.6b checkpoint from shared storage before binding, and on a 4-card "
                             "node with 32 shards competing for the same NFS the 300 s default was "
                             "measured to expire (2026-12-03): polling cost, not a broken run")
    parser.add_argument("--trials", type=int, default=50,
                        help="plain LIBERO: start states per task (published protocol uses 50)")
    parser.add_argument("--per-track", type=int, default=None,
                        help="first N instances of every track, to touch each code path cheaply")
    parser.add_argument("--only-tracks", nargs="+", default=None, metavar="TRACK",
                        help="restrict to these perturbation tracks; works with --per-track N "
                             "(first N per track) or without it (every instance of each track)")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="per-episode step cap override; 0 keeps the benchmark's own per-suite "
                             "table (220/280/300/520)")
    parser.add_argument("--unit", type=int, default=queue.DEFAULT_UNIT, help="instances per unit")
    parser.add_argument("--replan-steps", type=int, default=5,
                        help="actions executed open-loop before re-querying; 0 = the model's whole "
                             "chunk (the previous arms' setting), 5 = openpi's own LIBERO client")
    parser.add_argument("--envs-per-shard", type=int, default=4,
                        help="environments a shard steps in lockstep, so one request-reply buys "
                             "that many chunks instead of one. Measured on one A100, eight shards: "
                             "4 gives 1171 instances/h at mean batch 7.65 against 525/h at mean "
                             "batch 3.21 for 1, and the marginal cost of a row caps the gain above "
                             "that")
    parser.add_argument("--suites", nargs="+", default=list(INSTANCES))
    parser.add_argument("--max-tasks", type=int, default=0, help="cap per suite (smoke)")
    parser.add_argument("--flow-steps", type=int, default=10)
    parser.add_argument("--fast-sim", action=argparse.BooleanOptionalAction, default=None,
                        help="Cache compiled scenes and avoid redundant image processing (default on)")
    graphs = parser.add_mutually_exclusive_group()
    graphs.add_argument("--graph-batches", nargs="+", type=int, metavar="N",
                        help="Exact CUDA Graph batch sizes for ten-step sampling (default 1 through 16)")
    graphs.add_argument("--no-graphs", dest="graph_batches", action="store_const", const=[],
                        help="Run all policy requests without CUDA Graphs")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    parser.add_argument("--report-only", action="store_true", help="aggregate what is finished")
    parser.add_argument("--progress", action="store_true", help="count finished units, never raise")
    parser.add_argument("--worker-gpu", type=int, default=None,
                        help="internal: run one worker for this card instead of launching them")
    args = parser.parse_args(argv)
    if args.graph_batches and (args.flow_steps != 10 or min(args.graph_batches) <= 0):
        parser.error("--graph-batches needs positive batch sizes and --flow-steps 10")
    if args.graph_batches is not None:
        args.graph_batches = sorted(set(args.graph_batches))
    return args


def resolve_performance_options(args, *, default_graph_batches=DEFAULT_GRAPH_BATCHES) -> None:
    """Resolve each phase independently, keeping an existing queue's execution settings."""
    if getattr(args, "graph_batches", None) is not None and getattr(args, "fast_sim", None) is not None:
        return
    previous = None
    if getattr(args, "out", None):
        path = Path(args.out) / "protocol.json"
        if path.is_file():
            previous = json.loads(path.read_text())
    if getattr(args, "graph_batches", None) is None:
        default = list(default_graph_batches) if args.flow_steps == 10 else []
        args.graph_batches = default if previous is None else previous.get("graph_batches", [])
    if getattr(args, "fast_sim", None) is None:
        args.fast_sim = True if previous is None else previous.get("fast_sim", False)


def resolve_input_contract(args) -> None:
    """Take the input interface from the checkpoint itself; there is no override.

    A checkpoint's weights are only meaningful under the interface they were trained with -- the
    horizon decides the action tensor's shape and ``discrete_state`` decides whether proprioception
    reaches the model at all (pi0.5 has no state projection, only the prompt tokens). Every
    checkpoint this repo writes records both in ``aefd.json``; one released without it is rejected
    rather than guessed at, because a wrong horizon or a silently disabled state path changes the
    score without changing anything that looks wrong.
    """
    meta_path = Path(args.ckpt) / "aefd.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path}: no recorded input contract, refusing to guess")
    contract = json.loads(meta_path.read_text()).get("input_contract") or {}
    for name in ("discrete_state", "action_horizon", "max_token_len"):
        if name not in contract:
            raise ValueError(f"{meta_path}: input_contract has no {name}")
        setattr(args, name, contract[name])
    # Checkpoints written before the wrist-masked protocol have no key and were trained with
    # both cameras; a recorded boolean is honoured unchanged, never overridden on the CLI.
    args.wrist_mask = bool(contract.get("wrist_mask", False))
    resolve_performance_options(args)


#: Settings that decide *how* an instance is scored. Deliberately not the work-selection keys
#: (`suites`, `per_track`, `max_tasks`, `unit`, `envs_per_shard`): sharded jobs share one `--out` and
#: legitimately disagree on which instances they take and how many run at once. Guarding those
#: made every suite after the first refuse to start with "evaluation protocol changed", which is a
#: sharding pattern, not a protocol change.
PROTOCOL_KEYS = ("discrete_state", "action_horizon", "max_token_len", "wrist_mask",
                 "flow_steps", "replan_steps")


def recorded_path(value) -> str:
    """A path that identifies the experiment rather than the machine it ran on.

    The same tree is reachable at a project path and at a task-container path -- the container
    wrapper symlinks one to the other -- so ``resolve()`` returns a different absolute string in each
    namespace. Comparing those strings made this guard reject a queue it had itself written, which
    reads as "the protocol changed" when nothing did. ``AEFD_PATH_ROOT`` names the mount root and
    everything is recorded relative to it; without it the absolute path is kept, which is the old
    behaviour.
    """
    path = Path(value).resolve()
    root = os.environ.get("AEFD_PATH_ROOT") or os.environ.get("ECSD_PATH_ROOT")
    if not root:
        return str(path)
    with contextlib.suppress(ValueError):
        return str(path.relative_to(Path(root).resolve()))
    return str(path)


def record_protocol(args) -> None:
    """A queue may resume only with the same checkpoint, statistics and evaluation settings."""
    ckpt = Path(args.ckpt).resolve()
    weights = ckpt / "model.safetensors"
    norm_path = Path(args.norm_stats or checkpoint_stats(ckpt)).resolve()
    step_budget = args.max_steps if getattr(args, "max_steps", 0) else libero_env.STEP_BUDGET
    protocol = {key: getattr(args, key) for key in PROTOCOL_KEYS}
    protocol["graph_batches"] = getattr(args, "graph_batches", [])
    protocol["fast_sim"] = getattr(args, "fast_sim", False)
    protocol.update({"checkpoint": recorded_path(ckpt), "weights_bytes": weights.stat().st_size,
                     "weights_mtime_ns": weights.stat().st_mtime_ns,
                     "norm_stats_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
                     "libero_plus": recorded_path(args.libero_plus), "seed": SEED,
                     "state_contract": "raw_simulator_then_inputs_quantile_once",
                     "image_size": libero_env.RESIZE, "settle_steps": libero_env.NUM_STEPS_WAIT,
                     "max_steps": step_budget,
                     "prompt": "benchmark_task_language", "env_seed": SEED,
                     "egl_context_guard": True,
                     "stack": libero_env.FROZEN_STACK})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    if path.exists():
        # compare the guard's own keys only: an earlier record may carry work-selection keys from
        # before they were excluded, and those must not make a resumable queue look incompatible
        previous = json.loads(path.read_text())
        previous.setdefault("graph_batches", [])  # previous evaluations ran without graphs
        previous.setdefault("fast_sim", False)
        previous.setdefault("wrist_mask", False)  # previous checkpoints kept both cameras
        recorded = {key: previous.get(key) for key in protocol}
        if recorded != protocol:
            raise ValueError("evaluation protocol changed; use a new --out directory")
    else:
        if any((out / "results").glob("*.json")):
            raise ValueError("existing results have no protocol record; use a new --out directory")
        path.write_text(json.dumps(protocol, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    counts = {suite: (args.max_tasks or INSTANCES[suite]) for suite in args.suites}
    if args.per_track or args.only_tracks:
        tracks = {suite: [task.track for task in read_tasks(Path(args.libero_plus), suite)]
                  for suite in args.suites}
        units = plan(args.suites, unit=args.per_track or args.unit, counts=counts, tracks=tracks,
                     wanted=args.only_tracks, full_tracks=not args.per_track)
    else:
        units = plan(args.suites, unit=args.unit, counts=counts)

    if args.progress:
        print(queue.progress(out, units))
        return 0

    if args.report_only:
        print(queue.summary(queue.aggregate(out, args.suites)))
        return 0
    if args.dry_run:
        resolve_performance_options(args)
        print(f"graph_batches={args.graph_batches} fast_sim={args.fast_sim}")
        total = sum(unit.count for unit in units)
        print(f"{len(units)} unit(s) over {args.gpus} worker(s), {total} instances")
        for unit in units[:5]:
            print(f"  {unit.name}")
        print("  ..." if len(units) > 5 else "")
        print("remaining:", len(queue.missing(out, units)))
        return 0

    if args.worker_gpu is not None:
        resolve_input_contract(args)
        return worker(args.worker_gpu, args, units)

    resolve_input_contract(args)
    record_protocol(args)

    # One subprocess per card rather than multiprocessing: the worker needs the parent's whole
    # environment (EGL vendor dir, MAGICK_HOME, PYTHONPATH) and it must not re-import __main__,
    # which is what `spawn` does and what made the first attempt fail on a library that the parent
    # could import. A subprocess also keeps each card's output separable.
    import subprocess

    base = [argument for argument in sys.argv[1:] if not argument.startswith("--worker-gpu")]
    workers = []
    for gpu in range(args.gpus):
        command = [sys.executable, "-m", "aefd.eval.libero_plus", *base, "--worker-gpu", str(gpu)]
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
