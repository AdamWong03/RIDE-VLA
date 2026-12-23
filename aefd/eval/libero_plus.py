"""LIBERO and LIBERO-Plus tasks and the shared closed-loop protocol."""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aefd.eval import actors as actors_module
from aefd.eval import libero_env
from aefd.eval import workqueue as queue

# Registry counts allow planning without importing the simulator.
INSTANCES = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}

SEED = libero_env.SEED
TRACKS = (
    "Camera Viewpoints",
    "Robot Initial States",
    "Objects Layout",
    "Light Conditions",
    "Language Instructions",
    "Background Textures",
    "Sensor Noise",
)


@dataclass(frozen=True)
class Task:
    """One 1-based benchmark instance. Standard trials already carry their state."""

    suite: str
    task_id: int
    track: str
    bddl: str
    instruction: str
    init_state: np.ndarray | None = None


def read_tasks(libero_plus: Path, suite: str) -> list[Task]:
    """Keep the registry language verbatim and tie every trial to its own initial state."""
    root = libero_plus / "libero/libero"
    entries = json.loads((root / "benchmark/task_classification.json").read_text())[suite]
    bench = suite_object(suite)
    if len(entries) != INSTANCES[suite] or bench.get_num_tasks() != len(entries):
        raise ValueError(f"{suite}: unexpected LIBERO-Plus instance count")
    tasks = []
    for i, entry in enumerate(entries, 1):
        registered = bench.get_task(i - 1)
        if int(entry["id"]) != i or registered.name != entry["name"] or entry["category"] not in TRACKS:
            raise ValueError(f"{suite}: registry mismatch for instance {i}")
        bddl = root / "bddl_files" / suite / registered.bddl_file
        tasks.append(Task(suite, i, entry["category"], str(bddl), registered.language))
    return tasks


TRIALS = 50
STANDARD_INSTANCES = dict.fromkeys(INSTANCES, 10 * TRIALS)


def standard_tasks(libero_home: Path, suite: str) -> list[Task]:
    """Ten standard tasks per suite, each with the fifty published start states."""
    bench = suite_object(suite)
    if bench.get_num_tasks() != 10:
        raise ValueError(f"{suite}: expected ten standard tasks")
    tasks = []
    for index in range(10):
        task = bench.get_task(index)
        bddl = libero_home / "libero/libero/bddl_files" / task.problem_folder / task.bddl_file
        with contextlib.redirect_stdout(io.StringIO()):
            states = np.asarray(bench.get_task_init_states(index), dtype=np.float64)
        if len(states) != TRIALS:
            raise ValueError(f"{suite}/{task.name}: expected {TRIALS} initial states")
        for state in states:
            tasks.append(Task(suite, len(tasks) + 1, suite, str(bddl), task.language, state))
    return tasks


def plan(
    suites: list[str],
    *,
    unit: int,
    counts: dict[str, int],
    tracks: dict[str, list[str]] | None = None,
    wanted: list[str] | None = None,
    full_tracks: bool = False,
) -> list[queue.Unit]:
    """Plan a full suite, selected tracks, or a short sample of each track."""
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
    """Construct the requested suite once per shard."""
    from libero.libero import benchmark

    with contextlib.redirect_stdout(io.StringIO()):
        return benchmark.get_benchmark_dict()[suite]()


def init_state_for(task: Task) -> np.ndarray:
    if task.init_state is not None:
        return task.init_state
    # Only the Plus registry knows the alternate state paths for Objects Layout.
    with contextlib.redirect_stdout(io.StringIO()):
        states = suite_object(task.suite).get_task_init_states(task.task_id - 1)
    return np.asarray(states[0], dtype=np.float64)


def run_unit(
    tasks: list[Task],
    policy,
    *,
    suite: str,
    make_env=None,
    replan_steps: int = 5,
    max_steps: int | None = None,
    width: int = 1,
    fast_sim: bool = False,
) -> dict[str, dict[str, int]]:
    """A task's BDDL selects its perturbation. Each instance needs its own environment."""
    scenes = libero_env.fast_simulation() if fast_sim and make_env is None else contextlib.nullcontext()
    make_env = make_env or libero_env.make_env
    budget = libero_env.STEP_BUDGET[suite] if max_steps is None else max_steps

    def make_actor(task):
        state = init_state_for(task)
        env = make_env(Path(task.bddl), horizon=budget + libero_env.NUM_STEPS_WAIT)
        return actors_module.Actor(
            env=env,
            prompt=task.instruction,
            max_steps=budget,
            init_state=state,
            instance=(zlib.crc32(suite.encode()), task.task_id),
            query_rgb_only=fast_sim and libero_env.can_hold_rgb(env),
        )

    factories = [functools.partial(make_actor, task) for task in tasks]
    with scenes:
        results = actors_module.run_refill_pool(factories, policy, width=width, replan_steps=replan_steps)
    rows = {}
    for task, (ok, steps) in zip(tasks, results, strict=True):
        row = rows.setdefault(task.track, {"total_count": 0, "success_count": 0})
        row["total_count"] += 1
        row["success_count"] += int(ok)
        if not ok and steps >= budget:
            row["timeout_count"] = row.get("timeout_count", 0) + 1
    return rows


def make_policy(model, norm_stats, graph_batches):
    import torch

    from aefd.data.space import unnormalize
    from aefd.eval.graphs import EvalGraphs
    from aefd.flow import Observation
    from aefd.model import tokenize
    from aefd.objective import pixels_on
    from aefd.recipe import CONTROL_DIM

    sampler = EvalGraphs(model, graph_batches)

    @torch.inference_mode()
    def policy(queries):
        images, noise, prompts = zip(*queries, strict=True)
        tokens, masks = tokenize(prompts)
        obs = Observation(
            pixels_on(torch.from_numpy(np.stack(images)), "cuda"),
            torch.as_tensor(tokens, device="cuda", dtype=torch.long),
            torch.as_tensor(masks, device="cuda", dtype=torch.bool),
        )
        chunks = sampler(obs, torch.as_tensor(np.stack(noise), device="cuda"))
        return unnormalize(chunks[..., :CONTROL_DIM].cpu().numpy(), norm_stats["actions"])

    return policy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--libero-plus")
    parser.add_argument("--libero-home")
    parser.add_argument("--bench", choices=("libero_plus", "libero", "both"), default="both")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--shards", type=int, default=8, help="environment processes per GPU")
    parser.add_argument("--envs-per-shard", type=int, default=4)
    parser.add_argument("--socket")
    parser.add_argument("--server-wait", type=float, default=600)
    parser.add_argument("--per-track", type=int)
    parser.add_argument("--only-tracks", nargs="+", choices=TRACKS)
    parser.add_argument("--max-steps", type=int, default=0, help="short diagnostic episode cap")
    parser.add_argument("--unit", type=int, default=queue.DEFAULT_UNIT)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--suites", nargs="+", choices=INSTANCES, default=list(INSTANCES))
    parser.add_argument("--max-tasks", type=int, default=0, help="cap instances per suite for smoke tests")
    parser.add_argument("--fast-sim", action=argparse.BooleanOptionalAction, default=True)
    graphs = parser.add_mutually_exclusive_group()
    graphs.add_argument("--graph-batches", nargs="+", type=int, default=list(range(1, 17)))
    graphs.add_argument("--no-graphs", dest="graph_batches", action="store_const", const=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    if min(args.gpus, args.shards, args.envs_per_shard, args.unit, args.server_wait, *args.graph_batches) <= 0:
        parser.error("worker counts, server wait, unit size and graph sizes must be positive")
    if args.max_tasks < 0 or args.max_steps < 0 or (args.per_track is not None and args.per_track < 1):
        parser.error("invalid diagnostic limit")
    if args.max_tasks and (args.per_track or args.only_tracks):
        parser.error("--max-tasks cannot be combined with a track filter")
    if len(set(args.suites)) != len(args.suites):
        parser.error("duplicate suite")
    if not 1 <= args.replan_steps <= 10:
        parser.error("replan every 1 to 10 actions")
    args.graph_batches = sorted(set(args.graph_batches))
    return args


def resolve_input_contract(args):
    from aefd.experiment import check_checkpoint

    return check_checkpoint(Path(args.ckpt))


def record_protocol(args, meta):
    from aefd.data.cache import sha256
    from aefd.experiment import write_json
    from aefd.recipe import STATS

    ckpt = Path(args.ckpt)
    weights = sha256(ckpt / "model.safetensors")
    if "weights_sha256" in meta and meta["weights_sha256"] != weights:
        raise ValueError("checkpoint bytes differ from training export")
    protocol = {
        "bench": args.bench,
        "checkpoint": str(ckpt.resolve()),
        "weights_sha256": weights,
        "norm_sha256": sha256(ckpt / STATS),
        "input_contract": meta["input_contract"],
        "flow_steps": 10,
        "replan_steps": args.replan_steps,
        "trials": TRIALS if args.bench == "libero" else 1,
        "unit": args.unit,
        "suites": sorted(args.suites),
        "only_tracks": args.only_tracks,
        "per_track": args.per_track,
        "max_tasks": args.max_tasks,
        "graph_batches": args.graph_batches,
        "fast_sim": args.fast_sim,
        "image_size": libero_env.RESIZE,
        "settle_steps": libero_env.NUM_STEPS_WAIT,
        "max_steps": args.max_steps or libero_env.STEP_BUDGET,
        "stack": libero_env.FROZEN_STACK,
        "prompt": "benchmark_task_language",
        "env_seed": SEED,
        "noise": "PCG64(seed,suite_crc32,instance,step)",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("evaluation protocol changed. Use a new results directory")
    elif any((out / "results").glob("*.json")):
        raise ValueError("existing results have no protocol record")
    else:
        write_json(path, protocol)
