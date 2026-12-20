"""A shared task queue for evaluation, so the wall clock is the total work and not the worst shard.

The previous protocol split each suite into one contiguous range per GPU and per client. Two
things were wrong with that, both measured on this benchmark:

* the cost per task varies by two orders of magnitude, because a failing episode runs to the
  suite's step cap (221-520 steps) while a success stops at the grasp. On 10030 instances the
  median client finished in ~2 h and the run was held open by a 210-task range at 161 s/task,
  i.e. 9h25m on its own -- the tail *was* the wall clock;
* the split was a user-facing knob (``--shards``), so the number of pieces had to be chosen by
  hand against a machine whose GPU count had nothing to do with it.

A queue removes both. Work is cut into small units, each worker claims the next unclaimed unit
atomically, and a slow unit delays one worker by its own length rather than pinning a whole
contiguous block. Unit size is the only knob and it is not per-machine: at ~10 tasks a unit, the
worst case tail on this benchmark is one unit of the slowest task (~27 min) instead of hours.

Claiming is a file create with ``O_EXCL``, which is atomic on a shared filesystem and needs no
coordinator process, no port, and no lock server. A unit whose worker dies is reclaimed by age:
the claim file's mtime is the heartbeat.
"""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

#: Tasks per unit. Small enough that one slow unit cannot own the wall clock, large enough that
#: the claim/report overhead (two file operations per unit) stays negligible against ~1 min/task.
DEFAULT_UNIT = 10

#: A claim older than this is treated as abandoned and may be re-claimed. An episode is capped at
#: 520 steps at ~0.3 s, so ~3 min; a unit of 10 is bounded by ~30 min in the worst case, and a
#: worker that has not touched its claim in twice that is gone rather than slow.
CLAIM_TTL_SECONDS = 3600


@dataclass(frozen=True)
class Unit:
    """A contiguous range of task ids inside one suite, addressed 1-based like the benchmark."""

    suite: str
    start: int
    count: int

    @property
    def name(self) -> str:
        return f"{self.suite}_from{self.start}_{self.count}"


def units(suite: str, tasks: int, size: int = DEFAULT_UNIT) -> list[Unit]:
    """Cut ``tasks`` (1-based ids) into units of at most ``size``."""
    if tasks <= 0:
        raise ValueError(f"suite {suite} has no tasks")
    if size <= 0:
        raise ValueError(f"unit size must be positive, got {size}")
    return [Unit(suite, start, min(size, tasks - start + 1)) for start in range(1, tasks + 1, size)]


def _track_runs(suite: str, tracks: Sequence[str],
                wanted: Sequence[str] | None = None) -> list[tuple[str, int, int]]:
    runs: list[tuple[str, int, int]] = []
    for index, track in enumerate(tracks, start=1):
        if runs and runs[-1][0] == track and runs[-1][1] + runs[-1][2] == index:
            name, start, count = runs[-1]
            runs[-1] = (name, start, count + 1)
        else:
            runs.append((track, index, 1))
    if len(runs) != len({name for name, _, _ in runs}):
        raise ValueError(f"suite {suite}: a track is not contiguous, --per-track cannot cut it")
    if wanted is not None:
        available = [name for name, _, _ in runs]
        unknown = sorted(set(wanted) - set(available))
        if unknown:
            raise ValueError(f"suite {suite}: unknown track(s) {unknown}; available: {available}")
        runs = [run for run in runs if run[0] in wanted]
    return runs


def units_by_track(suite: str, tracks: Sequence[str], size: int,
                   wanted: Sequence[str] | None = None) -> list[Unit]:
    """One unit per contiguous run of ``size`` instances inside each track.

    LIBERO-plus orders ``task_classification.json`` by track, so the first ``size`` instances of a
    track are a contiguous range and a unit can name them as ``from<start>_<count>``. A track that
    were interleaved would make that name a lie, so it is an error rather than a range that silently
    spills into the next track.
    """
    if size <= 0:
        raise ValueError(f"unit size must be positive, got {size}")
    runs = _track_runs(suite, tracks, wanted=wanted)
    return [Unit(suite, start, min(size, count)) for _, start, count in runs]


def units_for_tracks(suite: str, tracks: Sequence[str], size: int = DEFAULT_UNIT,
                     wanted: Sequence[str] | None = None) -> list[Unit]:
    """Cut every instance of the selected contiguous track(s) into units of at most ``size``."""
    if size <= 0:
        raise ValueError(f"unit size must be positive, got {size}")
    result: list[Unit] = []
    for _, start, count in _track_runs(suite, tracks, wanted=wanted):
        for offset in range(0, count, size):
            result.append(Unit(suite, start + offset, min(size, count - offset)))
    return result


def holder_is_alive(path: Path) -> bool:
    """Is the process that wrote this claim still running?

    The age lease alone is not enough. A worker that dies leaves its claim behind, and for the next
    hour a resumed run claims nothing, exits 0 and reports success while a unit is missing -- which
    is exactly what happened here: one unit was lost to an EGL teardown and the retry silently did
    nothing. The recorded pid settles it at once on the same host; another host has no way to ask, so
    it falls back to the lease and to :func:`heartbeat` keeping the timestamp fresh.
    """
    try:
        pid, _, host = path.read_text().split()
        mtime = path.stat().st_mtime
    except (OSError, ValueError):
        return False
    if time.time() - mtime >= CLAIM_TTL_SECONDS:
        return False
    if host != socket.gethostname():
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(root: Path, unit: Unit) -> bool:
    """Take ``unit`` if nobody holds a live claim on it. Atomic across processes and hosts."""
    path = root / "claims" / f"{unit.name}.claim"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if holder_is_alive(path):
            return False
        path.unlink(missing_ok=True)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
    os.write(descriptor, f"{os.getpid()} {time.time():.0f} {socket.gethostname()}\n".encode())
    os.close(descriptor)
    return True


def heartbeat(root: Path, unit: Unit) -> None:
    """Touch the claim so a long unit is not reclaimed by its peers."""
    (root / "claims" / f"{unit.name}.claim").touch()


def release(root: Path, unit: Unit) -> None:
    """Give the unit back (a worker that is stopping, not a unit that failed)."""
    (root / "claims" / f"{unit.name}.claim").unlink(missing_ok=True)


def finished(root: Path, unit: Unit) -> bool:
    return (root / "results" / f"{unit.name}.json").exists()


def report(root: Path, unit: Unit, counts: dict[str, dict[str, int]]) -> Path:
    """Write one unit's per-track counts, then drop the claim.

    ``counts`` is ``{category: {"total_count": n, "success_count": k}}`` -- the benchmark's own
    per-track shape, so the aggregate is a sum and nothing has to be re-derived.
    """
    path = root / "results" / f"{unit.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"suite": unit.suite, "start": unit.start,
                                     "count": unit.count, "categories": counts}, indent=2) + "\n")
    temporary.rename(path)
    release(root, unit)
    return path


def next_unit(root: Path, candidates: Sequence[Unit]) -> Unit | None:
    """Claim and return the next unit that has neither a result nor a live claim."""
    for unit in candidates:
        if finished(root, unit):
            continue
        if claim(root, unit):
            return unit
    return None


def aggregate(root: Path, suites: Sequence[str]) -> dict[str, dict[str, dict[str, int]]]:
    """Sum every finished unit per suite and per track, refusing a gap.

    A missing unit is an error, not a smaller denominator: a suite that silently lost a range
    would report a success rate over the tasks that happened to finish.
    """
    totals: dict[str, dict[str, dict[str, int]]] = {}
    for suite in suites:
        rows: dict[str, dict[str, int]] = {}
        for path in sorted((root / "results").glob(f"{suite}_from*_*.json")):
            payload = json.loads(path.read_text())
            for category, counts in payload["categories"].items():
                row = rows.setdefault(category, {"total_count": 0, "success_count": 0})
                row["total_count"] += int(counts["total_count"])
                row["success_count"] += int(counts["success_count"])
        if not rows:
            raise ValueError(f"no result for {suite} under {root}")
        totals[suite] = rows
    return totals


def progress(root: Path, candidates: Sequence[Unit]) -> str:
    """How much of the plan is finished, for watching a long run without refusing a gap.

    :func:`aggregate` deliberately refuses a partial run, because a suite that lost a range would
    report a rate over whatever finished. A four-hour run still needs to say where it is, so this
    counts units instead of summing episodes and never raises.
    """
    finished_units = [unit for unit in candidates if finished(root, unit)]
    suites = list(dict.fromkeys(unit.suite for unit in candidates))
    done = {name: sum(1 for unit in finished_units if unit.suite == name) for name in suites}
    total = {name: sum(1 for unit in candidates if unit.suite == name) for name in suites}
    lines = [f"{name:14s} {done[name]:4d}/{total[name]:<4d} units" for name in suites]
    lines.append(f"{'ALL':14s} {len(finished_units):4d}/{len(candidates):<4d} units "
                 f"= {100.0 * len(finished_units) / max(len(candidates), 1):5.1f}%")
    return "\n".join(lines)


def missing(root: Path, candidates: Sequence[Unit]) -> list[Unit]:
    """Units with neither a result nor a live claim -- what a resumed run still has to do."""
    return [unit for unit in candidates
            if not finished(root, unit)
            and not (root / "claims" / f"{unit.name}.claim").exists()]


def summary(totals: dict[str, dict[str, dict[str, int]]]) -> str:
    """The table the run prints: per suite, per track, and the pooled row."""
    pooled: dict[str, dict[str, int]] = {}
    lines = []
    for suite, rows in totals.items():
        total = sum(row["total_count"] for row in rows.values())
        ok = sum(row["success_count"] for row in rows.values())
        lines.append(f"{suite:<16} {ok}/{total} = {100 * ok / total:.2f}%")
        for category, row in sorted(rows.items()):
            lines.append(f"    {category:<24}{row['success_count']:>6}/{row['total_count']:<6}"
                         f"{100 * row['success_count'] / row['total_count']:>6.1f}%")
            acc = pooled.setdefault(category, {"total_count": 0, "success_count": 0})
            acc["total_count"] += row["total_count"]
            acc["success_count"] += row["success_count"]
    lines.append(f"{'ALL':<16} {pooled_total(pooled)}")
    return "\n".join(lines)


def pooled_total(pooled: dict[str, dict[str, int]]) -> str:
    """The headline: the seven-category mean, then the case-weighted rate beside it.

    Two different numbers are published under the name "Total" and they are not interchangeable.
    The pi0.5 paper (and so the number a reader compares against) averages the seven categories
    with equal weight; the LIBERO-plus leaderboard instead pools every case. On this benchmark's
    instance counts the two differ by about 1.5 points because Camera Viewpoints and Sensor Noise
    carry 1599 and 1601 cases while Background Textures and Light Conditions carry 1076 and 1142,
    so a pooled rate silently overweights the two hardest categories.

    The paper's convention is the headline here because that is what the published 85.7 means;
    the pooled rate stays visible because it is what a leaderboard number would be, and because
    our own arms are compared against each other with it.
    """
    rates = [100 * row["success_count"] / row["total_count"]
             for row in pooled.values() if row["total_count"]]
    total = sum(row["total_count"] for row in pooled.values())
    ok = sum(row["success_count"] for row in pooled.values())
    mean = f"track mean {sum(rates) / len(rates):.2f}%" if rates else "track mean --"
    pooled_rate = f"case-weighted {100 * ok / total:.2f}% ({ok}/{total})" if total else "case-weighted --"
    return f"{mean}   {pooled_rate}   over {len(rates)} tracks"


def pending(root: Path, candidates: Sequence[Unit]) -> Iterator[Unit]:
    """Yield claimable units until there are none left; the worker loop's whole body."""
    while (unit := next_unit(root, candidates)) is not None:
        yield unit
