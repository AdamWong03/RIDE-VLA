"""Share short, ordered blocks across evaluation processes using file claims."""

from __future__ import annotations

import json
import os
import socket
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_UNIT = 10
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


def _track_runs(suite: str, tracks: Sequence[str], wanted: Sequence[str] | None = None) -> list[tuple[str, int, int]]:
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


def units_by_track(suite: str, tracks: Sequence[str], size: int, wanted: Sequence[str] | None = None) -> list[Unit]:
    """Select the first few contiguous instances from each requested track."""
    if size <= 0:
        raise ValueError(f"unit size must be positive, got {size}")
    runs = _track_runs(suite, tracks, wanted=wanted)
    return [Unit(suite, start, min(size, count)) for _, start, count in runs]


def units_for_tracks(
    suite: str, tracks: Sequence[str], size: int = DEFAULT_UNIT, wanted: Sequence[str] | None = None
) -> list[Unit]:
    """Cut every instance of the selected contiguous track(s) into units of at most ``size``."""
    if size <= 0:
        raise ValueError(f"unit size must be positive, got {size}")
    result: list[Unit] = []
    for _, start, count in _track_runs(suite, tracks, wanted=wanted):
        for offset in range(0, count, size):
            result.append(Unit(suite, start + offset, min(size, count - offset)))
    return result


def holder_is_alive(path: Path) -> bool:
    """Check the owner on this host. Claims on a different host expire by age."""
    try:
        mtime = path.stat().st_mtime
        contents = path.read_text().split()
    except FileNotFoundError:
        return False
    if time.time() - mtime >= CLAIM_TTL_SECONDS:
        return False
    # Another process can observe the O_EXCL file between creation and the first write.
    if not contents:
        return True
    pid, _, host = contents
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
    temporary.write_text(
        json.dumps({"suite": unit.suite, "start": unit.start, "count": unit.count, "categories": counts}, indent=2)
        + "\n"
    )
    temporary.rename(path)
    release(root, unit)
    return path


def aggregate(root: Path, suites: Sequence[str]) -> dict[str, dict[str, dict[str, int]]]:
    """Summarize completed units for inspection. The paired report checks completeness."""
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
    """Report finished unit counts by suite."""
    finished_units = [unit for unit in candidates if finished(root, unit)]
    suites = list(dict.fromkeys(unit.suite for unit in candidates))
    done = {name: sum(1 for unit in finished_units if unit.suite == name) for name in suites}
    total = {name: sum(1 for unit in candidates if unit.suite == name) for name in suites}
    lines = [f"{name:14s} {done[name]:4d}/{total[name]:<4d} units" for name in suites]
    lines.append(
        f"{'ALL':14s} {len(finished_units):4d}/{len(candidates):<4d} units "
        f"= {100.0 * len(finished_units) / max(len(candidates), 1):5.1f}%"
    )
    return "\n".join(lines)


def missing(root: Path, candidates: Sequence[Unit]) -> list[Unit]:
    """Units with neither a result nor a live claim -- what a resumed run still has to do."""
    return [
        unit
        for unit in candidates
        if not finished(root, unit) and not (root / "claims" / f"{unit.name}.claim").exists()
    ]


def summary(totals: dict[str, dict[str, dict[str, int]]]) -> str:
    """The table the run prints: per suite, per track, and the pooled row."""
    pooled: dict[str, dict[str, int]] = {}
    lines = []
    for suite, rows in totals.items():
        total = sum(row["total_count"] for row in rows.values())
        ok = sum(row["success_count"] for row in rows.values())
        lines.append(f"{suite:<16} {ok}/{total} = {100 * ok / total:.2f}%")
        for category, row in sorted(rows.items()):
            lines.append(
                f"    {category:<24}{row['success_count']:>6}/{row['total_count']:<6}"
                f"{100 * row['success_count'] / row['total_count']:>6.1f}%"
            )
            acc = pooled.setdefault(category, {"total_count": 0, "success_count": 0})
            acc["total_count"] += row["total_count"]
            acc["success_count"] += row["success_count"]
    lines.append(f"{'ALL':<16} {pooled_total(pooled)}")
    return "\n".join(lines)


def pooled_total(pooled: dict[str, dict[str, int]]) -> str:
    """Display the case-weighted score and the unweighted category mean separately."""
    rates = [100 * row["success_count"] / row["total_count"] for row in pooled.values() if row["total_count"]]
    total = sum(row["total_count"] for row in pooled.values())
    ok = sum(row["success_count"] for row in pooled.values())
    mean = f"track mean {sum(rates) / len(rates):.2f}%" if rates else "track mean --"
    pooled_rate = f"case-weighted {100 * ok / total:.2f}% ({ok}/{total})" if total else "case-weighted --"
    return f"{mean}   {pooled_rate}   over {len(rates)} tracks"


def pending(root: Path, candidates: Sequence[Unit]) -> Iterator[Unit]:
    """Scan the plan once per worker to bound metadata traffic on shared storage."""
    for unit in candidates:
        if finished(root, unit) or not claim(root, unit):
            continue
        # A previous owner may have finished between the first check and our claim.
        if finished(root, unit):
            release(root, unit)
            continue
        yield unit
