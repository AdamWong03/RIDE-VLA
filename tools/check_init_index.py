"""Is ``task_id - 1`` really the index of the instance's own entry in the benchmark suite?

``init_state_for`` asks the registry for ``get_task_init_states(task_id - 1)``, and the registry is
what knows that Objects Layout states live under ``init_files/libero_newobj/``. If ``task_id`` is not
the position of the instance in ``suite.tasks``, every instance is scored from another instance's
object layout -- silently, because the task still runs, it just starts somewhere else. The Objects
Layout track measured 60.8% for the released checkpoint against a reference of 86.4, so this is the
first thing to rule out.
"""
from __future__ import annotations

import contextlib
import io
import pathlib

from ecsd.eval.libero_plus import read_tasks, suite_object

ROOT = pathlib.Path("/nfs/dataset-ofs-llm-ssd/user/shengrenren_i/research/LIBERO-plus")


def main() -> int:
    for suite_name in ("libero_goal", "libero_object"):
        tasks = read_tasks(ROOT, suite_name)
        with contextlib.redirect_stdout(io.StringIO()):
            suite = suite_object(suite_name)
        print(f"{suite_name}: instances {len(tasks)}, suite.tasks {len(suite.tasks)}")
        for task in (tasks[0], tasks[len(tasks) // 2], tasks[-1]):
            stem = pathlib.Path(task.bddl).stem
            try:
                name = suite.get_task(task.task_id - 1).name
            except Exception as error:  # reported, not handled
                print(f"  id={task.task_id} raised {type(error).__name__}: {error}")
                continue
            verdict = "OK" if name == stem else "MISMATCH"
            print(f"  {verdict} id={task.task_id} track={task.track[:18]:18s} "
                  f"suite[{task.task_id - 1}]={name[:34]:34s} stem={stem[:34]}")
        moved = sum(1 for task in tasks
                    if suite.get_task(task.task_id - 1).name != pathlib.Path(task.bddl).stem)
        print(f"  {moved}/{len(tasks)} instances resolve to a different task name")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
