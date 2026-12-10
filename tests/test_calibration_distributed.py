"""Acceptance for review item F2: the boundary calibration measures the batch the run steps with.

Four local microbatches are accumulated, the gradient is reduced over ranks exactly once, and the
result is compared against the gradient of one effective batch of the same rows. The comparison runs
under a real two-rank `gloo` group (see `tests/calibration_worker.py`), because the property under
test is the reduction, not the arithmetic of a single process.
"""
from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parent.parent
WORKER = REPO / "tests" / "calibration_worker.py"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_accumulated_calibration_gradients_match_one_effective_batch():
    assert WORKER.is_file()
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
               "--master_port", str(_free_port()), str(WORKER)]
    env = dict(os.environ, PYTHONPATH=f"{REPO}:{REPO / 'third_party' / 'openpi' / 'src'}"
                                     f":{os.environ.get('PYTHONPATH', '')}")
    finished = subprocess.run(command, capture_output=True, text=True, env=env, timeout=600)
    output = finished.stdout + finished.stderr
    if finished.returncode != 0 or "OK max_abs_diff" not in output:
        pytest.fail(f"worker did not report a match (exit {finished.returncode}):\n{output[-2000:]}")
