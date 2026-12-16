"""Version helpers for the real-robot acquisition package."""

from __future__ import annotations

import subprocess
from pathlib import Path

__version__ = "0.1.0"


def repo_git_commit() -> str | None:
    repo = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2.0
        )
        return out.decode("ascii").strip()
    except Exception:
        return None
