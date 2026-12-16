"""Guards for the Phase 4 training-interface smoke: it must only accept explicitly test_only data."""

from __future__ import annotations

import json

import pytest

from real_robot.training_smoke import TEST_ONLY_MARKER, _load_test_only_dataset


def test_training_smoke_refuses_dataset_without_test_only_marker(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "test_only", "test_only": True, "formal": False, "task_id": "t", "instruction": "i"})
    )
    with pytest.raises(RuntimeError, match="TEST_ONLY_DO_NOT_TRAIN"):
        _load_test_only_dataset(tmp_path)


def test_training_smoke_refuses_formal_manifest_even_with_marker(tmp_path):
    (tmp_path / TEST_ONLY_MARKER).write_text("")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "formal", "formal": True, "test_only": False, "task_id": "t", "instruction": "i"})
    )
    with pytest.raises(RuntimeError, match="only accepts explicitly test_only"):
        _load_test_only_dataset(tmp_path)
