import json
from pathlib import Path

import pytest

from aefd.calibration import result
from aefd.data.cache import CAMERAS, FORMAT, QUALITY, SIDE, sha256
from aefd.data.index import SUITES
from aefd.experiment import Machine, identity, write_json
from aefd.launch import check_stage, plan
from aefd.recipe import INPUT_CONTRACT, STATS, Arm


@pytest.fixture
def machine(tmp_path):
    init = tmp_path / "pi05_libero"
    (init / STATS).parent.mkdir(parents=True)
    (init / STATS).write_text("{}")
    (init / "model.safetensors").write_bytes(b"released")
    write_json(init / "aefd.json", {"input_contract": INPUT_CONTRACT})
    data = tmp_path / "pairs"
    tasks = []
    for suite in SUITES:
        for i in range(10):
            key = f"{suite}/task_{i}"
            folder = data / key
            folder.mkdir(parents=True)
            (folder / "frames.bin").write_bytes(b"1")
            (folder / "task.json").write_text("{}")
            tasks.append({"key": key, "frames": 1, "bytes": 1, "task_sha256": sha256(folder / "task.json")})
    write_json(
        data / "manifest.json",
        {
            "format": FORMAT,
            "cameras": list(CAMERAS),
            "variants": 4,
            "side": SIDE,
            "quality": QUALITY,
            "tasks": tasks,
            "frames": len(tasks),
            "smoke": False,
            "seed": 42,
        },
    )
    return Machine(
        init=init,
        raw=tmp_path,
        data=data,
        output_root=tmp_path / "runs",
        cache_root=tmp_path / "cache",
        openpi_data_home=tmp_path,
        libero_home=tmp_path,
        libero_plus=tmp_path,
        gpus=8,
        env={},
    )


def test_g1_has_no_teacher_calibration_is_separate_and_only_g2_sets_weight(machine):
    folder, spec, command = plan(machine, "calibrate", 42, 2)
    assert spec["arm"] == "G2"
    assert spec["updates"] == 0
    assert spec["steps"] == 50
    assert command[command.index("--nproc-per-node") + 1] == "8"
    assert Path(command[-1]) == folder / "run.json"
    assert not folder.exists()
    for job, steps in (("G1", 10000), ("G1b", 12000)):
        _, fm, _ = plan(machine, job, 42, 0)
        assert fm["calibration"] is None
        assert fm["updates"] == steps
    with pytest.raises(FileNotFoundError):
        plan(machine, "G3", 42, 0)
    folder.mkdir(parents=True)
    expected = result(spec["identity"], 0.2, 0.5)
    write_json(machine.calibration, expected)
    for arm in (Arm.DIRECT_VEL, Arm.SAME_VIEW):
        for seed in (42, 43, 44):
            path, job, _ = plan(machine, arm, seed, 0)
            assert path == machine.run(arm, seed)
            assert job["calibration"] == expected
            assert job["calibration"]["weight"] == 0.4
            assert job["updates"] == 10_000


@pytest.mark.parametrize("field", ["arm", "steps", "weight", "scope", "seed"])
def test_calibration_must_be_unmodified_g2(machine, field):
    record = result(identity(machine), 1.0, 2.0)
    record[field] = "invalid"
    machine.calibration.parent.mkdir(parents=True)
    write_json(machine.calibration, record)
    with pytest.raises(ValueError, match="G2"):
        plan(machine, "G3", 42, 2)


def test_different_initial_bytes_are_never_silently_used(machine):
    machine.calibration.parent.mkdir(parents=True)
    write_json(machine.calibration, result(identity(machine), 1.0, 2.0))
    (machine.init / "model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="protocol"):
        plan(machine, "G2", 42, 2)


def test_partial_or_smoke_cache_cannot_be_used_for_training(machine):
    path = machine.data / "manifest.json"
    record = json.loads(path.read_text())
    record["smoke"] = True
    write_json(path, record)
    with pytest.raises(ValueError, match="40 audited"):
        plan(machine, "G1", 42, 2)


def test_stage2_obeys_the_matching_ema_decision(machine):
    _, first, _ = plan(machine, "G1", 42, 0)
    check_stage(machine, first)
    machine.calibration.parent.mkdir(parents=True)
    write_json(machine.calibration, result(first["identity"], 1.0, 2.0))
    gate = machine.output_root / "report/gate.json"
    gate.parent.mkdir()
    for group, seed in (("G1b", 42), ("G1", 43), ("G2", 44), ("G3", 43)):
        _, spec, _ = plan(machine, group, seed, 0)
        record = {"passed": True, "weight": 0.5, "identity": spec["identity"]}
        for change in ({"passed": False}, {"identity": {}}):
            write_json(gate, {**record, **change})
            with pytest.raises(ValueError, match="stage 2"):
                check_stage(machine, spec)
        write_json(gate, record)
        check_stage(machine, spec)
    write_json(gate, {**record, "weight": 2})
    with pytest.raises(ValueError, match="weight"):
        check_stage(machine, spec)


def test_initial_policy_cannot_be_replaced_with_an_output(machine):
    from aefd.eval.matrix import jobs

    assert len(list(jobs(machine, "G0", 42))) == 1
    with pytest.raises(ValueError, match="only once"):
        list(jobs(machine, "G0", 43))
    write_json(machine.init / "aefd.json", {"input_contract": INPUT_CONTRACT, "arm": "G2"})
    with pytest.raises(ValueError, match="initial policy"):
        list(jobs(machine, "G0", 42))
    with pytest.raises(ValueError, match="initial policy"):
        plan(machine, "G1", 42, 2)


def test_small_node_stops_before_launch_but_can_inspect_the_plan(machine, monkeypatch):
    import torch

    from aefd import launch

    monkeypatch.setattr(Machine, "read", lambda _: machine)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    launch.main(["calibrate", "--dry-run"])
    with pytest.raises(RuntimeError, match="8 GPUs, only 2"):
        launch.main(["calibrate"])
    assert not machine.output_root.exists()
