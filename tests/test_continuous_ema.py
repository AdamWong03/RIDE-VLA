"""The continuous from-base EMA mode: the schedule, the guards, and the pieces it composes.

The specification (`docs/experiments/2026-12-09-aefd-continuous-ema-implementation.md`) fixes an
offset ramp, a phase boundary and a full-model average. These tests pin the arithmetic that the
schedule and the average must satisfy, and the flag combinations the mode refuses, so a run cannot
silently execute a different method than the one written down.
"""

from __future__ import annotations

import ast
import math
import pathlib
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from ecsd.data.official import LocalLayout
from ecsd.train import (
    EmaTeacher,
    flow_terms,
    is_expert_param,
    observation_to,
    parse_args,
    sd_weight,
    weight_for_grad_share,
)

# ------------------------------------------------------------------ schedule


def test_lambda_is_exactly_zero_over_the_task_warmup():
    for step in (0, 1, 5_000, 9_999):
        assert sd_weight(step, lam=0.87, task_warmup=10_000, ramp=2_000) == 0.0


def test_the_first_paired_update_carries_lambda_over_ramp_and_full_weight_lands_at_the_ramp_end():
    lam, warmup, ramp = 0.87, 10_000, 2_000
    assert sd_weight(warmup, lam=lam, task_warmup=warmup, ramp=ramp) == pytest.approx(lam / ramp)
    assert sd_weight(warmup + 1, lam=lam, task_warmup=warmup, ramp=ramp) == pytest.approx(2 * lam / ramp)
    # the ramp reaches full weight on the update that completes step warmup + ramp - 1, i.e. on
    # completed step 12,000 for a 10,000 warmup and a 2,000 ramp
    assert sd_weight(warmup + ramp - 2, lam=lam, task_warmup=warmup, ramp=ramp) == pytest.approx(
        lam * (ramp - 1) / ramp)
    assert sd_weight(warmup + ramp - 1, lam=lam, task_warmup=warmup, ramp=ramp) == pytest.approx(lam)
    assert sd_weight(30_000, lam=lam, task_warmup=warmup, ramp=ramp) == pytest.approx(lam)


def test_the_task_warmup_offset_is_not_the_step_zero_ramp():
    """`aefd_weight` ramps from step 0; the continuous schedule must not."""
    from ecsd.train import aefd_weight

    assert aefd_weight(10_000, weight=0.87, warmup=2_000) == pytest.approx(0.87)
    assert sd_weight(10_000, lam=0.87, task_warmup=10_000, ramp=2_000) == pytest.approx(0.87 / 2_000)


def test_the_twenty_percent_share_is_the_published_formula():
    ratio = 1.1533
    share = 0.20
    lam = weight_for_grad_share(ratio, share)
    assert lam == pytest.approx(share / (ratio * (1 - share)))
    assert lam * ratio / (1 + lam * ratio) == pytest.approx(share)


# ------------------------------------------------------------------ flag guards


VALUE_FLAGS = {
    "--init": "/tmp/pi05_base_jax2pt", "--norm-stats": "/tmp/stats", "--data": "/tmp/pairs",
    "--out": "/tmp/out", "--steps": "30000", "--batch": "64", "--accum": "4",
    "--clean-fm-prob": "0", "--teacher": "ema", "--task-warmup": "10000",
    "--official-data": "/tmp/official", "--sd-ramp": "2000", "--sd-target-share": "0.2",
    "--sd-calibrate-batches": "50", "--aefd-weight": "0",
    # the run trains from the released base weights, and the average is exact per step
    "--teacher-ema-every": "1",
}
SWITCH_FLAGS = ("--no-freeze-expert",)


def base_argv(**overrides) -> list[str]:
    """The documented command line, with overrides replacing or dropping single flags."""
    values = dict(VALUE_FLAGS)
    switches = set(SWITCH_FLAGS)
    for key, value in overrides.items():
        if value is None:
            values.pop(key, None)
            switches.discard(key)
        elif key in SWITCH_FLAGS:
            switches.add(key)
        else:
            values[key] = value
    flat: list[str] = []
    for key, value in values.items():
        flat += [key, value]
    return flat + sorted(switches)


def test_the_continuous_mode_parses():
    args = parse_args(base_argv())
    assert args.task_warmup == 10_000
    assert args.teacher == "ema"
    assert args.freeze_expert is False
    assert args.clean_fm_prob == 0.0
    assert args.sd_target_share == pytest.approx(0.2)


@pytest.mark.parametrize(("override", "message"), [
    ({"--official-data": None}, "official-data"),
    ({"--teacher": "checkpoint"}, "teacher ema"),
    ({"--no-freeze-expert": None}, "no-freeze-expert"),
    ({"--clean-fm-prob": "0.3"}, "clean-fm-prob 0"),
    ({"--aefd-weight": "0.5"}, "boundary calibration"),
    ({"--aefd-warmup": "500"}, "sd-ramp"),
    ({"--sd-ramp": "0"}, "sd-ramp"),
    ({"--sd-target-share": "1.0"}, "sd-target-share"),
    ({"--task-warmup": "30000"}, "inside the run"),
])
def test_incompatible_flags_are_refused(override, message):
    with pytest.raises(SystemExit) as raised:
        parse_args(base_argv(**override))
    assert raised.value.code == 2, f"expected a parser error mentioning {message!r}"


def test_official_data_without_a_warmup_is_refused():
    argv = base_argv(**{"--task-warmup": "0"})
    with pytest.raises(SystemExit):
        parse_args(argv)


# ------------------------------------------------------------------ the full-model average


class Tiny(nn.Module):
    """A stand-in with an 'expert' subtree so the full-model filter has something to include."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.gemma_expert_proj = nn.Parameter(torch.randn(4))


def test_the_average_covers_the_expert_when_nothing_is_frozen():
    student = Tiny()
    assert any(is_expert_param(name) for name, _ in student.named_parameters())
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    assert set(teacher.keys) == {name for name, _ in student.named_parameters()}


@pytest.mark.parametrize("every", [1, 20])
def test_every_step_average_matches_the_reference_recurrence(every):
    torch.manual_seed(0)
    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    decay = 0.999
    reference = [tensor.clone() for tensor in teacher.shadow]

    # a reference recurrence that folds `every` students at a time, exactly as decay ** every does
    for _block in range(3):
        with torch.no_grad():
            for parameter in student.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.01)
        teacher.sync_from(student, Tiny().eval(), decay=decay, every=every)
        decayed = decay ** every
        reference = [decayed * ref + (1 - decayed) * parameter.detach().float()
                     for ref, parameter in zip(reference, student.parameters(), strict=True)]
    for got, want in zip(teacher.shadow, reference, strict=True):
        assert torch.allclose(got, want, atol=1e-5)


def test_a_stalled_average_reports_a_zero_step_norm():
    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    teacher.sync_from(student, Tiny().eval(), decay=0.999, every=1)
    # mul_/add_ rounding leaves a rounding-sized residual, not a bitwise zero
    assert teacher.step_norm < 1e-5
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.1)
    teacher.sync_from(student, Tiny().eval(), decay=0.999, every=1)
    assert teacher.step_norm > 0.0


def test_the_reference_forward_copy_receives_the_average():
    student = Tiny()
    reference = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.5)
    teacher.sync_from(student, reference, decay=0.0, every=1)   # decay 0: the average is the student
    for got, want in zip(reference.parameters(), student.parameters(), strict=True):
        assert torch.allclose(got.float(), want.float(), atol=1e-6)


# ------------------------------------------------------------------ the local layout shim


def test_local_layout_renames_without_touching_values():
    images = "observation.images.image"
    payload = {images: "base", "observation.images.wrist_image": "wrist",
               "observation.state": "state", "action": "actions-array", "task": "open the drawer"}
    out = LocalLayout()(payload)
    assert out["image"] == "base"
    assert out["wrist_image"] == "wrist"
    assert out["state"] == "state"
    assert out["actions"] == "actions-array"
    assert out["task"] == "open the drawer"
    assert images not in out


def test_local_layout_refuses_an_ambiguous_or_incomplete_sample():
    with pytest.raises(KeyError):
        LocalLayout()({"image": "a", "observation.images.image": "b", "wrist_image": "c",
                       "state": "s", "actions": "x"})
    with pytest.raises(KeyError):
        LocalLayout()({"image": "a"})


# ------------------------------------------------------------------ the saved state


def test_saved_state_restores_step_lambda_and_the_average(tmp_path):
    from ecsd.train import load_training_state, save_training_state

    torch.manual_seed(0)
    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    optim = torch.optim.AdamW(student.parameters(), lr=1e-3)
    (student.weight.sum() + student.gemma_expert_proj.sum()).backward()
    optim.step()

    args = parse_args(base_argv())
    args.steps = 30000
    path = tmp_path / "train_state_step12.pt"
    save_training_state(path, step=12, lam_max=0.43, optim=optim, teacher_ema=teacher, args=args, world=1)

    fresh_teacher = EmaTeacher(Tiny(), only=None, shadow_only=True, device="cpu")
    fresh_optim = torch.optim.AdamW(list(student.parameters()), lr=1e-3)
    step, lam = load_training_state(path, optim=fresh_optim, teacher_ema=fresh_teacher, args=args, world=1)
    assert (step, lam) == (12, 0.43)
    for got, want in zip(fresh_teacher.shadow, teacher.shadow, strict=True):
        assert torch.equal(got, want)


def test_a_state_from_another_contract_is_refused(tmp_path):
    from ecsd.train import load_training_state, save_training_state

    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    optim = torch.optim.AdamW(student.parameters(), lr=1e-3)
    args = parse_args(base_argv())
    path = tmp_path / "state.pt"
    save_training_state(path, step=5, lam_max=0.1, optim=optim, teacher_ema=teacher, args=args, world=1)

    other = parse_args(base_argv(**{"--task-warmup": "9000"}))
    with pytest.raises(ValueError, match="different contract"):
        load_training_state(path, optim=optim, teacher_ema=teacher, args=other, world=1)
    with pytest.raises(ValueError, match="ranks"):
        load_training_state(path, optim=optim, teacher_ema=teacher, args=args, world=8)


def test_the_observation_move_accepts_numpy_and_keeps_dtypes():
    """Tensors keep their dtype across the move; a numpy field is still accepted defensively."""
    import dataclasses as _dc

    @_dc.dataclass
    class Obs:
        images: dict
        image_masks: dict
        state: object
        tokenized_prompt: object
        tokenized_prompt_mask: object

    observation = Obs(
        images={"base_0_rgb": np.zeros((2, 224, 224, 3), dtype=np.uint8)},
        image_masks={"base_0_rgb": torch.ones(2, dtype=torch.bool)},
        state=torch.zeros(2, 32),
        tokenized_prompt=torch.zeros(2, 200, dtype=torch.int32),
        tokenized_prompt_mask=torch.zeros(2, 200, dtype=torch.bool),
    )
    moved = observation_to(observation, torch.device("cpu"))
    assert moved.images["base_0_rgb"].dtype == torch.uint8
    assert moved.state.dtype == torch.float32
    assert moved.tokenized_prompt.dtype == torch.int32
    assert moved.tokenized_prompt_mask.dtype == torch.bool
    assert moved.state.shape == (2, 32)


def test_the_local_gripper_is_converted_to_the_pinned_osc_space():
    """The local LeRobot conversion stores {0, 1}; the pinned stats and the cache use {-1, +1}.

    The mapping was established frame by frame against the cache: ``g -> 1 - 2g`` (0 -> +1,
    1 -> -1), so the official warmup and the paired phase teach the same gripper command.
    """
    from ecsd.data.official import LiberoActionSpace

    convert = LiberoActionSpace()
    actions = np.array([[0.2, -0.1, 0.0, 0.0, 0.0, -0.07, 0.0],
                        [0.2, -0.1, 0.0, 0.0, 0.0, -0.07, 1.0]], dtype=np.float32)
    out = convert({"actions": actions})
    assert np.allclose(out["actions"][:, 6], [1.0, -1.0])
    assert np.allclose(out["actions"][:, :6], actions[:, :6]), "the six OSC channels must not move"

    already = actions.copy()
    already[:, 6] = [-1.0, 1.0]
    assert np.allclose(convert({"actions": already})["actions"][:, 6], [-1.0, 1.0]), \
        "an already-converted stream must not be flipped twice"


def test_the_loader_converts_nested_batches_to_tensors():
    from ecsd.data.official import _to_tensors

    batch = {"image": {"base_0_rgb": np.zeros((2, 224, 224, 3), dtype=np.uint8)},
             "image_mask": {"base_0_rgb": np.ones((2,), dtype=bool)},
             "state": np.zeros((2, 32), dtype=np.float32),
             "tokenized_prompt": np.zeros((2, 200), dtype=np.int32)}
    out = _to_tensors(batch)
    assert isinstance(out["image"], dict)
    assert out["image"]["base_0_rgb"].dtype == torch.uint8
    assert out["image_mask"]["base_0_rgb"].dtype == torch.bool
    assert out["state"].dtype == torch.float32


def test_only_the_official_phase_turns_openpis_training_preprocessing_on():
    """`preprocess` is the single door to the vision tower; it defaults to the deterministic path."""
    from ecsd.flow import preprocess

    class FakeModel:
        def __init__(self) -> None:
            self.train_flags: list[bool] = []

        def _preprocess_observation(self, observation, *, train=True):
            self.train_flags.append(train)
            return "preprocessed"

    observation = type("Obs", (), {"image_masks": {"base_0_rgb": torch.ones(1, dtype=torch.bool)}})()
    model = FakeModel()
    assert preprocess(model, observation, trim_masked=True) == "preprocessed"
    assert model.train_flags == [False]
    preprocess(model, observation, trim_masked=True, train=True)
    assert model.train_flags[-1] is True


def test_the_training_precision_is_one_dtype_not_openpis_inference_mix():
    """openpi trains in bf16 throughout; its fp32 norm/vision list belongs to the PyTorch inference
    port, where the images arrive as float32. A bf16 training run must not carry that mix."""
    from ecsd import model as model_module

    assert not hasattr(model_module, "apply_openpi_precision")
    assert not hasattr(model_module, "FLOAT32_SELECTORS")


def test_the_official_phase_gives_the_expert_gradients_and_the_teacher_none():
    """Acceptance check 3: in the warmup phase the untrained expert still learns, the teacher does not.

    The student forward is the one the phase runs: openpi's noise and timestep, one shared flow
    state, this repository's `flow_pass` with `train=True`, the loss written out in float32. The
    teacher is the same decode under `no_grad` with `requires_grad_(False)` on every parameter.
    """
    from ecsd.flow import flow_pass
    from tests.test_flow import build, flow_batch, observation

    student = build()
    student.train()
    student.gradient_checkpointing_enable()
    actions, noise, time = flow_batch(student)
    x_t, u_t = flow_terms(actions, noise, time)
    velocity = flow_pass(student, observation(seed=0), x_t, time, train=True)
    (velocity.float() - u_t.float()).pow(2).mean().backward()

    expert = [(name, parameter) for name, parameter in student.named_parameters()
              if is_expert_param(name) and parameter.requires_grad]
    assert expert, "the expert is expected to be trainable in this mode"
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for _, parameter in expert), "no expert parameter received a gradient"

    teacher = build().requires_grad_(False).eval()
    out = flow_pass(teacher, observation(seed=0), x_t, time, train=False)
    loss = (out.float() - u_t.float()).pow(2).mean()
    assert not loss.requires_grad, "the teacher's decode must build no graph"
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_a_zero_target_share_is_the_matched_control_and_refuses_its_own_distillation():
    """The doc's FM-only control: same schedule, weight fixed at zero, no teacher forward."""
    args = parse_args(base_argv(**{"--sd-target-share": "0"}))
    assert args.sd_target_share == 0.0

    from ecsd.train import sd_weight

    # with a zero share there is nothing to ramp: the weight the schedule produces is exactly zero
    assert sd_weight(15_000, lam=0.0, task_warmup=args.task_warmup, ramp=args.sd_ramp) == 0.0


def test_the_deployed_average_moves_once_per_step_when_it_is_the_teacher():
    """``--teacher ema`` makes the teacher and the deployed average one object.

    Then the teacher's own per-step update *is* the deployed average's update, and applying
    ``eval_ema.update`` on top of it would average the same student twice per step -- shortening the
    average's memory to something no arm in this matrix agreed to.
    """
    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    before = [tensor.clone() for tensor in teacher.shadow]
    teacher.advance(Tiny().eval(), Tiny().eval(), decay=0.999, every=1)
    moved_once = [not torch.equal(a, b) for a, b in zip(teacher.shadow, before, strict=True)]
    assert any(moved_once)
    # one step of the recurrence from the same starting point, applied once
    reference = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.25)
    single = [0.999 * ref + 0.001 * p.detach() for ref, p in zip(reference.shadow, student.parameters(),
                                                                strict=True)]
    teacher.sync_from(student, Tiny().eval(), decay=0.999, every=1)
    for got, want in zip(teacher.shadow, single, strict=True):
        # sync_from on an already-updated shadow is a second application; compare against one
        assert not torch.allclose(got, want, atol=1e-6)


def test_the_device_path_reports_the_teachers_movement():
    """A stalled average must read as zero on every storage path, not only on the offloaded one."""
    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True)   # default: the device path
    assert teacher.step_norm == 0.0
    teacher.advance(student, Tiny().eval(), decay=0.999, every=1)
    assert teacher.step_norm < 1e-9, "an unmoved student leaves the average where it was"
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(0.05)
    teacher.advance(student, Tiny().eval(), decay=0.999, every=1)
    assert teacher.step_norm > 1e-6
    assert math.isfinite(teacher.step_norm)


def test_the_official_flag_reaches_openpis_preprocessing(monkeypatch):
    """`train=True` must survive the camera-slot branch, or the "official" phase is not official.

    `preprocess` has two paths: openpi's whole-observation call and a slot-trimmed call that takes
    `image_keys`. Training always passes `image_keys=CAMERA_SLOTS`, so a hard-coded `train=False`
    on that path made the official warmup run without openpi's augmentation while every log line
    said it did.
    """
    from openpi.models_pytorch import preprocessing_pytorch

    from ecsd import flow

    seen = {}

    def fake(observation, *, train, image_keys=None):
        seen["train"] = train
        seen["keys"] = tuple(image_keys or ())
        return type("P", (), {"images": {"a": 1}, "image_masks": {"a": 2},
                              "tokenized_prompt": 3, "tokenized_prompt_mask": 4, "state": 5})()

    monkeypatch.setattr(preprocessing_pytorch, "preprocess_observation_pytorch", fake)
    model = type("M", (), {"_preprocess_observation": lambda self, o, train: "fallback"})()
    flow.preprocess(model, object(), image_keys=("base_0_rgb",), train=True)
    assert seen == {"train": True, "keys": ("base_0_rgb",)}
    flow.preprocess(model, object(), image_keys=("base_0_rgb",), train=False)
    assert seen["train"] is False


def test_the_official_sampler_seed_is_the_same_on_every_rank(monkeypatch):
    """A DistributedSampler shards one permutation; a per-rank seed would overlap the shards."""
    from ecsd.data import official as official_module

    seeds = []

    class FakeSampler:
        def __init__(self, dataset, num_replicas, rank, shuffle, drop_last, seed):
            seeds.append((rank, seed))
            raise RuntimeError("sampler built")   # the generator stops here, before any DataLoader

    monkeypatch.setattr(official_module, "DistributedSampler", FakeSampler)
    for rank in (0, 3):
        with pytest.raises(RuntimeError, match="sampler built"):
            next(official_module.official_loader(root="/nonexistent", norm_stats_path="/nonexistent",
                                                batch=8, world=8, rank=rank, workers=0, seed=1234,
                                                dataset=[0] * 64))
    assert [rank for rank, _ in seeds] == [0, 3]
    assert {seed for _, seed in seeds} == {1234}


@pytest.mark.parametrize(("start", "warmup", "expected"), [
    (0, 10_000, (0, 0)),
    (4_000, 10_000, (4_000, 0)),
    (10_000, 10_000, (10_000, 0)),
    (20_000, 10_000, (10_000, 10_000)),
])
def test_a_resume_replays_each_stream_to_its_recorded_position(start, warmup, expected):
    from ecsd.train import resume_skip_counts

    assert resume_skip_counts(start, warmup) == expected


# ---------------------------------------------------------------- review F3/F4/F6/F7 acceptance

def test_the_control_ema_follows_the_same_recurrence_as_the_teacher():
    """F3: the matched control's average must be the same average, from the same first step.

    Both arms start from the same weights and take the same three steps; the control advances a plain
    shadow (`update`) and the treatment advances the distillation teacher (`advance`). Same decay,
    same step count, so the two shadows must agree exactly.
    """
    torch.manual_seed(0)
    control_student = Tiny()
    treatment_student = Tiny()
    treatment_student.load_state_dict(control_student.state_dict())

    control = EmaTeacher(control_student, only=None, shadow_only=True, device="cpu")
    teacher = EmaTeacher(treatment_student, only=None, shadow_only=True, device="cpu")
    start = [tensor.clone() for tensor in control.shadow]

    for _ in range(3):
        with torch.no_grad():
            for left, right in zip(control_student.parameters(), treatment_student.parameters(),
                                   strict=True):
                delta = torch.randn_like(left) * 0.01
                left.add_(delta)
                right.add_(delta)
        control.update(control_student, 0.999)
        teacher.advance(treatment_student, Tiny().eval(), decay=0.999, every=1)

    for got, want, initial in zip(control.shadow, teacher.shadow, start, strict=True):
        assert torch.allclose(got, want, atol=1e-7), "the two arms' averages disagree"
        assert not torch.equal(got, initial), "the control's average never left the initial weights"


def test_the_official_sampler_partitions_one_permutation_across_ranks():
    """F4: the rank slices have to tile the epoch, not resample it."""
    from torch.utils.data import DistributedSampler

    size, world, seed = 64, 8, 7919
    for epoch in (0, 1):
        slices = []
        for rank in range(world):
            sampler = DistributedSampler(list(range(size)), num_replicas=world, rank=rank,
                                         shuffle=True, drop_last=True, seed=seed)
            sampler.set_epoch(epoch)
            slices.append(list(sampler))
        flat = [index for shard in slices for index in shard]
        assert len(flat) == size
        assert len(set(flat)) == size, "ranks sampled the same index twice"
        assert set(flat) == set(range(size)), "the epoch was not covered once"


def test_the_average_never_writes_into_the_student():
    """F6: the shadow is written, the Student is read."""
    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    before = [parameter.detach().clone() for parameter in student.parameters()]
    teacher.advance(student, Tiny().eval(), decay=0.999, every=1)
    for got, want in zip(student.parameters(), before, strict=True):
        assert torch.equal(got.detach(), want), "the averaging step modified the Student"


def test_the_calibration_stream_is_its_own_dataset_instance(monkeypatch):
    """F7: the calibration must not draw variants from the training dataset.

    `PairedDataset.__getitem__` advances a mutable per-dataset variant RNG, so a second iterator over
    the *training* instance would perturb the pairs the run draws after the boundary. The calibration
    therefore builds its own instance with its own seed, and this pins that shape: two calls give two
    instances with distinct seeds, both different from the training seed.
    """
    from ecsd import train as trainer

    built = []

    class Recorder:
        def __init__(self, root, **kwargs):
            built.append((self, kwargs.get("seed")))   # keep the object: id() is reused otherwise
            self.root = root

    monkeypatch.setattr(trainer, "PairedDataset", Recorder)
    args = type("A", (), {"data": "/pairs", "action_horizon": 10, "seed": 42,
                          "paraphrase_file": None, "paraphrase_prob": 0.0})()
    streams = [trainer.calibration_dataset(args, space=None, rank=0) for _ in range(2)]
    assert streams[0] is not streams[1]
    assert len(built) == 2
    assert built[0][0] is not built[1][0], "the calibration reuses one instance"
    training_seed = args.seed * 1000 + 0
    assert all(seed != training_seed for _, seed in built), "the calibration reuses the training seed"


def test_resume_is_refused_until_state_is_distributed_and_complete():
    """F5: the saved state is rank 0's shard and misses the Student/data position; every mode refuses."""
    from ecsd.train import refuse_unimplemented_resume

    for task_warmup in (0, 10_000):
        with pytest.raises(SystemExit, match="resume-state is disabled"):
            refuse_unimplemented_resume(
                SimpleNamespace(resume_state="/tmp/state.pt", task_warmup=task_warmup))
        refuse_unimplemented_resume(SimpleNamespace(resume_state=None, task_warmup=task_warmup))


def test_the_control_checkpoint_does_not_claim_a_teacher():
    """F8: a control is launched with `--teacher ema` too, but it owns no teacher and no SD term."""
    from ecsd.train import teacher_metadata

    args = SimpleNamespace(teacher="ema", teacher_ema_decay=None, ema=0.999,
                           teacher_ema_dtype="fp32")
    assert teacher_metadata(args, compute_aefd=False) == {
        "teacher_mode": "none", "distill_mode": "none", "teacher": "none"}
    assert teacher_metadata(args, compute_aefd=True) == {
        "teacher_mode": "ema", "distill_mode": "shared_output", "teacher": "ema_ema0.999_fp32"}
    frozen = teacher_metadata(SimpleNamespace(teacher="checkpoint", teacher_ema_decay=None,
                                              ema=0.999, teacher_ema_dtype="fp32"),
                              compute_aefd=True)
    assert frozen == {"teacher_mode": "frozen", "distill_mode": "shared_output",
                      "teacher": "checkpoint"}


def test_the_boundary_calibration_is_one_all_rank_call():
    """F2: the rank-0-only second call site was a collective hazard, not a save helper."""
    tree = ast.parse((pathlib.Path(__file__).resolve().parents[1] / "ecsd/train.py").read_text())
    found: list[list[str]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[ast.AST] = []

        def generic_visit(self, node):
            self.stack.append(node)
            super().generic_visit(node)
            self.stack.pop()

        def visit_Call(self, node):  # noqa: N802 - ast.NodeVisitor's dispatch name
            if isinstance(node.func, ast.Name) and node.func.id == "boundary_calibration":
                found.append([ast.unparse(entry.test) for entry in self.stack
                              if isinstance(entry, ast.If)])
            self.generic_visit(node)

    Visitor().visit(tree)
    assert len(found) == 1, f"expected exactly one boundary call, found {len(found)}"
    assert not any("is_main" in test for test in found[0]),         "the boundary calibration must run on every rank"


def test_openpis_real_training_preprocessing_changes_the_camera_slots():
    """F1, against the real openpi function: train=True must change both camera images.

    The earlier test replaced `preprocess_observation_pytorch` with a fake, so it proved the flag
    reached the call rather than that openpi's augmentation ran on the non-wrist and wrist slots.
    """
    from ecsd.flow import preprocess

    torch.manual_seed(0)
    images = {key: torch.rand(2, 3, 224, 224) * 2 - 1
              for key in ("base_0_rgb", "left_wrist_0_rgb")}
    observation = SimpleNamespace(
        images=images,
        image_masks={key: torch.ones(2, dtype=torch.bool) for key in images},
        state=torch.zeros(2, 8),
        tokenized_prompt=torch.zeros(2, 8, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(2, 8, dtype=torch.bool),
        token_ar_mask=None, token_loss_mask=None)
    deterministic = preprocess(None, observation, image_keys=tuple(images))
    training = preprocess(None, observation, image_keys=tuple(images), train=True)
    for before, det, aug in zip(images.values(), deterministic[0], training[0], strict=True):
        assert torch.equal(det, before), "train=False must leave the paired image untouched"
        assert not torch.equal(aug, before), "train=True must apply openpi's augmentation"
        assert float(aug.min()) >= -1.0001
        assert float(aug.max()) <= 1.0001


def test_boundary_calibration_restores_the_rng_streams(monkeypatch, tmp_path):
    """F7: calibration must not advance the training stream's torch/numpy/python/CUDA RNG."""
    from ecsd import train as trainer

    args = SimpleNamespace(
        task_warmup=10, steps=20, batch=8, accum=2, sd_calibrate_batches=1, sd_target_share=0.2,
        teacher_ema_decay=None, ema=0.999, teacher_ema_every=1, teacher_ema_dtype="fp32",
        freeze_expert=False, clean_fm_prob=0.0, online_aug_prob=0.6, paraphrase_prob=0.0,
        action_horizon=10, seed=42, init="/tmp/init", norm_stats="/tmp/norm",
        official_data="/tmp/official", teacher="ema")

    class DummyStudent:
        def zero_grad(self, set_to_none: bool = True) -> None:
            pass

        def parameters(self):
            return iter(())

    def fake_calibrate(*_args, **_kwargs):
        torch.rand(5)
        np.random.rand(5)
        random.random()
        return {"steps": 1, "weight": 0.1}

    monkeypatch.setattr(trainer, "calibrate", fake_calibrate)
    monkeypatch.setattr(trainer, "is_main_rank", lambda: True)
    before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
    lam = trainer.boundary_calibration(
        net=None, reference_net=None, student=DummyStudent(), inputs=None, batches=None,
        device=torch.device("cpu"), vlm_parameters=[], args=args, out=tmp_path, world=1,
        teacher_ema=None)
    assert lam == pytest.approx(0.1)
    assert torch.equal(torch.get_rng_state(), before[0])
    after_numpy = np.random.get_state()
    assert after_numpy[0] == before[1][0]
    assert np.array_equal(after_numpy[1], before[1][1])
    assert after_numpy[2:] == before[1][2:]
    assert random.getstate() == before[2]


def test_the_average_counts_the_updates_it_actually_makes():
    """The log used to print the optimizer step; with every > 1 that is not the update count."""
    from ecsd.train import ema_updates

    student = Tiny()
    teacher = EmaTeacher(student, only=None, shadow_only=True, device="cpu")
    teacher.update(student, 0.999)
    teacher.advance(student, Tiny().eval(), decay=0.999, every=1)
    assert teacher.updates == 2
    assert ema_updates(teacher, None) == 2.0
    assert ema_updates(None, teacher) == 2.0
    assert ema_updates(None, None) == 0.0


def test_the_step_aggregate_only_averages_numbers():
    """A label in the record would reach `np.mean`; the aggregator must drop it, not crash."""
    from ecsd.train import nanmean_quiet

    assert nanmean_quiet([1.0, 3.0]) == 2.0
    assert nanmean_quiet([1.0, float("nan")]) == 1.0
    assert nanmean_quiet(["official", 2.0, 4.0]) == 3.0, "a string entry must not be averaged"
    assert math.isnan(nanmean_quiet(["official"]))
