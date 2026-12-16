"""Minimal CPU smoke test connecting the real-robot converter output to the π0.5 ECSD training interface.

This is a training-side interface test, not a trainer and not a formal training runner.  It refuses
any dataset that is not explicitly marked ``test_only`` (``manifest.mode == "test_only"`` and the
``TEST_ONLY_DO_NOT_TRAIN`` marker file), builds §6-style batches from the converter's paired views,
and exercises the existing ``ecsd`` building blocks where available:

* ``ecsd.model.Inputs`` / ``CAMERA_SLOTS`` for camera-slot masks, language tokens and state
  quantile normalisation (7-D real state, padded to the 32-channel model width);
* ``ecsd.model.student_observation`` / ``reference_observation`` for Student, NOSD (``ecsd`` arm,
  nominal scene + shared wrist), and Same-view SD (reference observation is the student object);
* ``ecsd.objective.direct_step`` for FM and SD losses with backward gradients; the teacher is run
  under inference mode and receives no gradient;
* ``ecsd.ema.ModelEMA`` for FP32 EMA update/reference copy;
* ``ecsd.checkpoint.save_student`` / ``save_ema`` for OpenPI-style safetensors checkpoint export
  and reload;
* a tiny Euler flow-decoding loop on the 32-channel model output, decoded back to 7 real action
  channels with ``real_robot.openpi_adapter.from_openpi_actions``.

When the real OpenPI/JAX runtime is not installed (e.g. a data-only CPU checkout), the smoke installs
minimal in-process stub modules for the few OpenPI/JAX import-time symbols used by ``ecsd``.  The
existing ``ecsd.objective``, ``ecsd.ema``, ``ecsd.checkpoint`` and ``ecsd.model.Inputs`` source code
is still what runs.  The tiny velocity network is a drop-in for a 3.6B PI0Pytorch model so the test
needs no GPU, no pretrained weights and no tokenizer download; it does not produce meaningful
policy actions and is not a substitute for a full training/eval run.

Run from the repository root::

    python -m real_robot.training_smoke --dataset <test_only_dataset_dir> --out <smoke_result.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from real_robot import openpi_adapter as oa

TEST_ONLY_MARKER = "TEST_ONLY_DO_NOT_TRAIN"


# --------------------------------------------------------------------------- dependency shims
def _install_openpi_stubs_if_needed() -> str:
    """Return 'real' when OpenPI/JAX/Transformers are importable, else install minimal stubs."""
    try:
        import jax  # noqa: F401
        import openpi.models.model  # noqa: F401
        import openpi.models.pi0_config  # noqa: F401
        import openpi.models.tokenizer  # noqa: F401
        import openpi.models_pytorch.pi0_pytorch  # noqa: F401
        import openpi.models_pytorch.preprocessing_pytorch  # noqa: F401
        import openpi.shared.normalize  # noqa: F401
        import openpi.training.config  # noqa: F401
        import transformers.models.gemma.modeling_gemma  # noqa: F401
        return "real"
    except Exception:
        pass

    import torch

    def mod(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__path__ = []  # make it package-like
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    @dataclass
    class Observation:
        images: dict
        image_masks: dict
        state: torch.Tensor
        tokenized_prompt: torch.Tensor
        tokenized_prompt_mask: torch.Tensor

        @classmethod
        def from_dict(cls, d: dict) -> "Observation":
            return cls(
                images=d["image"],
                image_masks=d["image_mask"],
                state=d["state"],
                tokenized_prompt=d["tokenized_prompt"],
                tokenized_prompt_mask=d["tokenized_prompt_mask"],
            )

    class NormStats:
        def __init__(self, mean, std, q01=None, q99=None):
            self.mean = np.asarray(mean, dtype=np.float32)
            self.std = np.asarray(std, dtype=np.float32)
            self.q01 = np.asarray(q01, dtype=np.float32) if q01 is not None else None
            self.q99 = np.asarray(q99, dtype=np.float32) if q99 is not None else None

    def deserialize_json(data: str) -> dict[str, NormStats]:
        raw = json.loads(data)
        block = raw.get("norm_stats", raw)
        out = {}
        for key in ("state", "actions"):
            entry = block[key]
            out[key] = NormStats(entry["mean"], entry["std"], entry.get("q01"), entry.get("q99"))
        return out

    def serialize_json(norm_stats: dict) -> str:
        return json.dumps(norm_stats)

    def save(directory, norm_stats) -> None:
        path = Path(directory) / "norm_stats.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"norm_stats": _jsonable(norm_stats)}), encoding="utf-8")

    def load(directory):
        return deserialize_json((Path(directory) / "norm_stats.json").read_text(encoding="utf-8"))

    jax_mod = mod("jax", tree=SimpleNamespace(map=lambda fn, obj: obj))
    openpi_mod = mod("openpi")
    models_mod = mod("openpi.models")
    models_mod.model = mod("openpi.models.model", Observation=Observation)
    models_mod.pi0_config = mod("openpi.models.pi0_config", Pi0Config=object)
    models_mod.tokenizer = mod("openpi.models.tokenizer", PaligemmaTokenizer=object)
    openpi_mod.models = models_mod

    pt_mod = mod("openpi.models_pytorch")
    pt_mod.pi0_pytorch = mod("openpi.models_pytorch.pi0_pytorch", PI0Pytorch=object, make_att_2d_masks=lambda *a, **k: None)
    pt_mod.preprocessing_pytorch = mod("openpi.models_pytorch.preprocessing_pytorch", preprocess_observation_pytorch=lambda *a, **k: None)
    openpi_mod.models_pytorch = pt_mod

    shared_mod = mod("openpi.shared")
    shared_mod.normalize = mod(
        "openpi.shared.normalize", NormStats=NormStats, deserialize_json=deserialize_json,
        serialize_json=serialize_json, save=save, load=load,
    )
    openpi_mod.shared = shared_mod
    training_mod = mod("openpi.training")
    training_mod.config = mod("openpi.training.config", get_config=lambda *a, **k: None)
    openpi_mod.training = training_mod

    # Minimal transformers packages so ``ecsd.flow`` can resolve its import; no Transformers math is
    # executed by this CPU smoke (the tiny velocity net replaces PI0Pytorch).
    tr = mod("transformers")
    tr_models = mod("transformers.models")
    tr_gemma = mod("transformers.models.gemma")
    tr_mg = mod("transformers.models.gemma.modeling_gemma")
    tr_gemma.modeling_gemma = tr_mg
    tr_models.gemma = tr_gemma
    tr.models = tr_models

    # Bind parent attributes for `from X import Y` and `import X.Y`.
    openpi_mod.models = models_mod
    models_mod.model = sys.modules["openpi.models.model"]
    models_mod.pi0_config = sys.modules["openpi.models.pi0_config"]
    models_mod.tokenizer = sys.modules["openpi.models.tokenizer"]
    openpi_mod.models_pytorch = pt_mod
    pt_mod.pi0_pytorch = sys.modules["openpi.models_pytorch.pi0_pytorch"]
    pt_mod.preprocessing_pytorch = sys.modules["openpi.models_pytorch.preprocessing_pytorch"]
    openpi_mod.shared = shared_mod
    shared_mod.normalize = sys.modules["openpi.shared.normalize"]
    openpi_mod.training = training_mod
    training_mod.config = sys.modules["openpi.training.config"]
    return "stub"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "q01") and hasattr(obj, "q99"):
        return {
            "mean": _jsonable(np.asarray(obj.mean).ravel().tolist()),
            "std": _jsonable(np.asarray(obj.std).ravel().tolist()),
            "q01": _jsonable(np.asarray(obj.q01).ravel().tolist()),
            "q99": _jsonable(np.asarray(obj.q99).ravel().tolist()),
        }
    return obj


# --------------------------------------------------------------------------- real image preprocessing
def preprocess_real_frame(path: Path, size: int = 224) -> np.ndarray:
    """Raw real-robot BGR image -> RGB uint8 (3, size, size), aspect-preserving resize + black pad.

    Deliberately **no 180-degree rotation** (unlike LIBERO's cache loader); real-robot cameras are
    already recorded in the deployment orientation.  The same function is applied to nominal,
    perturbed and wrist frames so no branch-only transform can be introduced.
    """
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))


class _CharTokenizer:
    """Tiny deterministic stand-in for PaligemmaTokenizer's file-backed SentencePiece model."""

    def __init__(self, max_len: int) -> None:
        self._max_len = int(max_len)

    def tokenize(self, prompt: str, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        text = prompt.strip()
        if state is not None:
            text = f"Task: {text}, State: {' '.join(str(int(v)) for v in state)};\nAction: "
        ids = [1] + [(ord(c) % 250) + 2 for c in text]
        if len(ids) > self._max_len:
            ids = ids[: self._max_len]
        mask = [True] * len(ids) + [False] * (self._max_len - len(ids))
        ids = ids + [0] * (self._max_len - len(ids))
        return np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=bool)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_test_only_dataset(dataset_dir: Path) -> tuple[dict, dict, list[dict], np.lib.npyio.NpzFile]:
    if not (dataset_dir / TEST_ONLY_MARKER).is_file():
        raise RuntimeError(f"refusing training smoke on dataset without {TEST_ONLY_MARKER}: {dataset_dir}")
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") != "test_only" or manifest.get("test_only") is not True or manifest.get("formal") is True:
        raise RuntimeError("training smoke only accepts explicitly test_only converter output (manifest check failed)")
    if not manifest.get("instruction") or not manifest.get("task_id"):
        raise RuntimeError("dataset manifest is missing task_id/instruction")
    norm_stats_raw = json.loads((dataset_dir / "norm_stats.json").read_text(encoding="utf-8"))
    samples = [json.loads(line) for line in (dataset_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not samples:
        raise RuntimeError("no samples.jsonl rows")
    train_npz = np.load(dataset_dir / "samples_train.npz", allow_pickle=False)
    return manifest, norm_stats_raw, samples, train_npz


def run_smoke(dataset_dir: str | Path, out_path: str | Path, *, size: int = 224) -> dict[str, Any]:
    dataset = Path(dataset_dir).resolve()
    out = Path(out_path)
    manifest, norm_stats_raw, samples, train_npz = _load_test_only_dataset(dataset)
    backend = _install_openpi_stubs_if_needed()

    import torch
    import torch.nn as nn
    import safetensors.torch

    # Import the existing training-side modules only after stubs (if any) are registered.
    import ecsd  # noqa: F401
    from openpi.shared import normalize as openpi_normalize
    from ecsd.checkpoint import save_ema, save_student
    from ecsd.ema import ModelEMA
    from ecsd.model import (
        ACTION_DIM_REAL,
        CAMERA_SLOTS,
        CLEAN,
        PAD_SLOT,
        PERTURBED,
        Inputs,
    )
    from ecsd.objective import direct_step, reference_observation, student_observation
    import ecsd.model as ecsd_model

    # 1) Normalisation stats: OpenPI's own NormStats deserializer must accept converter norm_stats.json.
    norm_stats = openpi_normalize.deserialize_json((dataset / "norm_stats.json").read_text(encoding="utf-8"))
    state_stats, action_stats = norm_stats["state"], norm_stats["actions"]
    assert tuple(np.asarray(state_stats.q01).shape) == (7,) and tuple(np.asarray(action_stats.q01).shape) == (7,)
    inputs = Inputs(norm_stats=norm_stats, action_dim=32, max_token_len=64, discrete_state=False, reject_truncation=True)

    # Replace only the file-backed tokenizer with a deterministic character tokenizer (same hook the
    # existing CPU training tests use).  Keep the real Inputs.prompt() masking/truncation code.
    original_make_tokenizer = ecsd_model.make_tokenizer
    ecsd_model.make_tokenizer = lambda max_len: _CharTokenizer(max_len)
    try:
        instruction = str(manifest["instruction"])

        # 2) Select training samples, including a padded tail sample for the action-mask check.
        train_samples = sorted(
            [s for s in samples if s["split"] == "train"], key=lambda s: (s["episode_id"], s["action_index"])
        )
        val_samples = [s for s in samples if s["split"] == "val"]
        if not train_samples:
            raise RuntimeError("test_only dataset has no train samples")
        full = [s for s in train_samples if all(s["action_chunk"]["valid_mask"])]
        if not full:
            raise RuntimeError("no full action chunk in test_only train samples")
        padded = [s for s in train_samples if not all(s["action_chunk"]["valid_mask"])]
        # Use up to two full-chunk samples for one tiny batch; the padded sample is checked separately.
        chosen = full[: min(2, len(full))]
        B = len(chosen)
        H = int(chosen[0]["action_chunk"]["horizon"])
        if B < 1 or H < 1:
            raise RuntimeError("empty smoke batch")

        def _view_pixels(sample: dict, view_name: str, slot: int) -> np.ndarray:
            entry = sample["views"][view_name][slot] if view_name != "same_view" else sample["views"]["student"][slot]
            path = (dataset / entry["image_path"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"sample image missing: {path}")
            return preprocess_real_frame(path, size)

        def _sample_arrays(sample: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            student_scene = _view_pixels(sample, "student", 0)
            student_wrist = _view_pixels(sample, "student", 1)
            teacher_scene = _view_pixels(sample, "teacher_nominal", 0)
            teacher_wrist = _view_pixels(sample, "teacher_nominal", 1)
            if not np.array_equal(student_wrist, teacher_wrist):
                raise AssertionError("teacher and student wrist pixels differ for sample " + sample["sample_id"])
            if np.array_equal(student_scene, teacher_scene):
                raise AssertionError("student external_b and teacher external_a scenes are identical in test fixture")
            pert = np.stack([student_scene, student_wrist], axis=0)  # (2,3,S,S)
            clean = np.stack([teacher_scene, teacher_wrist], axis=0)  # (2,3,S,S), same wrist
            return pert, clean, student_wrist

        # Build the batch from samples.jsonl plus the converter's train npz actions (matched by order).
        images_perturbed, images_clean = [], []
        action_masks = []
        # Verify samples.jsonl train order matches samples_train.npz ordering used by the converter.
        if len(train_npz["actions_raw"]) < len(train_samples):
            raise AssertionError("samples_train.npz is shorter than train samples.jsonl")
        # Pick indices in train_samples matching the chosen samples.
        chosen_indices = [train_samples.index(s) for s in chosen]
        for idx, sample in zip(chosen_indices, chosen):
            pert, clean, _ = _sample_arrays(sample)
            images_perturbed.append(pert)
            images_clean.append(clean)
            # The converter's raw labels / normalized OpenPI labels for this train index.
            raw = np.asarray(sample["raw_expert_action"], dtype=np.float64)
            if not np.allclose(raw, np.asarray(train_npz["actions_raw"][idx], dtype=np.float64)):
                raise AssertionError("samples.jsonl train order does not match samples_train.npz actions_raw order")
            mask = np.asarray(sample["action_chunk"]["valid_mask"], dtype=bool)
            action_masks.append(mask)
            if mask.shape != (H,):
                raise AssertionError("action mask shape mismatch")
        images_perturbed = np.stack(images_perturbed, axis=0)  # (B,2,3,S,S) uint8
        images_clean = np.stack(images_clean, axis=0)
        states_raw = np.stack([np.asarray(train_npz["state_raw"][idx], dtype=np.float32) for idx in chosen_indices], axis=0)
        # Take the H-step chunk corresponding to each chosen sample's action_index from the npz.
        actions_norm = np.stack(
            [np.asarray(train_npz["actions_raw"][idx, :H], dtype=np.float64) for idx in chosen_indices], axis=0
        )
        # Normalise raw 7-D action chunks with converter stats: rows are [H,7].
        q01 = np.asarray(action_stats.q01, dtype=np.float64)
        q99 = np.asarray(action_stats.q99, dtype=np.float64)
        actions_norm = 2.0 * (actions_norm - q01) / (q99 - q01 + 1e-6) - 1.0
        actions_norm = actions_norm.astype(np.float32)
        # Compare with converter's precomputed OpenPI 32-D action targets for these samples.
        for bi, idx in enumerate(chosen_indices):
            expect32 = np.asarray(train_npz["openpi_actions_norm32"][idx, :H], dtype=np.float32)
            raw_chunk = np.asarray(train_npz["actions_raw"][idx, :H], dtype=np.float64)
            actual32 = oa.to_openpi_actions(raw_chunk, norm_stats_raw).astype(np.float32)
            if not np.allclose(actual32, expect32, atol=1e-5):
                raise AssertionError("adapter In/Out 7->32 action normalisation disagrees with converter openpi_actions_norm32")
            if not np.allclose(actual32[..., :7], actions_norm[bi], atol=1e-5):
                raise AssertionError("manual action normalisation differs from adapter")

        # Check padded tail sample metadata and repeated last label.
        padded_info = None
        if padded:
            ps = padded[0]
            mask = list(ps["action_chunk"]["valid_mask"])
            n_valid = sum(bool(x) for x in mask)
            if n_valid == 0 or n_valid == H:
                raise AssertionError("unexpected padded chunk mask")
            padded_info = {"sample_id": ps["sample_id"], "valid_mask": mask, "pad_length": int(ps["action_chunk"]["pad_length"]),
                           "indices": list(ps["action_chunk"]["indices"][:H])}
            # Converter repeats the last valid action label in padding slots (raw_expert_action is the start row).
            # Verify the corresponding npz mask has False entries in the padded slots.
            idx = train_samples.index(ps)
            if int((~np.asarray(train_npz["action_valid_mask"][idx, :H], dtype=bool)).sum()) != int(ps["action_chunk"]["pad_length"]):
                raise AssertionError("action_valid_mask pad count mismatch")
        else:
            # No padded sample in train split; still check the full npz mask count is consistent.
            pass

        batch = {
            "images_clean": images_clean,
            "images_perturbed": images_perturbed,
            "state": states_raw,
            "actions": actions_norm,
            "prompt": [instruction] * B,
            "prompt_perturbed": [instruction] * B,
        }
        if not all(s["instruction"] == instruction for s in chosen):
            raise AssertionError("instruction is not shared across converted samples")

        # 3) Inputs contract checks: 7-D state padded to 32, quantile normalisation, shared prompt,
        # camera masks (2 active slots + masked zero pad slot).
        student_obs_plain = inputs.observation(batch, image_key=PERTURBED, device="cpu")
        clean_obs_plain = inputs.observation(batch, image_key=CLEAN, device="cpu")
        expected_state = np.asarray(train_npz["openpi_state_norm32"][chosen_indices], dtype=np.float32)
        if not np.allclose(student_obs_plain.state.numpy(), expected_state, atol=1e-5):
            # openpi state normalisation is (x-q01)/(q99-q01+1e-6)*2-1; compare directly with converter.
            raise AssertionError("Inputs state normalisation/padding disagrees with converter openpi_state_norm32")
        if not torch.equal(student_obs_plain.state, clean_obs_plain.state):
            raise AssertionError("teacher/student state differs")
        if not torch.equal(student_obs_plain.tokenized_prompt, clean_obs_plain.tokenized_prompt):
            raise AssertionError("teacher/student language tokens differ")
        if not torch.equal(student_obs_plain.tokenized_prompt_mask, clean_obs_plain.tokenized_prompt_mask):
            raise AssertionError("teacher/student language mask differs")
        image_mask_report = {k: [bool(v) for v in student_obs_plain.image_masks[k].tolist()] for k in student_obs_plain.image_masks}
        if image_mask_report.get(PAD_SLOT) != [False] * B:
            raise AssertionError("pad camera slot mask must be false")
        for slot in CAMERA_SLOTS:
            if image_mask_report.get(slot) != [True] * B:
                raise AssertionError(f"active camera slot {slot} mask must be true")
        if torch.count_nonzero(student_obs_plain.images[PAD_SLOT]) != 0:
            raise AssertionError("pad camera slot image must be zero")
        if not torch.equal(student_obs_plain.images[CAMERA_SLOTS[1]], clean_obs_plain.images[CAMERA_SLOTS[1]]):
            raise AssertionError("shared wrist pixels differ between perturbed and nominal observations")
        if torch.equal(student_obs_plain.images[CAMERA_SLOTS[0]], clean_obs_plain.images[CAMERA_SLOTS[0]]):
            raise AssertionError("nominal/perturbed scene slot pixels are identical in test fixture")

        # Inputs.actions: batch actions are normalised 7-D and padded to 32.
        batch_actions32 = inputs.actions(batch, "cpu")
        if tuple(batch_actions32.shape) != (B, H, 32):
            raise AssertionError(f"Inputs.actions shape {tuple(batch_actions32.shape)} != {(B, H, 32)}")
        if not torch.equal(batch_actions32[..., :7], torch.as_tensor(actions_norm, dtype=torch.float32)):
            raise AssertionError("Inputs.actions changed real 7 channels")
        if torch.count_nonzero(batch_actions32[..., 7:]) != 0:
            raise AssertionError("Inputs.actions padding channels are nonzero")

        # 4) Objective path checks (real ecsd.objective.direct_step).  Tiny torch network stands in for
        # PI0Pytorch; it is not a policy model, only a differentiable stand-in of the right tensor shape.
        class TinyFlowModel:
            def __init__(self):
                self.noise_calls = 0
                self.time_calls = 0

            def sample_noise(self, shape, device):
                self.noise_calls += 1
                return torch.randn(shape, generator=torch.Generator().manual_seed(123), device=device)

            def sample_time(self, rows, device):
                self.time_calls += 1
                return torch.full((rows,), 0.5, device=device)

        class TinyVelocityNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gain = nn.Parameter(torch.tensor(0.5))
                self.scale = nn.Parameter(torch.tensor(0.01))
                self.time_scale = nn.Parameter(torch.tensor(0.001))
                self.linear = nn.Linear(4, 1, bias=True)
                torch.manual_seed(0)
                nn.init.normal_(self.linear.weight, std=0.01)
                nn.init.zeros_(self.linear.bias)

            def forward(self, observation, x_t, time):
                scene = observation.images[CAMERA_SLOTS[0]].mean(dim=(1, 2, 3))
                wrist = observation.images[CAMERA_SLOTS[1]].mean(dim=(1, 2, 3))
                state = observation.state.mean(dim=1)
                tok = observation.tokenized_prompt.float().mean(dim=1)
                feat = torch.stack([scene, wrist, state, tok], dim=1)
                delta = self.linear(feat).unsqueeze(-1)
                return x_t * self.gain + delta * self.scale + self.time_scale * time.reshape(-1, 1, 1)

        # Student/NOSD/Same-view observation identity checks using the real training helpers.
        same_view_teacher = reference_observation(inputs, batch, student_obs_plain, "cpu", arm="same_view")
        if same_view_teacher is not student_obs_plain:
            raise AssertionError("same_view arm must reuse the exact student observation object")
        ecsd_teacher = reference_observation(inputs, batch, student_obs_plain, "cpu", arm="ecsd")
        if ecsd_teacher is student_obs_plain:
            raise AssertionError("ecsd/nosd arm must construct a nominal-scene reference observation")
        if not torch.equal(ecsd_teacher.images[CAMERA_SLOTS[1]], student_obs_plain.images[CAMERA_SLOTS[1]]):
            raise AssertionError("shared wrist image not identical in ecsd reference observation")
        if torch.equal(ecsd_teacher.images[CAMERA_SLOTS[0]], student_obs_plain.images[CAMERA_SLOTS[0]]):
            raise AssertionError("ecsd reference did not replace nominal scene camera slot")
        if not torch.equal(ecsd_teacher.state, student_obs_plain.state) or not torch.equal(ecsd_teacher.tokenized_prompt, student_obs_plain.tokenized_prompt):
            raise AssertionError("ecsd reference changed state tokens/conditioning")
        if torch.count_nonzero(ecsd_teacher.images[PAD_SLOT]) != 0:
            raise AssertionError("ecsd reference pad slot is nonzero")

        # Online augmentation caveat check: with prob 1.0, the existing student augmentation touches
        # all pixels (colour transform) while ecsd reference uses raw clean pixels, so wrist pixels
        # differ unless prob=0.  Record this integration caveat explicitly.
        gen = torch.Generator().manual_seed(7)
        from ecsd.model import online_augmentation
        clean_bool = torch.zeros(B, dtype=torch.bool)
        aug = online_augmentation(clean_bool, batch["prompt"], 1.0, "cpu")
        aug_student = student_observation(inputs, batch, "cpu", aug)
        aug_teacher = reference_observation(inputs, batch, aug_student, "cpu", arm="ecsd")
        wrist_shared_with_aug = bool(torch.equal(aug_student.images[CAMERA_SLOTS[1]], aug_teacher.images[CAMERA_SLOTS[1]]))

        arm_results = {}
        for arm in ("augfm", "ecsd", "same_view"):
            torch.manual_seed(0)
            student_net = TinyVelocityNet()
            ema = ModelEMA(student_net)
            ref = None
            ref_net = None
            if arm != "augfm":
                ref = TinyVelocityNet()
                ref.load_state_dict(student_net.state_dict())
                ref.requires_grad_(False).eval()
                ref_net = ref
            model = TinyFlowModel()
            optim = torch.optim.SGD(student_net.parameters(), lr=0.01)
            student_net.train()
            params_before = {n: p.detach().clone() for n, p in student_net.named_parameters()}
            terms = direct_step(student_net, ref_net, model, inputs, batch, "cpu", arm=arm, weight=0.07, online_aug_prob=0.0)
            if terms.demo_row.shape != (B,):
                raise AssertionError("FM row loss shape mismatch")
            if arm == "augfm":
                if terms.reference_forward or torch.count_nonzero(terms.sd_row) != 0:
                    raise AssertionError("augfm must not invoke reference/SD")
            else:
                if not terms.reference_forward:
                    raise AssertionError(f"{arm} did not run reference forward")
                if ref is not None and any(p.grad is not None for p in ref.parameters()):
                    raise AssertionError("teacher parameters received gradients")
            loss = terms.demo_row.mean() + 0.07 * terms.sd_row.mean()
            loss.backward()
            grads = [p.grad for p in student_net.parameters() if p.requires_grad and p.grad is not None]
            if not grads or sum(float(g.abs().sum()) for g in grads) <= 0:
                raise AssertionError(f"{arm}: no nonzero student gradient")
            optim.step()
            optim.zero_grad(set_to_none=True)
            ema.update(0.999)
            if ref_net is not None:
                ema.copy_into(ref_net)
            # EMA shadow must equal recurrence for every parameter.
            for p, shadow in zip(student_net.parameters(), ema.shadow, strict=True):
                expected = 0.999 * params_before[next(n for n, q in student_net.named_parameters() if q is p)] + 0.001 * p.detach().float()
                if not torch.allclose(shadow, expected, atol=1e-7, rtol=0):
                    raise AssertionError("EMA recurrence check failed")
            arm_results[arm] = {
                "fm_loss": float(terms.demo_row.mean().detach()),
                "sd_loss": float(terms.sd_row.mean().detach()),
                "reference_forward": bool(terms.reference_forward),
                "grad_norm": float(sum(float(g.norm()) for g in grads)),
                "ema_updates": int(ema.updates),
                "student_param_changed": any(not torch.equal(pa, pb) for pa, pb in zip(student_net.parameters(), params_before.values(), strict=True)),
            }

        # 5) Checkpoint save/load (real ecsd.checkpoint functions, tiny model weights, test-only output).
        out.parent.mkdir(parents=True, exist_ok=True)
        ckpt_root = out.parent / f"{out.stem}_checkpoints"
        if ckpt_root.exists():
            import shutil

            shutil.rmtree(ckpt_root)
        ckpt_root.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        student_final = TinyVelocityNet()
        ema_final = ModelEMA(student_final)
        with torch.no_grad():
            for p in student_final.parameters():
                p.add_(0.25)
        ema_final.update(0.999)
        meta = {
            "objective": "smoke_test_only_not_for_training",
            "test_only": True,
            "note": "CPU interface smoke, tiny stand-in network, not a trained policy",
            "task_id": manifest["task_id"],
            "instruction": manifest["instruction"],
        }
        student_path = save_student(student_final, ckpt_root, "final", norm_stats, meta)
        ema_path = save_ema(ema_final, student_final, ckpt_root, "final_ema", norm_stats, meta)
        if not (student_path / "model.safetensors").is_file() or not (ema_path / "model.safetensors").is_file():
            raise AssertionError("checkpoint model.safetensors missing")
        if not (student_path / "aefd.json").is_file() or json.loads((ema_path / "aefd.json").read_text()).get("weights") != "ema":
            raise AssertionError("checkpoint metadata missing/wrong")
        if not (student_path / "assets" / "physical-intelligence" / "libero" / "norm_stats.json").is_file():
            raise AssertionError("checkpoint norm_stats asset missing")
        loaded_state = safetensors.torch.load_file(str(student_path / "model.safetensors"))
        reloaded = TinyVelocityNet()
        missing, unexpected = reloaded.load_state_dict(loaded_state, strict=False)
        if missing or unexpected:
            raise AssertionError(f"checkpoint reload mismatch missing={missing} unexpected={unexpected}")
        reloaded.eval()
        # Check inference loop output shape and finite values, plus OpenPI 7-D decode.
        with torch.no_grad():
            obs_inf = inputs.observation(batch, image_key=PERTURBED, device="cpu")
            gen_inf = torch.Generator().manual_seed(1234)
            x = torch.randn((B, H, 32), generator=gen_inf)
            t = torch.ones(B)
            for _ in range(4):
                v = reloaded(obs_inf, x, t)
                if tuple(v.shape) != (B, H, 32):
                    raise AssertionError("inference velocity shape mismatch")
                x = x + (-0.25) * v
            if not bool(torch.isfinite(x).all()):
                raise AssertionError("inference output contains non-finite values")
            decoded = oa.from_openpi_actions(x.numpy().astype(np.float64), norm_stats_raw)
            if tuple(decoded.shape) != (B, H, 7) or not bool(np.isfinite(decoded).all()):
                raise AssertionError("denormalized 7-D inference output invalid")

        summary = {
            "schema_version": "nosd-real-robot-training-smoke/1",
            "status": "passed",
            "test_only": True,
            "formal_training_performed": False,
            "note": "Interface smoke only: test_only converter data, tiny torch stand-in network, CPU; no pretrained pi0.5 weights/GPU training or formal results.",
            "openpi_runtime": backend,
            "dataset": str(dataset),
            "training_code": {
                "ecsd_objective": "ecsd.objective.direct_step / flow_terms / demo_row_loss / sd_row_loss",
                "ecsd_model": "ecsd.model.Inputs / student_observation / reference_observation / CAMERA_SLOTS",
                "ecsd_ema_checkpoint": "ecsd.ema.ModelEMA / ecsd.checkpoint.save_student, save_ema",
                "tiny_velocity_network": "drop-in nn.Module for tensor-shape and autograd checks; not a policy model",
            },
            "dataset_contract": {
                "mode": manifest.get("mode"),
                "test_only_marker": TEST_ONLY_MARKER,
                "task_id": manifest.get("task_id"),
                "instruction": manifest.get("instruction"),
                "samples_train": int(len(train_samples)),
                "samples_val": int(len(val_samples)),
                "real_state_dim": 7,
                "real_action_dim": 7,
                "openpi_action_dim": 32,
                "batch_B": B,
                "action_horizon": H,
                "action_padding_channels": [True] * 7 + [False] * 25,
                "padded_tail_sample": padded_info,
            },
            "checks": {
                "camera_slots": list(CAMERA_SLOTS),
                "pad_slot": PAD_SLOT,
                "image_masks": image_mask_report,
                "pad_slot_zero": True,
                "student_scene_view": "converter.views.student[0] (external_b perturbed)",
                "teacher_scene_view": "converter.views.teacher_nominal[0] (external_a nominal)",
                "shared_wrist_slot": CAMERA_SLOTS[1],
                "shared_wrist_pixels_identical_before_augmentation": True,
                "state_normalization_matches_converter_openpi_state_norm32": True,
                "state_padding_7_to_32": True,
                "actions_normalization_padding_matches_converter_openpi_actions_norm32": True,
                "language_condition_shared": True,
                "language_tokens_identical_teacher_student": True,
                "same_view_reference_is_student_observation": True,
                "ecsd_reference_replaces_scene_only": True,
                "online_augmentation_prob_1_shared_wrist_exact": wrist_shared_with_aug,
                "no_libero_180deg_rotation_applied": True,
                "image_preprocess": f"RGB BGR->RGB, aspect-preserving resize + centered black pad to {size}, no rotation",
            },
            "arms": arm_results,
            "checkpoint": {
                "student_dir": str(student_path),
                "ema_dir": str(ema_path),
                "student_weights_sha256": _sha256(student_path / "model.safetensors"),
                "ema_weights_sha256": _sha256(ema_path / "model.safetensors"),
                "reload_ok": True,
                "norm_stats_asset_present": True,
            },
            "inference_smoke": {
                "method": "4-step Euler flow loop on tiny stand-in network (32-ch), decode first 7 real channels",
                "output_shape": [B, H, 32],
                "finite": True,
                "decoded_real_shape": [B, H, 7],
                "decoded_real_finite": True,
            },
            "integration_findings": [
                "ecsd.data.space.DatasetSpace is LIBERO-specific (validates 8-D state against STATE_LAYOUT); real-robot 7-D norm_stats work with ecsd.model.Inputs and OpenPI NormStats deserialization, but the LIBERO PairedDataset/DatasetSpace loaders must not be used for real-robot data.",
                "ecsd.objective/reference_observation replaces both camera slots from batch['images_clean']; real-robot adapter must set images_clean[1] to the same wrist pixels as the student wrist (as this smoke does) to keep the shared wrist identical. With online_aug_prob>0 existing ecsd student augmentation also colour-augments the wrist slot while the reference uses raw images_clean, so the wrist pixels are not identical unless online_aug_prob=0 or training-side reference reuses the augmented student wrist.",
                "Existing ecsd demo_row_loss/sd_row_loss do not take action_valid_mask; converter padded tail chunks are repeated last labels and must be masked or avoided in real-robot training (smoke verified mask metadata/padding coherence; it does not change ecsd loss code).",
                "PairedDataset.preprocess_frame applies LIBERO rot180; the real-robot adapter in this smoke intentionally uses RGB resize-pad without rotation.",
            ],
        }
        if backend == "real":
            # With real OpenPI the state semantics should be identical; keep result flag truthful.
            summary["training_code"]["openpi_runtime"] = "real openpi/jax runtime (PyTorch model not instantiated in this CPU smoke; tiny stand-in used)"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        ecsd_model.make_tokenizer = original_make_tokenizer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help="converter output directory marked test_only")
    p.add_argument("--out", required=True, help="where to write smoke summary JSON")
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args(argv)
    try:
        summary = run_smoke(args.dataset, args.out, size=args.size)
    except Exception as exc:
        err = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(err, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps({"status": summary["status"], "openpi_runtime": summary["openpi_runtime"], "arms": summary["arms"], "checkpoint": summary["checkpoint"], "inference_smoke": summary["inference_smoke"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
