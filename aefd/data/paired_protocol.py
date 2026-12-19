"""Fixed-pair manifest and training checks. No simulator or torch import."""
from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from aefd.data.pairs import COLOR_TERMS, tokens

PROTOCOL = "paired_fixed_v2"
LEGACY = "paired_fixed_v1"
FACTORS = ("camera", "lighting", "background", "appearance", "sensor")


def fixed_paraphrase(task: str, options: Sequence[str] | None, filename: str) -> str:
    if not options:
        return task
    digest = zlib.crc32(f"{filename}:paraphrase".encode())
    return str(options[digest % len(options)])


def check_instruction(task: str, rewrite: str) -> None:
    if not isinstance(rewrite, str) or not rewrite.strip() or rewrite.strip().casefold() == task.strip().casefold():
        raise ValueError(f"missing distinct verified paraphrase for {task!r}")
    if (tokens(task) ^ tokens(rewrite)) & COLOR_TERMS:
        raise ValueError(f"paraphrase changes a colour reference for {task!r}")


def check_plan(plan: dict) -> None:
    if plan.get("category") != "joint" or set(plan.get("applied", ())) != set(FACTORS):
        raise ValueError("expected a fixed joint perturbation with all five factors")
    for name in FACTORS[:3]:
        part = plan.get(name, {})
        if part.get("category") != name or not part.get("parameters"):
            raise ValueError(f"missing {name} parameters in joint plan")
    for name in FACTORS[3:]:
        if not plan.get(name, {}).get("ops"):
            raise ValueError(f"missing {name} operations in joint plan")
    camera = plan["camera"]["parameters"]
    if not any(np.any(camera.get(key, 0)) for key in ("translation", "rotation")):
        raise ValueError("fixed plan does not move the camera")
    if not isinstance(plan.get("seed"), int) or plan["seed"] < 0:
        raise ValueError("missing perturbation seed")


def _check_audit(row: dict, split: str) -> None:
    digest = row.get("model_xml_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("missing demonstration XML fingerprint")
    if split == "dev":
        xml = row.get("model_xml")
        if not isinstance(xml, str) or not xml or hashlib.sha256(xml.encode()).hexdigest() != digest:
            raise ValueError("missing or changed development scene XML")
    if row.get("proprio_source") != "replayed_state":
        raise ValueError("expected proprioception recorded with the replayed images")
    effects = row.get("factor_mae", {})
    if set(effects) != set(FACTORS) or not all(np.isfinite(v) and v > 0 for v in effects.values()):
        raise ValueError("missing or ineffective perturbation in first-frame audit")
    poses = row.get("camera_poses", {})
    changed = False
    for key, shape in (("position", (3,)), ("rotation", (3, 3))):
        pair = [np.asarray(poses.get(side, {}).get(key), dtype=float) for side in ("clean", "perturbed")]
        if any(value.shape != shape or not np.isfinite(value).all() for value in pair):
            raise ValueError("invalid recorded camera poses")
        changed |= not np.allclose(*pair, rtol=0, atol=1e-8)
    if not changed:
        raise ValueError("identical camera poses in paired manifest")
    pixels = row.get("target_pixels", {})
    clean, perturbed = pixels.get("clean"), pixels.get("perturbed")
    if (clean is None or perturbed is None or clean.keys() != perturbed.keys()
            or any(count and not perturbed[key] for key, count in clean.items())):
        raise ValueError("incomplete visibility audit or missing target")
    appearance = row["perturbation"]["appearance"]
    if sorted(appearance.get("order", [])) != sorted(appearance["ops"]):
        raise ValueError("missing or ambiguous appearance operation order")
    if tokens(row["instruction"]) & COLOR_TERMS and (
        not appearance.get("color_protected") or "saturation" in appearance["ops"]
    ):
        raise ValueError("unprotected colour reference")


def check_splits(train, dev, *, protocol=PROTOCOL) -> None:
    """Reject both duplicate demos and overlapping perturbation streams."""
    ids, demos, seeds, files = set(), set(), set(), set()
    for split, rows in (("train", train), ("dev", dev)):
        for row in rows:
            uid = row["suite"], row["episode_index"]
            demo = row["suite"], row["task"], row["demo"]
            if uid in ids or demo in demos:
                raise ValueError(f"duplicate or overlapping {split} demonstration: {demo}")
            ids.add(uid)
            demos.add(demo)
            path = Path(row["file"])
            if path in files or path.parts[:1] != (split,) or ".." in path.parts:
                raise ValueError(f"duplicate or misplaced {split} file for {demo}")
            files.add(path)
            plan = row["perturbation"]
            check_plan(plan)
            if plan["seed"] in seeds:
                raise ValueError(f"repeated perturbation seed for {demo}")
            seeds.add(plan["seed"])
            if row["instruction"] != row["task"]:
                raise ValueError(f"non-canonical instruction for {demo}")
            check_instruction(row["instruction"], row["paraphrase"])
            if protocol == PROTOCOL:
                _check_audit(row, split)


def read_manifest(path: Path, split: str) -> tuple[dict, str]:
    """Fingerprint the exact bytes checked here, without reopening the file later."""
    raw = path.read_bytes()
    payload = json.loads(raw)
    default = "dev" if payload.get("protocol") == LEGACY else None
    if (payload.get("protocol") not in (PROTOCOL, LEGACY) or payload.get("split", default) != split
            or payload.get("wrist_mask") is not True or payload.get("perturbation") != "joint"
            or not isinstance(payload.get("records"), list)):
        raise ValueError(f"{path}: expected a wrist-masked paired {split} manifest")
    return payload, hashlib.sha256(raw).hexdigest()


def training_validator(root: Path, paths: list[Path], bank):
    """Validate each NPZ as its existing header pass runs, without loading image members."""
    cache = root.parent
    if root.name != "train" or not (cache / "dev.json").is_file():
        raise ValueError("paired arms require the fixed cache's train/ split, e.g. --data pairs_fixed_v2/train")
    dev, digest = read_manifest(cache / "dev.json", "dev")
    identity = {"data_protocol": dev["protocol"], "dev_manifest_sha256": digest}
    dev_rows = dev["records"]
    if dev["protocol"] == PROTOCOL:
        manifest, identity["train_manifest_sha256"] = read_manifest(cache / "train.json", "train")
        if manifest["protocol"] != dev["protocol"] or manifest.get("settings") != dev.get("settings"):
            raise ValueError("inconsistent training and development manifests")
        train = manifest["records"]
        check_splits(train, dev_rows)
        declared = {row["file"]: row for row in train}
    else:
        # The first builder recorded train membership only in its per-task reports.
        check_splits([], dev_rows, protocol=LEGACY)
        declared = {}
        for part in (cache / "parts").glob("*.json"):
            task = json.loads(part.read_text())
            suite = task["suite"].removesuffix("_no_noops_1.0.0_lerobot")
            for name in task["train_files"]:
                declared[f"train/{suite}/{name}"] = {"task": task["task"], "suite": task["suite"]}
    if set(declared) != {str(path.relative_to(cache)) for path in paths}:
        raise ValueError(f"{root}: training files do not match the fixed-pair manifest")
    for row in dev_rows:
        task = row["task"]
        prompt = fixed_paraphrase(task, bank.get(task) if bank else None, Path(row["file"]).name)
        if prompt != row["paraphrase"]:
            raise ValueError(f"{task}: development paraphrase differs from manifest")
    held = {(r["suite"], r["episode_index"]) for r in dev_rows}
    held_seeds = {r["perturbation"]["seed"] for r in dev_rows}

    def validate(path, handle, variants, frames):
        record = declared[str(path.relative_to(cache))]
        if variants != 1 or "states" in handle.files or "var0_params" not in handle.files:
            raise ValueError(f"{path}: expected one fixed training variant")
        task, suite = str(handle["task"]), str(handle["suite"])
        episode = int(path.stem.split("__")[-1])
        plan = json.loads(str(handle["var0_params"]))
        check_plan(plan)
        prompt = fixed_paraphrase(task, bank.get(task) if bank else None, path.name)
        check_instruction(task, prompt)
        if (suite, episode) in held or plan["seed"] in held_seeds:
            raise ValueError(f"{path}: development episode or perturbation leaked into training")
        if (task != record["task"] or suite != record["suite"] or int(handle["seed"]) != plan["seed"]
                or episode != record.get("episode_index", episode) or prompt != record.get("paraphrase", prompt)
                or frames != record.get("frames", frames) or plan != record.get("perturbation", plan)):
            raise ValueError(f"{path}: training pair or paraphrase differs from manifest")

    return validate, identity
