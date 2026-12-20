"""Fixed-pair manifest and training checks. No simulator or torch import."""
from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from aefd.data.cameras import (
    C1_SCALE_RANGE,
    C2_HORIZON_POOL,
    C2_VERTICAL_POOL,
    C3_ROT_POOL,
    PLUS_CLASSES,
    camera_pose_v3,
    quat_to_matrix,
    redraw_camera_v3,
    sample_camera_v3,
    v3_plan_seed,
)
from aefd.data.pairs import COLOR_TERMS, tokens

PROTOCOL = "paired_fixed_v2"
LEGACY = "paired_fixed_v1"
PROTOCOL_V3 = "paired_camera_v3"
V3 = PROTOCOL_V3
FACTORS = ("camera", "lighting", "background", "appearance", "sensor")
CAMERA_CLASSES = PLUS_CLASSES
CAMERA_V3_SEED = 42
V3_MIN_TARGET_PIXELS = 10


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


def check_camera_instruction(task: str, instruction: str) -> None:
    """Store the canonical text offline. V3 samples shared rewrites at training time."""
    if (not isinstance(instruction, str) or not isinstance(task, str)
            or instruction.strip() != task.strip()):
        raise ValueError(f"v3 requires the original task instruction for {task!r}, got {instruction!r}")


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


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_camera_params(class_name: str, params: Mapping) -> None:
    """Validate one sampled C1/C2/C3 parameter set against the LIBERO-plus pools."""
    if class_name not in CAMERA_CLASSES:
        raise ValueError(f"unknown camera class {class_name!r}; expected {CAMERA_CLASSES}")
    if not isinstance(params, Mapping):
        raise ValueError("camera parameters must be a mapping")
    required = ("horizon", "vertical", "scale", "end_rot", "end_vert")
    missing = [name for name in required if name not in params]
    if missing:
        raise ValueError(f"missing camera parameter(s) {missing}")
    for name in required:
        if not _is_int(params[name]):
            raise ValueError(f"camera parameter {name} must be an integer, got {params[name]!r}")
    horizon, vertical, scale = int(params["horizon"]), int(params["vertical"]), int(params["scale"])
    end_rot, end_vert = int(params["end_rot"]), int(params["end_vert"])
    if class_name == "C1":
        if (horizon, vertical, end_rot, end_vert) != (0, 0, 0, 0) or not (
                C1_SCALE_RANGE[0] <= scale <= C1_SCALE_RANGE[1]):
            raise ValueError(f"invalid C1 camera parameters: {dict(params)}")
    elif class_name == "C2":
        if scale != 100 or end_rot != 0 or end_vert != 0:
            raise ValueError(f"invalid C2 camera parameters: {dict(params)}")
        if horizon not in C2_HORIZON_POOL or vertical not in C2_VERTICAL_POOL:
            raise ValueError(f"invalid C2 camera parameters: {dict(params)}")
    else:
        if horizon != 0 or vertical != 0 or scale != 100:
            raise ValueError(f"invalid C3 camera parameters: {dict(params)}")
        if end_rot not in C3_ROT_POOL or end_vert not in C3_ROT_POOL:
            raise ValueError(f"invalid C3 camera parameters: {dict(params)}")


def check_plan_v3(plan: Mapping) -> None:
    """Validate one camera-only paired plan and its deterministic redraw audit."""
    if not isinstance(plan, Mapping) or plan.get("category") != "camera":
        raise ValueError("expected a camera-only v3 perturbation plan")
    if list(plan.get("applied", ())) != ["camera"]:
        raise ValueError("v3 plan must apply only the camera")
    if not _is_int(plan.get("seed")) or plan["seed"] < 0:
        raise ValueError("missing perturbation seed")
    components = plan.get("seed_components")
    if (not isinstance(components, list) or len(components) != 3
            or not all(_is_int(value) and value >= 0 for value in components)
            or components[0] != CAMERA_V3_SEED):
        raise ValueError(f"invalid v3 camera seed components: {components!r}")
    camera = plan.get("camera")
    if not isinstance(camera, Mapping):
        raise ValueError("v3 plan is missing its camera block")
    class_name = camera.get("class")
    if class_name not in CAMERA_CLASSES or plan.get("severity") != class_name:
        raise ValueError(f"invalid v3 camera class: {class_name!r}")
    check_camera_params(class_name, camera.get("params", {}))
    check_camera_params(class_name, camera.get("original", {}))
    redraws = camera.get("redraws")
    if not isinstance(redraws, list):
        raise ValueError("missing v3 camera redraw audit")
    if not _is_int(camera.get("redraw_count")) or camera["redraw_count"] != len(redraws):
        raise ValueError("camera redraw count disagrees with the recorded redraws")
    if not _is_int(plan.get("attempt")) or plan["attempt"] != len(redraws):
        raise ValueError("plan attempt disagrees with the recorded redraws")
    for index, redraw in enumerate(redraws):
        if not isinstance(redraw, Mapping):
            raise ValueError("invalid camera redraw entry")
        if redraw.get("attempt") != index:
            raise ValueError("camera redraw attempts are not sequential")
        check_camera_params(class_name, redraw.get("params", {}))
        reason = redraw.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("camera redraw missing its reason")
    original = camera["original"]
    expected_original = redraws[0]["params"] if redraws else camera["params"]
    if original != expected_original:
        raise ValueError("camera original parameters disagree with the redraw audit")


def check_camera_draws_v3(plan: Mapping) -> None:
    """Reconstruct the original camera and every same-class retry from the stored coordinates."""
    components = plan["seed_components"]
    camera = plan["camera"]
    first = sample_camera_v3(np.random.default_rng(np.random.SeedSequence(components)))
    if (plan["seed"] != v3_plan_seed(*components) or first.pop("category") != camera["class"]
            or first != camera["original"]):
        raise ValueError(f"camera draw differs from its seed components {components}")
    attempts = [*camera["redraws"], camera]
    for index, attempt in enumerate(attempts[1:], start=1):
        if attempt["params"] != redraw_camera_v3(*components, camera["class"], index):
            raise ValueError(f"camera redraw {index} differs from its seed components {components}")


def camera_poses_changed(clean: Mapping, perturbed: Mapping) -> bool:
    changed = False
    for key, shape in (("position", (3,)), ("rotation", (3, 3))):
        values = []
        for side in (clean, perturbed):
            try:
                value = np.asarray(side[key], dtype=float)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("invalid recorded camera poses") from exc
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("invalid recorded camera poses")
            values.append(value)
        changed |= not np.allclose(*values, rtol=0, atol=1e-8)
    return changed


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
    if not camera_poses_changed(poses.get("clean", {}), poses.get("perturbed", {})):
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


def insufficient_targets(clean: Mapping[str, int], moved: Mapping[str, int], minimum: int) -> list[str]:
    """Protect visible targets without demanding more pixels than the clean camera sees."""
    return sorted(name for name, count in clean.items() if moved.get(name, 0) < min(count, minimum))


def _check_audit_v3(row: dict, min_target_pixels: int) -> None:
    digest = row.get("model_xml_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("missing demonstration XML fingerprint")
    if row.get("proprio_source") != "replayed_state":
        raise ValueError("expected proprioception recorded with the replayed images")
    check_camera_instruction(row.get("task", ""), row.get("instruction"))
    if "paraphrase" in row and row["paraphrase"] != row["task"]:
        raise ValueError("v3 caches store the original instruction and have no fixed paraphrase")
    if not _is_int(row.get("task_index")) or not _is_int(row.get("demo_id")):
        raise ValueError("missing v3 demonstration coordinates")
    plan = row["perturbation"]
    if plan["seed_components"] != [CAMERA_V3_SEED, row["task_index"], row["demo_id"]]:
        raise ValueError("v3 camera seed components disagree with the demonstration coordinates")
    if (row.get("seed") != plan["seed"] or row.get("demo") != f"demo_{row['demo_id']}"
            or row.get("plan_attempt") != plan["attempt"]):
        raise ValueError("v3 demonstration, seed or camera attempt differs from the plan")
    mae = row.get("camera_effect_mae")
    if not isinstance(mae, int | float) or not np.isfinite(mae) or mae <= 0:
        raise ValueError("missing or ineffective camera perturbation in first-frame audit")
    poses = row.get("camera_poses", {})
    clean_pose, perturbed_pose = poses.get("clean", {}), poses.get("perturbed", {})
    if not camera_poses_changed(clean_pose, perturbed_pose):
        raise ValueError("identical camera poses in paired manifest")
    target = row.get("camera_target", {})
    try:
        target_pos = np.asarray(target["position"], dtype=float)
        target_quat = np.asarray(target["quat"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing recorded camera target pose") from exc
    if (target_pos.shape != (3,) or target_quat.shape != (4,)
            or not np.isfinite(target_pos).all() or not np.isfinite(target_quat).all()
            or np.linalg.norm(target_quat) < 1e-12):
        raise ValueError("invalid recorded camera target pose")
    target_rotation = quat_to_matrix(target_quat)
    measured_pos = np.asarray(perturbed_pose["position"], dtype=float)
    measured_rotation = np.asarray(perturbed_pose["rotation"], dtype=float)
    if not np.allclose(measured_pos, target_pos, rtol=0, atol=1e-7):
        raise ValueError("perturbed camera position differs from target pose")
    if not np.allclose(measured_rotation, target_rotation, rtol=0, atol=1e-6):
        raise ValueError("perturbed camera rotation differs from target pose")
    # Replay the world-frame delta. A target and a measurement can agree
    # with each other while both correspond to the wrong camera parameters.
    expected_pos, delta = camera_pose_v3(clean_pose["position"], [1.0, 0.0, 0.0, 0.0],
                                         plan["camera"]["params"])
    expected_rotation = quat_to_matrix(delta) @ clean_pose["rotation"]
    if (not np.allclose(expected_pos, target_pos, rtol=0, atol=1e-7)
            or not np.allclose(expected_rotation, target_rotation, rtol=0, atol=1e-6)):
        raise ValueError("camera target pose differs from the declared transformation")
    pixels = row.get("target_pixels", {})
    clean, perturbed = pixels.get("clean"), pixels.get("perturbed")
    if (not isinstance(clean, Mapping) or not isinstance(perturbed, Mapping)
            or not clean or clean.keys() != perturbed.keys()):
        raise ValueError("incomplete visibility audit or missing target")
    clean_counts, perturbed_counts = {}, {}
    for name in clean:
        if (not _is_int(clean[name]) or not _is_int(perturbed[name])
                or clean[name] < 0 or perturbed[name] < 0):
            raise ValueError("invalid target visibility counts")
        clean_counts[name], perturbed_counts[name] = int(clean[name]), int(perturbed[name])
    hidden = insufficient_targets(clean_counts, perturbed_counts, min_target_pixels)
    if hidden:
        raise ValueError(f"insufficient target visibility in perturbed view: {hidden}")


def check_splits(train, dev, *, protocol=PROTOCOL, min_target_pixels: int = 1) -> None:
    """Reject duplicate demos and overlapping perturbation streams.

    The first v3 manifests have no pixel threshold and rejected only zero area.
    New builds declare the stricter threshold in the manifest settings.
    """
    if protocol not in (LEGACY, PROTOCOL, PROTOCOL_V3):
        raise ValueError(f"unknown paired protocol {protocol!r}; supported: {LEGACY}, {PROTOCOL}, {PROTOCOL_V3}")
    if protocol == PROTOCOL_V3:
        if dev:
            raise ValueError("paired_camera_v3 has no development split")
        if not _is_int(min_target_pixels) or min_target_pixels < 1:
            raise ValueError("min_target_pixels must be a positive integer")
        groups = (("train", train),)
    else:
        groups = (("train", train), ("dev", dev))
    ids, demos, seeds, files = set(), set(), set(), set()
    for split, rows in groups:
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
            if protocol == PROTOCOL_V3:
                check_plan_v3(plan)
            else:
                check_plan(plan)
            if plan["seed"] in seeds:
                raise ValueError(f"repeated perturbation seed for {demo}")
            seeds.add(plan["seed"])
            if protocol == PROTOCOL_V3:
                _check_audit_v3(row, min_target_pixels)
                check_camera_draws_v3(plan)
            else:
                if row["instruction"] != row["task"]:
                    raise ValueError(f"non-canonical instruction for {demo}")
                check_instruction(row["instruction"], row["paraphrase"])
                if protocol == PROTOCOL:
                    _check_audit(row, split)


def read_manifest(path: Path, split: str) -> tuple[dict, str]:
    """Fingerprint the exact bytes checked here, without reopening the file later."""
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a manifest object")
    protocol = payload.get("protocol")
    if protocol == PROTOCOL_V3:
        if split != "train":
            raise ValueError(f"{path}: paired_camera_v3 has no {split} split; it is a full training set")
        expected_split, perturbation = "train", "camera"
        valid = (payload.get("split") == expected_split and payload.get("wrist_mask") is True
                 and payload.get("perturbation") == perturbation
                 and isinstance(payload.get("records"), list))
        if not valid:
            raise ValueError(f"{path}: expected a wrist-masked paired train camera manifest")
        settings = payload.get("settings", {})
        threshold = settings.get("min_target_pixels", 1) if isinstance(settings, dict) else None
        if not _is_int(threshold) or threshold < 1:
            raise ValueError(f"{path}: min_target_pixels must be a positive integer")
        return payload, hashlib.sha256(raw).hexdigest()
    if protocol not in (PROTOCOL, LEGACY):
        raise ValueError(
            f"{path}: unknown paired protocol {protocol!r}; supported protocols are "
            f"{LEGACY}, {PROTOCOL} and {PROTOCOL_V3}")
    default = "dev" if payload.get("protocol") == LEGACY else None
    if (payload.get("protocol") not in (PROTOCOL, LEGACY) or payload.get("split", default) != split
            or payload.get("wrist_mask") is not True or payload.get("perturbation") != "joint"
            or not isinstance(payload.get("records"), list)):
        raise ValueError(f"{path}: expected a wrist-masked paired {split} manifest")
    return payload, hashlib.sha256(raw).hexdigest()


def camera_manifest_identity(cache: Path, payload: dict, digest: str) -> dict[str, str | int]:
    """Use the same v3 manifest and optional report checks at launch and in each worker."""
    if payload["protocol"] != PROTOCOL_V3:
        raise ValueError(f"{cache}: expected {PROTOCOL_V3}, got {payload['protocol']!r}")
    dev_manifest = cache / "dev.json"
    if dev_manifest.exists():
        other = json.loads(dev_manifest.read_text()).get("protocol")
        raise ValueError(
            f"incompatible paired protocols: {PROTOCOL_V3} training manifest with "
            f"{other!r} development manifest; v3 has no development split")
    identity = {"data_protocol": PROTOCOL_V3, "train_manifest_sha256": digest,
                "min_target_pixels": payload.get("settings", {}).get("min_target_pixels", 1)}
    build_manifest = cache / "build.json"
    if build_manifest.is_file():
        build_raw = build_manifest.read_bytes()
        build = json.loads(build_raw)
        if build.get("protocol") != PROTOCOL_V3:
            raise ValueError(
                f"{build_manifest}: protocol {build.get('protocol')!r} differs from {PROTOCOL_V3!r}")
        if build.get("train_manifest_sha256", digest) != digest:
            raise ValueError(f"{build_manifest}: training manifest digest differs from build")
        identity["build_manifest_sha256"] = hashlib.sha256(build_raw).hexdigest()
    readback = cache / "readback.json"
    if readback.is_file() and json.loads(readback.read_bytes()).get("train_manifest_sha256") != digest:
        raise ValueError(f"{readback}: training manifest digest differs from readback")
    return identity


def _v3_validate(declared: Mapping[str, dict], cache: Path):
    def validate(path, handle, variants, frames):
        record = declared[str(path.relative_to(cache))]
        if variants != 1 or "states" in handle.files or "var0_params" not in handle.files:
            raise ValueError(f"{path}: expected one fixed training variant")
        for key in handle.files:
            if key.startswith("img_"):
                rest = key[len("img_"):]
            elif key.startswith("var0_img_"):
                rest = key[len("var0_img_"):]
            else:
                continue
            camera = rest.removesuffix("offsets").removesuffix("blob")
            if camera != "agentview_image":
                raise ValueError(f"{path}: v3 cache must be wrist-masked, found image {camera!r}")
        if str(handle["var0_cat"]) != "camera":
            raise ValueError(f"{path}: expected a camera-only v3 variant")
        task, suite = str(handle["task"]), str(handle["suite"])
        episode = int(path.stem.split("__")[-1])
        plan = json.loads(str(handle["var0_params"]))
        check_plan_v3(plan)
        check_camera_instruction(task, record.get("instruction"))
        if (task != record["task"] or suite != record["suite"] or int(handle["seed"]) != plan["seed"]
                or episode != record.get("episode_index", episode)
                or frames != record.get("frames", frames)
                or plan != record.get("perturbation", plan)):
            raise ValueError(f"{path}: training pair differs from manifest")
        return task

    return validate


def training_validator(root: Path, paths: list[Path], bank, *, require_rewrites: bool = False):
    """Validate each NPZ as its existing header pass runs, without loading image members."""
    cache = root.parent
    if root.name != "train":
        raise ValueError("paired arms require the fixed cache's train/ split, e.g. --data pairs_fixed_v2/train")
    train_manifest = cache / "train.json"
    dev_manifest = cache / "dev.json"
    if train_manifest.is_file():
        payload, digest = read_manifest(train_manifest, "train")
        if payload.get("protocol") == PROTOCOL_V3:
            identity = camera_manifest_identity(cache, payload, digest)
            train = payload["records"]
            check_splits(train, [], protocol=PROTOCOL_V3, min_target_pixels=identity["min_target_pixels"])
            if require_rewrites:
                for task in {row["task"] for row in train}:
                    options = bank.get(task) if bank else None
                    if not options or isinstance(options, str):
                        raise ValueError(f"missing verified shared rewrites for {task!r}")
                    for text in options:
                        check_instruction(task, text)
            declared = {row["file"]: row for row in train}
            if set(declared) != {str(path.relative_to(cache)) for path in paths}:
                raise ValueError(f"{root}: training files do not match the fixed-pair manifest")
            return _v3_validate(declared, cache), identity
    if not dev_manifest.is_file():
        raise ValueError("paired arms require the fixed cache's train/ split, e.g. --data pairs_fixed_v2/train")
    dev, dev_digest = read_manifest(dev_manifest, "dev")
    identity = {"data_protocol": dev["protocol"], "dev_manifest_sha256": dev_digest}
    dev_rows = dev["records"]
    if dev["protocol"] == PROTOCOL:
        if not train_manifest.is_file():
            raise ValueError(
                f"incompatible paired protocols: {PROTOCOL} development manifest requires a "
                f"{PROTOCOL} train manifest, got none")
        manifest, identity["train_manifest_sha256"] = payload, digest
        if manifest["protocol"] != dev["protocol"]:
            raise ValueError(
                f"incompatible paired protocols: train manifest {manifest['protocol']!r} "
                f"differs from development manifest {dev['protocol']!r}")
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
