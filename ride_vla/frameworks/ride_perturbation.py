"""Task-preserving paired perturbations for RIDE-VLA / ECSD.

This module is deliberately independent of the VLM/action head.  It changes only
camera appearance or wording, never image geometry, robot state, or action labels.
It does *not* claim that arbitrary augmentation is semantically safe: verified
language candidates and conservative visual magnitudes are required.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

LOG = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "category_probs": {
        "clean": 0.15,
        "appearance": 0.25,
        "sensor": 0.15,
        "language": 0.20,
        "combined": 0.25,
    },
    "severity_probs": {"mild": 0.70, "moderate": 0.30},
    "appearance": {
        "brightness": {"mild": [0.90, 1.10], "moderate": [0.75, 1.25]},
        "contrast": {"mild": [0.90, 1.10], "moderate": [0.80, 1.20]},
        "saturation": {"mild": [0.95, 1.05], "moderate": [0.85, 1.15]},
        "gamma": {"mild": [0.95, 1.05], "moderate": [0.85, 1.15]},
        "max_ops": 2,
        "protect_color_grounding": True,
    },
    "sensor": {
        "type_probs": {"gaussian_noise": 0.50, "gaussian_blur": 0.35, "jpeg": 0.15},
        "gaussian_noise": {"mild": [0.005, 0.015], "moderate": [0.015, 0.030]},
        "gaussian_blur": {"mild": [0.3, 0.7], "moderate": [0.7, 1.2]},
        "jpeg": {"mild": [85, 95], "moderate": [70, 85]},
    },
    "combined": {"appearance_prob": 0.60, "sensor_prob": 0.40},
    "language": {"verified_only": True, "allow_legacy_unverified": False},
    "seed": None,
}

COLOR_TERMS = frozenset({
    "red", "blue", "green", "yellow", "black", "white", "brown", "orange",
    "purple", "pink", "gray", "grey", "cyan", "magenta", "gold", "silver",
})
# A backstop only; semantic equivalence must be checked by the bank curator.
SPATIAL_CONTRASTS = (
    ("left", "right"), ("above", "below"), ("front", "behind"),
    ("inside", "outside"), ("before", "after"), ("clockwise", "counterclockwise"),
    ("open", "closed"),
)


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", s.lower()))


def _guard_rewrite(original: str, rewritten: str) -> bool:
    """Reject obvious attribute/number/direction contradictions (not a verifier)."""
    a, b = _tokens(original), _tokens(rewritten)
    if (a & COLOR_TERMS) != (b & COLOR_TERMS):
        return False
    nums_a = set(re.findall(r"\b\d+(?:\.\d+)?\b", original))
    nums_b = set(re.findall(r"\b\d+(?:\.\d+)?\b", rewritten))
    if nums_a != nums_b:
        return False
    for lhs, rhs in SPATIAL_CONTRASTS:
        if bool(lhs in a) != bool(lhs in b) or bool(rhs in a) != bool(rhs in b):
            return False
    if bool("not" in a) != bool("not" in b):
        return False
    return True


def _merge_known(dst: dict[str, Any], src: Mapping, prefix: str = "") -> None:
    for key, value in src.items():
        if key not in dst:
            raise ValueError(f"Unknown perturbation config key: {prefix}{key}")
        if isinstance(dst[key], dict):
            if not isinstance(value, Mapping):
                raise ValueError(f"{prefix}{key} must be a mapping")
            _merge_known(dst[key], value, f"{prefix}{key}.")
        else:
            dst[key] = value


def _to_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    # OmegaConf DictConfig is used by StarVLA; do not require it in test/runtime module.
    try:
        from omegaconf import OmegaConf
        out = OmegaConf.to_container(config, resolve=True)
        if isinstance(out, dict):
            return out
    except ImportError:
        pass
    raise TypeError("perturbation config must be a mapping or OmegaConf DictConfig")


def _check_probs(probs: Mapping[str, float], label: str) -> None:
    values = [float(v) for v in probs.values()]
    if not values or any(not np.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"{label}: probabilities must be finite and nonnegative")
    if not np.isclose(sum(values), 1.0, atol=1e-6):
        raise ValueError(f"{label}: probabilities must add to 1, got {sum(values)}")


def _validate_config(cfg: dict[str, Any]) -> None:
    _check_probs(cfg["category_probs"], "category_probs")
    _check_probs(cfg["severity_probs"], "severity_probs")
    _check_probs(cfg["sensor"]["type_probs"], "sensor.type_probs")
    combined_weights = [float(cfg["combined"]["appearance_prob"]),
                        float(cfg["combined"]["sensor_prob"])]
    if (any(not np.isfinite(w) or w < 0 for w in combined_weights)
            or not np.isclose(sum(combined_weights), 1.0, atol=1e-6)):
        raise ValueError("combined visual subtype probabilities must be nonnegative and add to 1")
    if not 1 <= int(cfg["appearance"]["max_ops"]) <= 4:
        raise ValueError("appearance.max_ops must be from 1 to 4")
    for group, transforms in (("appearance", ("brightness", "contrast", "saturation", "gamma")),
                              ("sensor", ("gaussian_noise", "gaussian_blur", "jpeg"))):
        for transform in transforms:
            for severity in ("mild", "moderate"):
                bounds = cfg[group][transform][severity]
                if len(bounds) != 2 or not all(np.isfinite(float(v)) for v in bounds):
                    raise ValueError(f"Invalid bounds for {group}.{transform}.{severity}")
                if float(bounds[0]) > float(bounds[1]):
                    raise ValueError(f"Inverted bounds for {group}.{transform}.{severity}")
                if float(bounds[0]) <= 0 and transform != "gaussian_noise":
                    raise ValueError(f"{group}.{transform} requires positive bounds")
    if cfg["language"]["verified_only"] is False and cfg["language"]["allow_legacy_unverified"] is False:
        raise ValueError("Disable verified_only only with explicit allow_legacy_unverified: true")


class VerifiedParaphraseBank:
    """Consume manually verified instruction rewrites; never silently certify a raw bank.

    Accepts either:
      {"original": [{"text": "paraphrase", "verified": true}]}
    or {"entries": {"original": [{...}]}, "version": 1}.
    Legacy lists of strings are ignored unless explicitly trusted by configuration.
    """

    def __init__(self, source: Any = None, *, verified_only: bool = True,
                 allow_legacy_unverified: bool = False):
        self.entries: dict[str, list[str]] = {}
        self.audit = Counter()
        if source is None or source == "":
            return
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Paraphrase bank not found: {path}")
            with path.open(encoding="utf-8") as f:
                source = json.load(f)
        if not isinstance(source, Mapping):
            raise ValueError("Paraphrase bank must be a JSON object")
        data = source.get("entries", source)
        if not isinstance(data, Mapping):
            raise ValueError("Paraphrase bank entries must be a mapping")
        for original, raw in data.items():
            if not isinstance(original, str):
                continue
            if isinstance(raw, Mapping):
                raw = raw.get("paraphrases", raw.get("candidates", []))
            if not isinstance(raw, list):
                self.audit["malformed_entries"] += 1
                continue
            approved: list[str] = []
            for candidate in raw:
                self.audit["candidates_seen"] += 1
                if isinstance(candidate, str):
                    text = candidate
                    verified = False
                elif isinstance(candidate, Mapping):
                    text = candidate.get("text", "")
                    verified = candidate.get("verified") is True
                else:
                    self.audit["invalid_candidate"] += 1
                    continue
                if not isinstance(text, str) or not text.strip() or text.strip() == original.strip():
                    self.audit["empty_or_identity"] += 1
                    continue
                if verified_only and not verified and not allow_legacy_unverified:
                    self.audit["unverified_skipped"] += 1
                    continue
                if not _guard_rewrite(original, text):
                    self.audit["guard_rejected"] += 1
                    continue
                if text not in approved:
                    approved.append(text)
                    self.audit["accepted"] += 1
            if approved:
                self.entries[original.strip()] = approved

    def choices(self, original: str) -> list[str]:
        return self.entries.get(original.strip(), [])

    @property
    def count(self) -> int:
        return sum(map(len, self.entries.values()))


@dataclass
class PairedExample:
    teacher_images: list[Image.Image]
    student_images: list[Image.Image]
    teacher_instruction: str
    student_instruction: str
    metadata: dict[str, Any]


def _choose(rng: np.random.Generator, weights: Mapping[str, float]) -> str:
    labels = list(weights)
    return str(rng.choice(labels, p=np.array([float(weights[x]) for x in labels])))


def _sample_range(rng: np.random.Generator, bounds: list[float]) -> float:
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def _gamma_adjust(img: Image.Image, gamma: float) -> Image.Image:
    # Pixel-domain gamma curve.  Do not modify spatial coordinates.
    lut = [max(0, min(255, round(255 * ((n / 255.0) ** gamma)))) for n in range(256)]
    return img.point(lut * len(img.getbands()))


class PairedPerturbationSampler:
    def __init__(self, config: Any = None, *, paraphrase_bank: Any = None):
        cfg = deepcopy(DEFAULT_CONFIG)
        _merge_known(cfg, _to_dict(config))
        _validate_config(cfg)
        self.cfg = cfg
        rank = int(os.environ.get("RANK", "0"))
        seed = cfg["seed"]
        if seed is None:
            # Honors np.random.seed set by the trainer, then differentiates DDP ranks.
            seed = int(np.random.randint(0, 2**32 - 1))
        self.seed = (int(seed) + rank * 1_000_003) % (2**63 - 1)
        self.rng = np.random.default_rng(self.seed)
        lang_cfg = cfg["language"]
        self.bank = VerifiedParaphraseBank(
            paraphrase_bank,
            verified_only=bool(lang_cfg["verified_only"]),
            allow_legacy_unverified=bool(lang_cfg["allow_legacy_unverified"]),
        )
        self.stats = Counter()
        if self.bank.count == 0 and (cfg["category_probs"]["language"] or cfg["category_probs"]["combined"]):
            LOG.warning("No verified paraphrases loaded: language perturbations will fall back to original text. "
                        "Inspect perturbation stats; legacy string-only bank entries are not automatically trusted.")

    def _appearance(self, images: list[Image.Image], instruction: str, severity: str):
        color_critical = bool(_tokens(instruction) & COLOR_TERMS)
        actual_severity = "mild" if color_critical and self.cfg["appearance"]["protect_color_grounding"] else severity
        options = ["brightness", "contrast", "saturation", "gamma"]
        if color_critical and self.cfg["appearance"]["protect_color_grounding"]:
            options.remove("saturation")
        max_ops = min(int(self.cfg["appearance"]["max_ops"]), len(options))
        n_ops = int(self.rng.integers(1, max_ops + 1))
        ops = list(self.rng.choice(options, n_ops, replace=False))
        values = {op: _sample_range(self.rng, self.cfg["appearance"][op][actual_severity]) for op in ops}
        outputs = []
        for original in images:
            img = original.convert("RGB")
            for op, value in values.items():
                if op == "brightness":
                    img = ImageEnhance.Brightness(img).enhance(value)
                elif op == "contrast":
                    img = ImageEnhance.Contrast(img).enhance(value)
                elif op == "saturation":
                    img = ImageEnhance.Color(img).enhance(value)
                elif op == "gamma":
                    img = _gamma_adjust(img, value)
            outputs.append(img)
        return outputs, {"ops": values, "color_protected": color_critical,
                         "effective_severity": actual_severity}

    def _sensor(self, images: list[Image.Image], severity: str):
        cfg = self.cfg["sensor"]
        op = _choose(self.rng, cfg["type_probs"])
        val = _sample_range(self.rng, cfg[op][severity])
        if op == "jpeg":
            val = int(round(val))
        outputs = []
        for original in images:
            img = original.convert("RGB")
            if op == "gaussian_noise":
                arr = np.asarray(img, dtype=np.float32) / 255.0
                noise = self.rng.normal(0.0, val, size=arr.shape)
                pixels = np.uint8(np.clip(np.rint((arr + noise) * 255.0), 0, 255))
                img = Image.fromarray(pixels, "RGB")
            elif op == "gaussian_blur":
                img = img.filter(ImageFilter.GaussianBlur(radius=val))
            elif op == "jpeg":
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=val)
                buf.seek(0)
                with Image.open(buf) as decoded:
                    img = decoded.convert("RGB")
            outputs.append(img)
        return outputs, {"ops": {op: val}, "effective_severity": severity}

    def sample(self, images: list[Image.Image], instruction: str) -> PairedExample:
        if not images or any(not isinstance(img, Image.Image) for img in images):
            raise ValueError("images must be a nonempty list of PIL Images")
        if not isinstance(instruction, str):
            raise TypeError("instruction must be a string")
        category = _choose(self.rng, self.cfg["category_probs"])
        severity = _choose(self.rng, self.cfg["severity_probs"])
        visual_type = category
        if category == "combined":
            visual_type = _choose(self.rng, {
                "appearance": self.cfg["combined"]["appearance_prob"],
                "sensor": self.cfg["combined"]["sensor_prob"],
            })
        if category in {"clean", "language"}:
            student_images = [img.copy() for img in images]
            params: dict[str, Any] = {"ops": {}, "effective_severity": None}
        elif visual_type == "appearance":
            student_images, params = self._appearance(images, instruction, severity)
        elif visual_type == "sensor":
            student_images, params = self._sensor(images, severity)
        else:
            raise RuntimeError(f"Unexpected visual category: {category}")

        student_instruction = instruction
        language_applied = False
        fallback_reason = None
        if category in {"language", "combined"}:
            choices = self.bank.choices(instruction)
            if choices:
                student_instruction = str(self.rng.choice(choices))
                language_applied = True
            else:
                fallback_reason = "no_verified_paraphrase"
        visual_applied = category in {"appearance", "sensor", "combined"}
        if visual_applied and language_applied:
            effective_category = "combined"
        elif visual_applied:
            effective_category = visual_type
        elif language_applied:
            effective_category = "language"
        else:
            effective_category = "clean"
        meta = {
            "sampled_category": category,
            "effective_category": effective_category,
            "visual_type": visual_type if visual_applied else None,
            "severity": severity if visual_applied else None,
            "language_applied": language_applied,
            "visual_applied": visual_applied,
            "language_fallback_reason": fallback_reason,
            "num_images": len(images),
            "parameters": params,
        }
        self.stats[f"requested/{category}"] += 1
        self.stats[f"effective/{effective_category}"] += 1
        if fallback_reason:
            self.stats[f"fallback/{fallback_reason}"] += 1
        return PairedExample(
            teacher_images=images,
            student_images=student_images,
            teacher_instruction=instruction,
            student_instruction=student_instruction,
            metadata=meta,
        )

    def sample_batch(self, batch_images: list[list[Image.Image]],
                     instructions: list[str]) -> list[PairedExample]:
        if len(batch_images) != len(instructions):
            raise ValueError("batch_images and instructions must be aligned")
        return [self.sample(images, ins) for images, ins in zip(batch_images, instructions)]

    def stats_dict(self) -> dict[str, int]:
        return dict(self.stats)
