"""Four fixed variants per demonstration, sampled independently of the worker layout."""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from aefd.data.cameras import sample_camera_perturbation
from aefd.data.render import ScenePerturbation, sample_background, sample_lighting

VARIANTS = 4
# Relative shares among the six visual interventions used on December 3.
SHARES = {"camera": 50, "lighting": 12, "background": 10, "sensor": 12, "appearance": 6, "combined": 5}
CATEGORIES = tuple(SHARES)
PROBABILITIES = np.array(list(SHARES.values())) / sum(SHARES.values())
APPEARANCE = {
    "brightness": (0.10, 0.25),
    "contrast": (0.10, 0.20),
    "saturation": (0.10, 0.20),
    "gamma": (0.10, 0.20),
}
SENSOR = {
    "gaussian_noise": ((0.005, 0.015), (0.015, 0.030)),
    "gaussian_blur": ((0.3, 0.7), (0.7, 1.2)),
    "jpeg": ((85, 95), (70, 85)),
}
COLOR_TERMS = frozenset(
    {
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "brown",
        "orange",
        "purple",
        "pink",
        "gray",
        "grey",
        "cyan",
        "magenta",
        "gold",
        "silver",
    }
)


def gamma_adjust(img: Image.Image, gamma: float) -> Image.Image:
    lut = [max(0, min(255, round(255 * ((n / 255.0) ** gamma)))) for n in range(256)]
    return img.point(lut * len(img.getbands()))


def tokens(text: str) -> set[str]:
    return {word.strip(".,;:!?\"'()").lower() for word in str(text).split()}


def apply_appearance_ops(images: Sequence[Image.Image], ops: Mapping[str, float]) -> list[Image.Image]:
    """Apply a sampled appearance spec to ``images`` (reusable across frames of one variant)."""
    out = []
    for original in images:
        img = original.convert("RGB")
        for op, value in ops.items():
            factor = float(value)
            if op == "brightness":
                img = ImageEnhance.Brightness(img).enhance(factor)
            elif op == "contrast":
                img = ImageEnhance.Contrast(img).enhance(factor)
            elif op == "saturation":
                img = ImageEnhance.Color(img).enhance(factor)
            elif op == "gamma":
                img = gamma_adjust(img, factor)
            else:
                raise ValueError(f"unknown appearance op: {op}")
        out.append(img)
    return out


def apply_sensor_ops(
    images: Sequence[Image.Image],
    ops: Mapping[str, float | int],
    rng: np.random.Generator,
) -> list[Image.Image]:
    """Apply a sampled sensor spec to ``images`` (fresh Gaussian noise per frame)."""
    out = []
    for original in images:
        img = original.convert("RGB")
        for op, value in ops.items():
            if op == "gaussian_noise":
                arr = np.asarray(img, dtype=np.float32) / 255.0
                noise = rng.normal(0.0, float(value), size=arr.shape)
                img = Image.fromarray(np.uint8(np.clip(np.rint((arr + noise) * 255.0), 0, 255)), "RGB")
            elif op == "gaussian_blur":
                img = img.filter(ImageFilter.GaussianBlur(radius=float(value)))
            elif op == "jpeg":
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=int(value))
                buf.seek(0)
                with Image.open(buf) as decoded:
                    img = decoded.convert("RGB")
            else:
                raise ValueError(f"unknown sensor op: {op}")
        out.append(img)
    return out


@dataclass(frozen=True)
class Variant:
    category: str
    severity: str
    scene: ScenePerturbation | None
    effect: str | None
    ops: dict

    def apply(self, images: tuple[np.ndarray, np.ndarray], rng: np.random.Generator):
        if self.effect is None:
            return images
        if self.effect == "sensor":
            (front,) = apply_sensor_ops([Image.fromarray(images[0])], self.ops, rng)
            return np.asarray(front), images[1]
        if self.effect == "appearance":
            changed = apply_appearance_ops([Image.fromarray(x) for x in images], self.ops)
            return tuple(np.asarray(x) for x in changed)
        raise ValueError(f"unknown effect {self.effect}")


def sample_variant(rng: np.random.Generator, prompt: str, camera_args) -> Variant:
    category = str(rng.choice(CATEGORIES, p=PROBABILITIES))
    severity = "mild" if rng.random() < 0.7 else "moderate"
    physical, effect = category, None
    if category == "combined":
        physical = str(rng.choice(["camera", "lighting", "background"]))
        effect = "sensor" if rng.random() < 0.4 else "appearance"
    elif category in ("sensor", "appearance"):
        physical, effect = None, category

    scene = None
    if physical == "camera":
        scene = sample_camera_perturbation(rng, *camera_args)
    elif physical == "lighting":
        scene = sample_lighting(rng, severity)
    elif physical == "background":
        scene = sample_background(rng, severity)

    ops = {}
    if effect == "sensor":
        name = str(rng.choice(list(SENSOR), p=[0.50, 0.35, 0.15]))
        value = rng.uniform(*SENSOR[name][severity == "moderate"])
        ops[name] = round(value) if name == "jpeg" else value
    if effect == "appearance":
        protected = bool(tokens(prompt) & COLOR_TERMS)
        choices = [name for name in APPEARANCE if not (protected and name == "saturation")]
        for name in rng.choice(choices, size=rng.integers(1, 3), replace=False):
            width = APPEARANCE[name][not protected and severity == "moderate"]
            ops[str(name)] = 1.0 + float(rng.choice([-1, 1])) * rng.uniform(0.04, width)
    return Variant(category, severity, scene, effect, ops)
