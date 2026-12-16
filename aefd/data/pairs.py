"""Which observation perturbation a paired sample gets, how strong, and whether it happened.

One rule decides everything here: the two branches of a pair share **one physical state and
one action chunk**, and they differ only in what the camera sees. So this module never moves
anything physical, never touches the action labels, and never rewrites the instruction.

Two families, and they are built in different places:

* ``camera`` / ``lighting`` / ``background`` are **re-renders** of the same MuJoCo state
  (``aefd.data.render``). They need the simulator, so this module returns a
  :class:`~aefd.data.render.ScenePerturbation` *request* and the caller applies it around one
  render. Measured at 224 px, mild: camera 7.8-15.5 MAE, lighting 8.2-11.3, background 19-32.
* ``sensor`` / ``appearance`` are image-domain ops on the recorded frame, applied here.

``combined`` is one of each, because a re-render alone and a codec artefact alone are two
different failure modes and LIBERO-plus scores them on separate tracks.

There is no ``clean`` draw. A paired step already carries a clean branch, so an identity
"perturbation" pays a second forward for a zero target. The previous codebase drew one anyway
and, worse, drew ``language`` for 45% of samples with no usable paraphrase, silently emitting
identity pairs while reporting a 100% perturbation rate. Both failure modes are counted here
rather than assumed away: :meth:`PairedPerturbationSampler.stats` reports the realised
``effective_rate``, and a pair that did not change is a bug to look at, not a statistic.
"""

from __future__ import annotations

import io
import logging
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from aefd.data.render import RENDER_CATEGORIES, ScenePerturbation, sample_perturbation

LOG = logging.getLogger(__name__)

#: Categories this module can build itself, given the recorded frames.
IMAGE_CATEGORIES = ("sensor", "appearance")

DEFAULT_CONFIG: dict[str, Any] = {
    # Shares of the *perturbed* samples. Camera is the primary axis: it is the track where
    # the policy actually collapses (LIBERO-plus Camera Viewpoints 70.8-74.6% against 98% on
    # lighting/background), and the only track where training on paired camera re-renders
    # ever moved anything (+2.75 pt, p = 0.079).
    "category_probs": {
        "camera": 0.50,
        "lighting": 0.12,
        "background": 0.10,
        "sensor": 0.12,
        "appearance": 0.06,
        "combined": 0.05,
    },
    "severity_probs": {"mild": 0.70, "moderate": 0.30},
    # Appearance is a signed deviation with a floor: a draw from [0.95, 1.05] lands near 1.0
    # often enough to produce a frame that differs by less than the JPEG re-encode noise, i.e.
    # a second forward that trains nothing. ``protect_color_grounding`` keeps a colour word in
    # the instruction from becoming a lie: a saturation shift on "the red mug" changes the
    # label's referent, so saturation is dropped and the severity capped at mild.
    "appearance": {
        "brightness": {"mild": [0.90, 1.10], "moderate": [0.75, 1.25]},
        "contrast": {"mild": [0.90, 1.10], "moderate": [0.80, 1.20]},
        "saturation": {"mild": [0.90, 1.10], "moderate": [0.80, 1.20]},
        "gamma": {"mild": [0.90, 1.10], "moderate": [0.80, 1.20]},
        "max_ops": 2,
        "protect_color_grounding": True,
        "floor": 0.04,
    },
    "sensor": {
        "type_probs": {"gaussian_noise": 0.50, "gaussian_blur": 0.35, "jpeg": 0.15},
        "gaussian_noise": {"mild": [0.005, 0.015], "moderate": [0.015, 0.030]},
        "gaussian_blur": {"mild": [0.3, 0.7], "moderate": [0.7, 1.2]},
        "jpeg": {"mild": [85, 95], "moderate": [70, 85]},
    },
    "combined": {"sensor_prob": 0.40, "appearance_prob": 0.60},
    # Passed straight to ``render.sample_perturbation``; kept out of this file so the
    # magnitudes stay next to the measurement that justifies them.
    "render": {},
    "seed": None,
}

COLOR_TERMS = frozenset({
    "red", "blue", "green", "yellow", "black", "white", "brown", "orange",
    "purple", "pink", "gray", "grey", "cyan", "magenta", "gold", "silver",
})


@dataclass
class PairedExample:
    """One perturbed observation: a render request, an image, or both.

    ``images`` is ``None`` when a re-render is required; the caller renders ``render`` at the
    sample's own physical state and must render the clean branch through the same renderer
    (identity perturbation), because a MuJoCo re-render at the *original* camera pose already
    differs from the recorded LeRobot frame by MAE 3.34-4.22 -- 30-50% of a mild camera
    perturbation. Mixing a recorded clean branch with a rendered perturbed one puts that gap
    inside the pair.
    """

    category: str
    severity: str
    applied: tuple[str, ...] = ()
    render: ScenePerturbation | None = None
    images: list[Image.Image] | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def needs_render(self) -> bool:
        return self.render is not None

    def describe(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity,
            "applied": list(self.applied),
            "render": None if self.render is None else self.render.as_dict(),
            "detail": self.detail,
        }


def choose(rng: np.random.Generator, weights: Mapping[str, float]) -> str:
    labels = list(weights)
    return str(rng.choice(labels, p=np.array([float(weights[x]) for x in labels])))


def uniform(rng: np.random.Generator, bounds: Sequence[float]) -> float:
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def signed_magnitude(rng: np.random.Generator, bounds: Sequence[float], floor: float) -> float:
    """A deviation from 1.0 whose distance from 1.0 has a floor.

    ``bounds`` is [low, high] straddling 1.0 (e.g. [0.90, 1.10]). Drawing uniformly from it
    puts a fifth of the mass within 0.02 of 1.0, which is how a perturbation silently becomes
    a no-op; this picks a side with the side's own probability mass and a magnitude in
    [floor, that side's span].
    """
    low, high = float(bounds[0]), float(bounds[1])
    below, above = 1.0 - low, high - 1.0
    if below <= floor and above <= floor:
        raise ValueError(f"appearance range {bounds} has no room above the floor {floor}")
    if below <= floor:
        side = 1.0
    elif above <= floor:
        side = -1.0
    else:
        side = -1.0 if rng.random() < below / (below + above) else 1.0
    return 1.0 + side * uniform(rng, (floor, below if side < 0 else above))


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


class PairedPerturbationSampler:
    """Draws the perturbation for one sample and counts what was really built.

    ``renderer=False`` is the honest way to say "this worker has no simulator": the re-render
    mass is redistributed onto the image categories and counted under
    ``fallback/no_renderer``. It is never silently absorbed, because a run whose camera mass
    quietly became sensor noise looks like it trained camera robustness and did not.
    """

    #: Keys whose value is a complete distribution: replacing it must not leave the default
    #: categories behind. Merging these was a real bug -- a config that set camera 0.9 and
    #: sensor 0.05 kept the five default categories and summed to 1.28.
    _REPLACE = ("category_probs", "severity_probs")

    def __init__(self, config: Any = None, *, seed: int | None = None):
        self.cfg = deepcopy(DEFAULT_CONFIG)
        for key, value in dict(config or {}).items():
            if key in self._REPLACE:
                self.cfg[key] = dict(value)
            elif key in self.cfg and isinstance(self.cfg[key], dict) and isinstance(value, Mapping):
                self.cfg[key].update(value)
            else:
                self.cfg[key] = value
        self.check_probs()
        if seed is None:
            seed = self.cfg["seed"]
        if seed is None:
            seed = int(np.random.randint(0, 2**32 - 1))
        rank = int(os.environ.get("RANK", "0"))
        self.seed = (int(seed) + rank * 1_000_003) % (2**63 - 1)
        self.rng = np.random.default_rng(self.seed)
        self.counts: Counter[str] = Counter()
        self.fallbacks: Counter[str] = Counter()
        self.effective = 0
        self.drawn = 0
        self.prepaired = 0

    # -- config ------------------------------------------------------------
    def check_probs(self) -> None:
        probs = {k: float(v) for k, v in self.cfg["category_probs"].items()}
        unknown = set(probs) - set(RENDER_CATEGORIES) - set(IMAGE_CATEGORIES) - {"combined"}
        if unknown:
            raise ValueError(
                f"unknown perturbation categories: {sorted(unknown)}. Implemented: "
                f"{sorted(RENDER_CATEGORIES + IMAGE_CATEGORIES + ('combined',))}. "
                "Physical-state perturbations are not an image transform (they need new "
                "action labels) and language rewrites are out of scope for this codebase."
            )
        if any(v < 0 for v in probs.values()):
            raise ValueError(f"negative category probability in {probs}")
        total = sum(probs.values())
        if total <= 0:
            raise ValueError(f"perturbation.category_probs sums to {total}")
        # The frozen table reserves 5% for language, which this codebase does not implement
        # (the verified paraphrase bank resolves to 0 usable rewrites). Rather than move that
        # mass into one category by hand, the declared shares are renormalised and the
        # declared sum is reported, so the log says what was actually drawn.
        self.declared_sum = total
        self.category_probs = {k: v / total for k, v in probs.items()}
        if abs(total - 1.0) > 1e-6:
            LOG.info(
                "perturbation shares sum to %.4f; renormalised over the implemented "
                "categories (%s)", total, ", ".join(f"{k}={v:.3f}" for k, v in self.category_probs.items())
            )
        if self.category_probs.get("camera", 0.0) == 0.0:
            LOG.warning("perturbation.category_probs.camera = 0: the primary axis is off")

    def realisable(self, *, renderer: bool) -> dict[str, float]:
        """The distribution over categories this worker can actually build, normalised.

        Dropping the render mass without renormalising is what makes a draw fail on a
        probability vector that no longer sums to 1 -- and, worse, would silently shrink the
        perturbation rate if it did not.
        """
        if renderer:
            return dict(self.category_probs)
        blocked = set(RENDER_CATEGORIES) | {"combined"}
        kept = {k: v for k, v in self.category_probs.items() if k not in blocked}
        total = sum(kept.values())
        if total <= 0:
            raise RuntimeError("no realisable perturbation category for this worker")
        return {k: v / total for k, v in kept.items()}

    # -- image-domain ops --------------------------------------------------
    def appearance(self, images: list[Image.Image], instruction: str, severity: str):
        floor = float(self.cfg["appearance"]["floor"])
        colour_critical = bool(tokens(instruction) & COLOR_TERMS) and bool(
            self.cfg["appearance"]["protect_color_grounding"]
        )
        actual = "mild" if colour_critical else severity
        options = ["brightness", "contrast", "saturation", "gamma"]
        if colour_critical:
            options.remove("saturation")
        n_ops = int(self.rng.integers(1, min(int(self.cfg["appearance"]["max_ops"]), len(options)) + 1))
        ops = [str(op) for op in self.rng.choice(options, n_ops, replace=False)]
        values = {
            op: signed_magnitude(self.rng, self.cfg["appearance"][op][actual], floor) for op in ops
        }
        out = apply_appearance_ops(images, values)
        return out, {"ops": values, "color_protected": colour_critical, "effective_severity": actual}

    def sensor(self, images: list[Image.Image], severity: str):
        cfg = self.cfg["sensor"]
        op = choose(self.rng, cfg["type_probs"])
        value: float | int = uniform(self.rng, cfg[op][severity])
        if op == "jpeg":
            value = round(value)
        out = apply_sensor_ops(images, {op: value}, self.rng)
        return out, {"ops": {op: value}, "effective_severity": severity}

    def apply_image_ops(self, images: Sequence[Image.Image], example: PairedExample) -> list[Image.Image]:
        """Apply the image-domain portion of a sampled ``PairedExample`` to ``images``."""
        ops = example.detail.get("ops") or {}
        if "sensor" in example.applied:
            return apply_sensor_ops(images, ops, self.rng)
        if "appearance" in example.applied:
            return apply_appearance_ops(images, ops)
        return [img.convert("RGB") for img in images]

    # -- one draw ----------------------------------------------------------
    def sample(
        self,
        images: Sequence[Image.Image],
        instruction: str = "",
        *,
        renderer: bool = True,
    ) -> PairedExample:
        """Draw one perturbation for a sample whose clean frames are ``images``.

        With ``renderer=True`` the result may ask for a re-render (``example.needs_render``);
        otherwise it is always an image transform, and the redistribution is counted.
        """
        weights = self.realisable(renderer=renderer)
        if not weights:
            raise RuntimeError("no realisable perturbation category for this worker")
        category = choose(self.rng, weights)
        severity = choose(self.rng, self.cfg["severity_probs"])
        render_cfg = dict(self.cfg["render"])
        render_cfg["severity_probs"] = {severity: 1.0}
        self.drawn += 1
        self.counts[category] += 1

        if category in RENDER_CATEGORIES:
            request = sample_perturbation(self.rng, render_cfg, category=category, severity=severity)
            return PairedExample(category=category, severity=request.severity,
                                 applied=(category,), render=request)

        if category == "combined":
            render_name = str(self.rng.choice(list(RENDER_CATEGORIES)))
            request = sample_perturbation(self.rng, render_cfg, category=render_name, severity=severity)
            image_op = choose(self.rng, {
                "sensor": float(self.cfg["combined"]["sensor_prob"]),
                "appearance": float(self.cfg["combined"]["appearance_prob"]),
            })
            if image_op == "sensor":
                out, detail = self.sensor(list(images), severity)
            else:
                out, detail = self.appearance(list(images), instruction, severity)
            if images:
                self.note_effective(images, out)
            return PairedExample(category="combined", severity=severity,
                                 applied=(render_name, image_op), render=request,
                                 images=out, detail=detail)

        out, detail = (self.sensor(list(images), severity) if category == "sensor"
                       else self.appearance(list(images), instruction, severity))
        if images:
            self.note_effective(images, out)
        return PairedExample(category=category, severity=severity, applied=(category,),
                             images=out, detail=detail)

    def note_effective(self, before: Sequence[Image.Image], after: Sequence[Image.Image]) -> None:
        changed = any(
            a.size != b.size or not np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
            for a, b in zip(before, after, strict=False)
        )
        if changed:
            self.effective += 1
        else:
            self.fallbacks["identity"] += 1

    def note_prepaired(self, category: str, severity: str = "unknown") -> None:
        """Record a pair that a renderer already built (the offline cache path)."""
        self.prepaired += 1
        self.drawn += 1
        self.effective += 1
        self.counts[str(category)] += 1

    # -- metrics -----------------------------------------------------------
    def stats(self, *, renderer: bool = True) -> dict[str, Any]:
        drawn = self.drawn or 1
        blocked = set() if renderer else set(RENDER_CATEGORIES) | {"combined"}
        realisable = sum(v for k, v in self.category_probs.items() if k not in blocked)
        return {
            "drawn": self.drawn,
            "prepaired": self.prepaired,
            "effective_rate": self.effective / drawn,
            "by_category": {k: v / drawn for k, v in sorted(self.counts.items())},
            "redistributed_mass": round(1.0 - realisable, 6),
            "declared_sum": self.declared_sum,
            "fallback": dict(self.fallbacks),
            "seed": self.seed,
        }
