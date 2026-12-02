"""Online GPU photometric/sensor augmentation: masked rows, colour grounding, sensor slot.

Every test drives the same helper with an explicit generator, because the properties here are the
ones a compiled training step depends on: rows whose mask is off must come back as the *same
tensor values* (the clean-FM anchor is also the frozen reference's input), the draw layout must
not depend on the mask (whoever flips one row must not reshuffle the whole batch's draws), and a
colour-grounded instruction must never be desaturated. Small CPU tensors, no real model.
"""
from __future__ import annotations

import pytest
import torch

import ecsd.model as model
from ecsd.model import augment_perturbed_images, online_augmentation

B, CAMERAS, H, W = 4, 2, 3, 5

PLAIN = "put the cream cheese in the bowl"
COLOURED = "pick up the red mug"


def pixels(rows: int = B, seed: int = 0) -> torch.Tensor:
    """``(rows, 2, 3, H, W)`` float32 in ``[-1, 1]``, non-constant so every op moves it."""
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((rows, CAMERAS, 3, H, W), generator=generator) * 2.0 - 1.0


def augment(image: torch.Tensor, *, mask: torch.Tensor | None = None,
            protected: torch.Tensor | None = None, seed: int = 0) -> torch.Tensor:
    rows = image.shape[0]
    mask = torch.ones(rows, dtype=torch.bool) if mask is None else mask
    protected = torch.zeros(rows, dtype=torch.bool) if protected is None else protected
    return augment_perturbed_images(image, apply_mask=mask, color_protected=protected,
                                    generator=torch.Generator().manual_seed(seed))


def test_shape_dtype_and_range_are_preserved():
    image = pixels()
    out = augment(image, protected=torch.tensor([True, False, True, False]))
    assert out.shape == image.shape
    assert out.dtype == image.dtype
    assert torch.isfinite(out).all()
    assert out.min() >= -1.0
    assert out.max() <= 1.0
    assert not torch.equal(out, image)


def test_rows_with_the_mask_off_come_back_bit_for_bit():
    image = pixels()
    mask = torch.tensor([False, True, False, True])
    out = augment(image, mask=mask)
    assert torch.equal(out[~mask], image[~mask])
    assert not torch.equal(out[mask], image[mask])
    assert torch.equal(augment(image, mask=torch.zeros(B, dtype=torch.bool)), image)


def test_rows_are_augmented_from_their_own_parameters_only():
    image = pixels()
    whole = torch.ones(B, dtype=torch.bool)
    duplicated = image.clone()
    duplicated[1] = image[0]
    out = augment(duplicated, mask=whole)
    # one draw per row, not one scalar per batch: the same frame at another index moves differently
    assert not torch.equal(out[0], out[1])
    # row 0's parameters are its own: neither the other rows' pixels nor their mask can move it
    other = image.clone()
    other[1:] = pixels(B - 1, seed=7)
    assert torch.equal(out[0], augment(other, mask=torch.tensor([True, False, True, False]))[0])


def test_colour_protected_rows_get_exactly_a_saturation_of_one(monkeypatch):
    image = pixels()
    whole = torch.ones(B, dtype=torch.bool)
    protected = augment(image, mask=whole, protected=whole, seed=11)
    # same seed, same draws -- only the saturation range differs, so equality pins the factor to 1
    monkeypatch.setattr(model, "SATURATION", (1.0, 1.0))
    assert torch.equal(protected, augment(image, mask=whole, protected=whole, seed=11))


def test_saturation_protection_is_per_row(monkeypatch):
    image = pixels()
    whole = torch.ones(B, dtype=torch.bool)
    mixed_protection = torch.tensor([True, False, True, False])
    mixed = augment(image, mask=whole, protected=mixed_protection, seed=5)
    monkeypatch.setattr(model, "SATURATION", (1.0, 1.0))
    flat = augment(image, mask=whole, protected=mixed_protection, seed=5)
    assert torch.equal(mixed[mixed_protection], flat[mixed_protection])
    assert not torch.equal(mixed[~mixed_protection], flat[~mixed_protection])


def test_the_noise_reaches_the_agentview_camera_only(monkeypatch):
    assert model.NOISE_CAMERA == 0  # slot 0 of CAMERA_SLOTS, the wrist camera is slot 1
    image = pixels()
    whole = torch.ones(B, dtype=torch.bool)
    monkeypatch.setattr(model, "NOISE_SIGMA", 0.5)
    monkeypatch.setattr(model, "NOISE_PROB", 1.0)
    noisy = augment(image, mask=whole, seed=2)
    # NOISE_PROB only gates sigma, it never changes the draws consumed, so this is the same batch
    monkeypatch.setattr(model, "NOISE_PROB", 0.0)
    clean = augment(image, mask=whole, seed=2)
    torch.testing.assert_close(noisy[:, 1:], clean[:, 1:], rtol=0, atol=0)
    assert not torch.equal(noisy[:, :1], clean[:, :1])


def test_online_augmentation_marks_only_perturbed_rows_at_the_requested_rate():
    clean = torch.tensor([True, False, False, False, True, False])
    prompts = [PLAIN, COLOURED, PLAIN, COLOURED, PLAIN, COLOURED]
    assert online_augmentation(clean, prompts, 0.0, "cpu") is None
    torch.manual_seed(0)
    draws = [online_augmentation(clean, prompts, 0.4, "cpu") for _ in range(200)]
    assert not any(bool((draw.rows & clean).any()) for draw in draws)
    assert draws[0].color_protected.tolist() == [False, True, False, True, False, True]
    perturbed = int((~clean).sum())
    rate = sum(int(draw.rows.sum()) for draw in draws) / (len(draws) * perturbed)
    assert rate == pytest.approx(0.4, abs=0.05)


def test_a_drawn_augmentation_leaves_the_untouched_rows_alone():
    image = pixels()
    clean = torch.tensor([True, False, False, False])
    augmentation = online_augmentation(clean, [PLAIN] * B, 1.0, "cpu")
    out = augmentation(image)
    assert torch.equal(out[clean], image[clean])
    assert not torch.equal(out[~clean], image[~clean])
