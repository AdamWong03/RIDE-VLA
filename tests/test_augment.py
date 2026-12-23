import torch

from aefd.model import Prompts
from aefd.objective import augment, prepare_batch
from aefd.recipe import Arm


def test_clean_rows_are_exact_and_protected_grays_do_not_get_wrist_noise():
    image = torch.rand(64, 1, 1, 8, 8).expand(64, 2, 3, 8, 8) * 2 - 1
    apply = torch.arange(64) >= 10
    output = augment(image, apply, torch.ones_like(apply), torch.Generator().manual_seed(42))
    assert torch.equal(output[:10], image[:10])
    assert not torch.equal(output[10:], image[10:])
    assert output.abs().max() <= 1
    assert torch.equal(output[:, 1, 0], output[:, 1, 2])
    assert not torch.equal(output[10:, 0, 0], output[10:, 0, 2])


def test_protection_removes_only_saturation():
    image = torch.rand(4, 2, 3, 8, 8)
    apply = torch.ones(4, dtype=torch.bool)

    def transform(protected):
        return augment(image, apply, protected, torch.Generator().manual_seed(8))

    result = transform(torch.tensor([False, True, False, True]))
    baseline = transform(torch.zeros_like(apply))
    assert torch.equal(result[::2], baseline[::2])
    assert not torch.equal(result[1::2], baseline[1::2])


def test_both_teacher_arms_share_the_exact_fm_inputs_after_online_augmentation():
    bank = Prompts(torch.arange(12).view(2, 6), torch.ones(2, 6, dtype=torch.bool), torch.tensor([False, True]))
    rows = torch.arange(8)
    raw = {
        "images": torch.full((8, 2, 3, 12, 12), 120, dtype=torch.uint8),
        "reference": torch.full((8, 2, 3, 12, 12), 255, dtype=torch.uint8),
        "clean": rows < 2,
        "task": rows % 2,
        "actions": torch.ones(8, 10, 7),
    }
    raw["images"][:2] = 255
    fm, direct, same = [
        prepare_batch(raw, bank, arm, torch.Generator().manual_seed(42))
        for arm in (Arm.FM, Arm.DIRECT_VEL, Arm.SAME_VIEW)
    ]
    assert fm.teacher is None
    assert same.teacher is same.student
    assert direct.teacher.tokens is direct.student.tokens
    assert direct.teacher.mask is direct.student.mask
    assert torch.all(direct.teacher.pixels == 1)
    assert fm.augmented.any()
    assert not (fm.augmented & fm.clean).any()
    assert torch.equal(fm.student.pixels[:2], direct.teacher.pixels[:2])
    assert torch.equal(fm.student.pixels, direct.student.pixels)
    assert torch.equal(fm.student.pixels, same.student.pixels)
    assert torch.all(fm.actions[..., 7:] == 0)
    assert fm.actions.shape == (8, 10, 32)
