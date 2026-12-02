"""The objective: the two loss terms, the weight ramp, and what the AEFD term is allowed to do.

Pure tensor tests. A real pi0.5 is 3.6b parameters; what is under test here is the arithmetic the
trainer applies to the two velocities the model produces.
"""
import itertools

import numpy as np
import pytest
import torch

from ecsd.train import (
    StepTerms,
    aefd_row_loss,
    aefd_weight,
    demo_row_loss,
    flow_terms,
    is_expert_param,
    sample_clean_mask,
    step_metrics,
    step_terms,
    student_view,
    total_row_loss,
)

B, H, A = 3, 8, 32


def randn(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def test_weight_ramp_is_the_recipe_constant_at_zero_warmup():
    """docs §4: the recipe trains at the calibrated weight from step 0, the LR does the warming."""
    assert aefd_weight(0, weight=0.35, warmup=0) == pytest.approx(0.35)
    assert aefd_weight(10_000, weight=0.35, warmup=0) == pytest.approx(0.35)


def test_weight_ramp_endpoints_and_monotonicity():
    values = [aefd_weight(step, weight=0.2, warmup=1000) for step in range(0, 1001, 10)]
    assert values[0] == pytest.approx(0.0)
    assert values[-1] == pytest.approx(0.2)
    assert all(later >= earlier for earlier, later in itertools.pairwise(values))
    assert aefd_weight(500, weight=0.2, warmup=1000) == pytest.approx(0.1)
    assert aefd_weight(30_000, weight=0.2, warmup=1000) == pytest.approx(0.2)


@pytest.mark.parametrize(("name", "expert"), [
    ("action_in_proj.weight", True),
    ("action_out_proj.bias", True),
    ("time_mlp_in.weight", True),
    ("time_mlp_out.weight", True),
    ("paligemma_with_expert.gemma_expert.model.layers.0.self_attn.k_proj.weight", True),
    ("paligemma_with_expert.gemma_expert.lm_head.weight", True),
    # the VLM, in the two spellings the checkpoint uses for it
    ("paligemma_with_expert.paligemma.model.language_model.layers.17.self_attn.v_proj.weight", False),
    ("paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding.weight", False),
    ("paligemma_with_expert.paligemma.lm_head.weight", False),
])
def test_the_expert_partition_is_the_action_expert_and_nothing_of_the_vlm(name, expert):
    """The freeze is a name partition over a real checkpoint: a VLM tensor caught in it would stop
    the VLM training, and an expert tensor left out would make ``--freeze-expert`` a lie."""
    assert is_expert_param(name) is expert


def test_flow_terms_are_openpis_interpolant():
    actions, noise = randn(B, H, A, seed=1), randn(B, H, A, seed=2)
    time = torch.tensor([0.25, 0.5, 1.0])
    x_t, u_t = flow_terms(actions, noise, time)
    assert torch.allclose(u_t, noise - actions)
    torch.testing.assert_close(x_t[0], 0.25 * noise[0] + 0.75 * actions[0])
    torch.testing.assert_close(x_t[2], noise[2])  # t=1: pure noise, target eps - a


def test_the_aefd_target_carries_no_gradient():
    """The reference is the frozen decision: the student may not move it."""
    student = randn(B, H, A, seed=3).requires_grad_(True)
    reference = randn(B, H, A, seed=4).requires_grad_(True)
    aefd_row_loss(student, reference).mean().backward()
    assert student.grad is not None
    assert (student.grad != 0).any()
    assert torch.count_nonzero(student.grad[..., 7:]) == 0
    assert reference.grad is None


def test_the_aefd_term_is_zero_when_the_two_decisions_agree():
    """Identical representations ... identical decisions: the term vanishes, it does not shrink to zero."""
    student = randn(B, H, A, seed=5)
    assert torch.equal(aefd_row_loss(student, student.clone()), torch.zeros(B))


def test_the_aefd_term_is_anchored_by_its_own_distance():
    """It measures the decode gap and nothing else: a shift in both decodes is invisible."""
    student = randn(B, H, A, seed=6)
    reference = randn(B, H, A, seed=7)
    shift = randn(1, H, A, seed=8)
    torch.testing.assert_close(aefd_row_loss(student + shift, reference + shift),
                               aefd_row_loss(student, reference))


def test_the_total_is_the_sum_not_a_mixture():
    """docs §2.3: ``L = L_FM + weight * L_AEFD``. The FM term keeps its own scale."""
    demo, aefd = torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.5, 0.5, 0.5])
    torch.testing.assert_close(total_row_loss(demo, aefd, 0.0), demo)
    torch.testing.assert_close(total_row_loss(demo, aefd, 0.2), demo + 0.2 * aefd)


def test_fm_keeps_32_channels_while_aefd_supervises_seven():
    """The control objective stays native; only physical channels define functional agreement."""
    velocity_out, target, reference = randn(B, H, A, seed=9), randn(B, H, A, seed=10), randn(B, H, A, seed=11)
    assert demo_row_loss(velocity_out, target).shape == (B,)
    assert aefd_row_loss(velocity_out, reference).shape == (B,)
    # One physical channel at one time step is wrong by 1.
    error = torch.zeros(B, H, A)
    error[:, 0, 0] = 1.0
    torch.testing.assert_close(aefd_row_loss(error, torch.zeros(B, H, A)), torch.full((B,), 1 / 56))
    torch.testing.assert_close(demo_row_loss(error, torch.zeros(B, H, A)), torch.full((B,), 1 / 256))
    error[..., :7] = 0
    error[..., 7:] = 100
    assert torch.equal(aefd_row_loss(error, torch.zeros_like(error)), torch.zeros(B))
    assert (demo_row_loss(error, torch.zeros_like(error)) > 0).all()


def test_step_metrics_report_both_terms_and_the_schedules():
    terms = StepTerms(demo_row=torch.tensor([1.0, 2.0, 3.0]), aefd_row=torch.tensor([0.5, 0.25, 0.75]),
                      clean_mask=torch.tensor([False, True, False]))
    metrics = step_metrics(terms, weight=0.35, decay=0.999)
    assert float(metrics["fm_demo"]) == pytest.approx(2.0)
    assert float(metrics["aefd"]) == pytest.approx(0.5)
    assert metrics["aefd_weight"] == 0.35
    assert metrics["ema_decay"] == 0.999
    assert float(metrics["clean_fm_frac"]) == pytest.approx(1 / 3)


def test_sample_clean_mask_is_stratified_and_unbiased():
    torch.manual_seed(0)
    assert not sample_clean_mask(8, 0.0, torch.device("cpu")).any()
    counts = [int(sample_clean_mask(8, 0.3, torch.device("cpu")).sum()) for _ in range(2000)]
    # 8 * 0.3 = 2.4 -> always 2 or 3 clean rows, never 0 or all 8
    assert set(counts) == {2, 3}
    assert abs(sum(counts) / (len(counts) * 8) - 0.3) < 0.02


# ------------------------------------------------------------------ the student's view

def batch(rows: int = 4) -> dict:
    """A §6 batch at two brightnesses, so a substituted row is visible in the tensor."""
    return {
        "images_clean": np.zeros((rows, 2, 3, 4, 4), dtype=np.uint8),
        "images_perturbed": np.full((rows, 2, 3, 4, 4), 10, dtype=np.uint8),
        "prompt": ["pick up the black bowl"] * rows,
        "prompt_perturbed": ["lift the black bowl"] * rows,
    }


def test_clean_rows_read_the_identity_render_and_the_canonical_instruction():
    """Clean rows are the FM anchor: no perturbation, no paraphrase, nothing the reference cannot see."""
    data = batch()
    view = student_view(data, torch.tensor([True, False, True, False]))
    means = view["images_perturbed"].reshape(4, -1).mean(axis=1)
    np.testing.assert_allclose(means, [0.0, 10.0, 0.0, 10.0])
    assert view["prompt"] == ["pick up the black bowl", "lift the black bowl",
                              "pick up the black bowl", "lift the black bowl"]
    # the canonical batch itself is untouched: the reference reads it every step
    np.testing.assert_array_equal(data["images_perturbed"], np.full((4, 2, 3, 4, 4), 10, dtype=np.uint8))
    assert set(data["prompt"]) == {"pick up the black bowl"}


def test_a_full_clean_batch_leaves_nothing_perturbed():
    view = student_view(batch(), torch.ones(4, dtype=torch.bool))
    np.testing.assert_array_equal(view["images_perturbed"], view["images_clean"])
    assert set(view["prompt"]) == {"pick up the black bowl"}


# ------------------------------------------------------------------------ step_terms

class FakeModel:
    def sample_noise(self, shape, device):
        return torch.zeros(shape, device=device)

    def sample_time(self, rows, device):
        return torch.full((rows,), 0.5, device=device)


class FakeInputs:
    """``Inputs`` without the tokenizer: the batch's own tensors stand in for the observation."""

    def __init__(self):
        self.seen = []

    def actions(self, batch, device):
        return torch.zeros((len(batch["images_clean"]), 4, 32), device=device)

    def observation(self, batch, *, image_key, device, augment=None):
        assert augment is None, "these tests run with --online-aug-prob 0"
        self.seen.append((image_key, list(batch["prompt"])))
        return torch.as_tensor(batch[image_key], dtype=torch.float32, device=device)


def fake_student(seen: list):
    def net(obs, x_t, time):
        seen.append(obs)
        per_row = obs.mean(dim=(1, 2, 3, 4))
        return x_t + per_row[:, None, None]

    return net


def fake_reference(obs, x_t, time):
    """A decode of the clean view at the same flow state, in the student's own shape."""
    return x_t + obs.mean(dim=(1, 2, 3, 4))[:, None, None]


def test_step_terms_skips_the_reference_when_compute_aefd_is_false(monkeypatch):
    """The FM-only arm must not pay for a reference forward it would not use."""
    def fail(*_args, **_kwargs):
        raise AssertionError("the reference must not run when compute_aefd=False")

    terms = step_terms(fake_student([]), fail, FakeModel(), FakeInputs(), batch(), torch.device("cpu"),
                       compute_aefd=False, clean_fm_prob=0.25)
    assert torch.equal(terms.aefd_row, torch.zeros(4))
    assert not terms.aefd_row.requires_grad
    assert terms.demo_row.shape == (4,)


def test_step_terms_feeds_clean_rows_to_the_student_and_masks_their_aefd():
    inputs, seen = FakeInputs(), []
    terms = step_terms(fake_student(seen), fake_reference, FakeModel(), inputs, batch(), torch.device("cpu"),
                       compute_aefd=True, clean_fm_prob=0.25)
    # 4 * 0.25 == 1 clean row exactly
    assert int(terms.clean_mask.sum()) == 1
    student_means = seen[0].mean(dim=(1, 2, 3, 4))
    assert torch.all(student_means[terms.clean_mask] == 0.0)
    assert torch.all(student_means[~terms.clean_mask] == 10.0)
    # the reference always reads the clean view, and always the canonical instruction
    assert [key for key, _ in inputs.seen] == ["images_perturbed", "images_clean"]
    assert set(inputs.seen[1][1]) == {"pick up the black bowl"}
    # Clean rows get exact zero AEFD; perturbed rows are scaled by 1/(1 - 0.25)
    assert float(terms.aefd_row[terms.clean_mask].item()) == 0.0
    torch.testing.assert_close(terms.aefd_row[~terms.clean_mask], torch.full((3,), 100.0 / 0.75))


def test_the_unbiased_scaling_keeps_the_expected_aefd_equal_to_the_perturbed_mean():
    """``keep / (1-p)``: a per-row MSE of 1 stays 1 in expectation however many rows are clean.

    Without it the term would shrink by ``1-p`` and the calibrated weight would be silently wrong.
    """
    torch.manual_seed(0)
    means = []
    for _ in range(400):
        terms = step_terms(fake_student([]), fake_reference, FakeModel(), FakeInputs(), batch(8),
                           torch.device("cpu"), compute_aefd=True, clean_fm_prob=0.3)
        means.append(float(terms.aefd_row.mean()))
    assert np.mean(means) == pytest.approx(100.0, rel=0.02)
