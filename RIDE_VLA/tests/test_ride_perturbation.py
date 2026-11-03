"""Standalone tests; runnable without StarVLA / CUDA / Qwen checkpoints."""
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

MODULE = Path(__file__).resolve().parents[2] / 'ride_vla/frameworks/ride_perturbation.py'
spec = importlib.util.spec_from_file_location('ride_perturbation_test_module', MODULE)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def img(n=0):
    rng = np.random.default_rng(n)
    return Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))


def force_category(category, seed=7, probs=None, **overrides):
    weights = probs if probs is not None else {
        name: float(name == category)
        for name in ['clean', 'appearance', 'sensor', 'language', 'combined']
    }
    cfg = {'seed': seed, 'category_probs': weights}
    cfg.update(overrides)
    return cfg


BANK = {'Pick up the red mug.': [
    {'text': 'Grasp the red mug.', 'verified': True},
    {'text': 'Grab the blue mug.', 'verified': True},
    {'text': 'Grab the red mug.', 'verified': False},
]}


def test_language_verified_and_attribute_guard():
    b = mod.VerifiedParaphraseBank(BANK)
    assert b.choices('Pick up the red mug.') == ['Grasp the red mug.']
    assert b.audit['guard_rejected'] == 1
    assert b.audit['unverified_skipped'] == 1


def test_legacy_string_bank_untrusted_by_default():
    b = mod.VerifiedParaphraseBank({'a': ['b']})
    assert b.count == 0
    b2 = mod.VerifiedParaphraseBank({'a': ['b']}, allow_legacy_unverified=True)
    assert b2.count == 1


def test_clean_preserves_teacher_and_student_pixels():
    base = img(1)
    copy = np.array(base).copy()
    out = mod.PairedPerturbationSampler(force_category('clean')).sample([base], 'Move the cup.')
    assert out.student_instruction == out.teacher_instruction
    assert out.metadata['effective_category'] == 'clean'
    np.testing.assert_array_equal(base, copy)
    np.testing.assert_array_equal(out.student_images[0], copy)
    assert out.teacher_images[0] is base


def test_language_branch_changes_only_instruction():
    original = img(1)
    out = mod.PairedPerturbationSampler(force_category('language'), paraphrase_bank=BANK).sample(
        [original], 'Pick up the red mug.')
    assert out.student_instruction == 'Grasp the red mug.'
    np.testing.assert_array_equal(out.student_images[0], original)
    assert out.metadata['effective_category'] == 'language'


def test_language_without_verified_bank_redistributes_to_a_real_perturbation():
    # New default (realisable_sampling): a category that cannot be built for this
    # sample never reaches the draw, so the pair is not a silently-identity one.
    s = mod.PairedPerturbationSampler(
        force_category('language', probs={
            'clean': 0.0, 'appearance': 0.25, 'sensor': 0.25,
            'language': 0.5, 'combined': 0.0,
        }, language={'require_verified': False}), paraphrase_bank={'x':['y']})
    for _ in range(20):
        out = s.sample([img(2)], 'x')
        assert out.metadata['sampled_category'] in {'appearance', 'sensor'}
        assert out.metadata['effective_category'] in {'appearance', 'sensor'}
    assert s.stats_dict()['redistributed/language_unavailable'] == 20
    assert s.stats_dict().get('effective/clean', 0) == 0
    assert s.effective_perturbation_rate == 1.0


def test_language_without_verified_bank_records_realized_clean():
    # Legacy path, kept reproducible: with realisable_sampling off the language mass is
    # drawn anyway and the identity fallback is recorded honestly.
    s = mod.PairedPerturbationSampler(
        force_category('language', realisable_sampling=False,
                       language={'require_verified': False}), paraphrase_bank={'x':['y']})
    out = s.sample([img(2)], 'x')
    assert out.metadata['sampled_category'] == 'language'
    assert out.metadata['effective_category'] == 'clean'
    assert s.stats_dict()['fallback/no_verified_paraphrase'] == 1
    assert s.effective_perturbation_rate == 0.0


def test_identity_is_never_the_default_draw():
    s = mod.PairedPerturbationSampler({'seed': 5, 'language': {'require_verified': False}})
    for _ in range(500):
        out = s.sample([img(2)], 'Move cup.')
        assert out.metadata['effective_category'] != 'clean'
    assert mod.DEFAULT_CONFIG['category_probs']['clean'] == 0.0


def test_appearance_shared_camera_parameters_and_no_geometric_change():
    s = mod.PairedPerturbationSampler(force_category('appearance', seed=31))
    # Same input to each camera: photometric operations must produce the same result.
    base = img(3)
    out = s.sample([base, base.copy()], 'Move the cup.')
    np.testing.assert_array_equal(out.student_images[0], out.student_images[1])
    for result in out.student_images:
        assert result.size == base.size
    assert out.metadata['parameters']['ops']
    np.testing.assert_array_equal(out.teacher_images[0], base)


def test_color_grounding_disables_saturation_and_caps_severity():
    cfg = force_category('appearance', seed=19, severity_probs={'mild':0.0, 'moderate':1.0})
    s = mod.PairedPerturbationSampler(cfg)
    for _ in range(40):
        out = s.sample([img(7)], 'Pick up the red mug.')
        assert out.metadata['parameters']['effective_severity'] == 'mild'
        assert 'saturation' not in out.metadata['parameters']['ops']


def test_sensor_noise_independent_across_cameras_with_shared_strength():
    cfg = force_category('sensor', seed=21, sensor={'type_probs': {
        'gaussian_noise':1.0,'gaussian_blur':0.0,'jpeg':0.0}})
    s = mod.PairedPerturbationSampler(cfg)
    base = img(3)
    out = s.sample([base, base.copy()], 'Move cup.')
    assert not np.array_equal(np.asarray(out.student_images[0]), np.asarray(out.student_images[1]))
    assert list(out.metadata['parameters']['ops']) == ['gaussian_noise']
    assert all(im.size == base.size for im in out.student_images)


def test_combined_fallback_keeps_visual_perturbation():
    s = mod.PairedPerturbationSampler(force_category('combined', seed=1))
    out = s.sample([img(4)], 'Move cup.')
    assert out.metadata['language_applied'] is False
    assert out.metadata['visual_applied'] is True
    assert out.metadata['effective_category'] in {'appearance', 'sensor'}


def test_deterministic_seed_and_batch_alignment():
    cfg = {'seed': 89}
    s1 = mod.PairedPerturbationSampler(cfg, paraphrase_bank=BANK)
    s2 = mod.PairedPerturbationSampler(cfg, paraphrase_bank=BANK)
    images = [[img(1), img(2)], [img(3)]]
    instructions = ['Pick up the red mug.', 'Move cup.']
    a = s1.sample_batch(images, instructions)
    b = s2.sample_batch(images, instructions)
    for a_i, b_i in zip(a, b):
        assert a_i.metadata == b_i.metadata
        assert a_i.student_instruction == b_i.student_instruction
        for x, y in zip(a_i.student_images, b_i.student_images):
            np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError):
        s1.sample_batch(images, instructions[:1])


def test_empirical_category_rates():
    # With a verified bank the draw follows the configured distribution...
    s = mod.PairedPerturbationSampler({'seed':123}, paraphrase_bank=BANK)
    observed = Counter()
    base = img(2)
    instruction = 'Pick up the red mug.'
    for _ in range(2000):
        out = s.sample([base], instruction)
        observed[out.metadata['sampled_category']] += 1
    for k, p in mod.DEFAULT_CONFIG['category_probs'].items():
        assert abs(observed[k]/2000 - p) < 0.035, (k,observed[k])


def test_empirical_category_rates_without_bank():
    # ...and without one the language mass moves to the visual categories, so the
    # realised rate is still 1.0 instead of the 20% identity draw the old sampler made.
    s = mod.PairedPerturbationSampler({'seed':123, 'language': {'require_verified': False}})
    observed = Counter()
    base = img(2)
    for _ in range(2000):
        out = s.sample([base], 'Move cup.')
        observed[out.metadata['sampled_category']] += 1
    probs = mod.DEFAULT_CONFIG['category_probs']
    moved = probs['language'] / 3.0
    assert abs(observed['language'] / 2000) < 0.02
    assert abs(observed['appearance'] / 2000 - (probs['appearance'] + moved)) < 0.035
    assert abs(observed['sensor'] / 2000 - (probs['sensor'] + moved)) < 0.035
    assert abs(observed['combined'] / 2000 - (probs['combined'] + moved)) < 0.035
    assert s.effective_perturbation_rate == 1.0


def test_language_perturbation_rate_exposes_an_unusable_bank():
    """The metric that would have caught the 30k ECSD runs' silent language failure.

    ``processed_instructions.json`` is the legacy string-only bank; with
    ``verified_only: true`` the loader accepts 0 of its candidates. Redistribution keeps
    ``effective_perturbation_rate`` at 1.0, so only this rate reveals that the language
    axis trained nothing.
    """
    s = mod.PairedPerturbationSampler(
        force_category('combined', probs={
            'clean': 0.0, 'appearance': 0.0, 'sensor': 0.0,
            'language': 0.0, 'combined': 1.0,
        }), paraphrase_bank={'Move cup.': ['Shift the cup.']})
    for _ in range(10):
        s.sample([img(1)], 'Move cup.')
    assert s.language_perturbation_rate == 0.0
    assert s.effective_perturbation_rate == 1.0

    verified = {'Move cup.': [{'text': 'Shift the cup.', 'verified': True}]}
    good = mod.PairedPerturbationSampler(
        force_category('language'), paraphrase_bank=verified)
    for _ in range(10):
        good.sample([img(1)], 'Move cup.')
    assert good.language_perturbation_rate == 1.0


def test_dead_language_axis_is_a_startup_error():
    """The 45% identity-pair bug: a config that asks for language, and a bank that is empty.

    Redistribution keeps the realised perturbation rate at 1.0, so nothing downstream can
    see the loss. A warning was what got ignored for 30k steps, so this refuses to start.
    """
    with pytest.raises(ValueError, match="yields 0 usable rewrites"):
        mod.PairedPerturbationSampler({'seed': 0}, paraphrase_bank={'Move cup.': ['Shift the cup.']})
    # Deliberate opt-out still works, for reproducing the old behaviour.
    mod.PairedPerturbationSampler({'seed': 0, 'language': {'require_verified': False}})


def test_unimplemented_categories_fail_loudly():
    for name in ('camera', 'lighting', 'background', 'texture'):
        with pytest.raises(ValueError, match='does not'):
            mod.PairedPerturbationSampler({'category_probs': {
                'clean': 0.0, 'appearance': 0.0, 'sensor': 0.0,
                'language': 0.0, 'combined': 0.0, name: 1.0}})
    with pytest.raises(ValueError, match='Level-1'):
        mod.PairedPerturbationSampler({'physical_state': {'robot_init': True}})


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        mod.PairedPerturbationSampler({'category_probs': {'clean':0.5}})


def test_no_action_state_changes_by_design():
    # Interface accepts neither robot state nor action target: incapable of transforming them.
    s = mod.PairedPerturbationSampler(force_category('sensor'))
    out = s.sample([img()], 'Move cup.')
    assert not hasattr(out, 'actions')
    assert not hasattr(out, 'robot_state')
