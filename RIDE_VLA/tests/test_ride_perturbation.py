"""Standalone tests; runnable without StarVLA / CUDA / Qwen checkpoints."""
import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

MODULE = Path(__file__).resolve().parents[2] / 'starVLA/model/framework/ride_perturbation.py'
spec = importlib.util.spec_from_file_location('ride_perturbation_test_module', MODULE)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def img(n=0):
    rng = np.random.default_rng(n)
    return Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))


def force_category(category, seed=7, **overrides):
    cfg = {'seed': seed, 'category_probs': {
        name: float(name == category)
        for name in ['clean', 'appearance', 'sensor', 'language', 'combined']
    }}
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


def test_language_without_verified_bank_records_realized_clean():
    s = mod.PairedPerturbationSampler(force_category('language'), paraphrase_bank={'x':['y']})
    out = s.sample([img(2)], 'x')
    assert out.metadata['sampled_category'] == 'language'
    assert out.metadata['effective_category'] == 'clean'
    assert s.stats_dict()['fallback/no_verified_paraphrase'] == 1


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
    s = mod.PairedPerturbationSampler({'seed':123})
    observed = Counter()
    base = img(2)
    for _ in range(2000):
        out = s.sample([base], 'Move cup.')
        observed[out.metadata['sampled_category']] += 1
    for k, p in mod.DEFAULT_CONFIG['category_probs'].items():
        assert abs(observed[k]/2000 - p) < 0.035, (k,observed[k])


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError):
        mod.PairedPerturbationSampler({'category_probs': {'clean':0.5}})


def test_no_action_state_changes_by_design():
    # Interface accepts neither robot state nor action target: incapable of transforming them.
    s = mod.PairedPerturbationSampler(force_category('sensor'))
    out = s.sample([img()], 'Move cup.')
    assert not hasattr(out, 'actions')
    assert not hasattr(out, 'robot_state')
