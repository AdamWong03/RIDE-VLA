"""CPU tests for the Visual-to-Action evidence capture in ``PI0.joint_attention``.

The capture must satisfy three things before any training run is worth starting:

1. it does not change the attention output the model already uses;
2. it reads the *real* joint softmax — not a re-normalised visual-only sub-softmax;
3. the exported tensor is the visual part of the action rows, and splitting those
   rows by token group adds back up to the full row (``sum(parts) == full``), which
   is what catches a misaligned row/column slice.

No CUDA, no checkpoint, no starVLA import: the reference implementation is written
independently of the code under test (explicit per-head loops).
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parents[2] / "third_party/starVLA/starVLA/model/framework/VLM4A/PI0.py"
spec = importlib.util.spec_from_file_location("pi0_joint", SRC)
pi0 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pi0
spec.loader.exec_module(pi0)

HEADS, KV_HEADS, HEAD_DIM = 8, 1, 16
VISUAL, LANG, STATE, ACTION = 12, 6, 1, 4
TOTAL = VISUAL + LANG + STATE + ACTION
ROWS = ACTION
GROUPS = (VISUAL, VISUAL + LANG, VISUAL + LANG + STATE, TOTAL)


def make_qkv(batch: int = 2, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, HEADS, TOTAL, HEAD_DIM, generator=gen)
    k = torch.randn(batch, KV_HEADS, TOTAL, HEAD_DIM, generator=gen)
    v = torch.randn(batch, KV_HEADS, TOTAL, HEAD_DIM, generator=gen)
    return q, k, v


def attention_mask(batch: int, bool_mask: bool = False):
    """Causal-ish mask: the action rows may attend everywhere, prompt rows only
    to the prefix. A couple of padded columns are masked out for both."""
    attend = torch.ones(TOTAL, TOTAL, dtype=torch.bool)
    attend[VISUAL + LANG :, : VISUAL] = False  # suffix rows must not read images' neighbours
    attend[-1, -1] = False
    if bool_mask:
        return attend[None, None].expand(batch, 1, TOTAL, TOTAL).clone()
    additive = torch.zeros(TOTAL, TOTAL)
    additive.masked_fill_(~attend, torch.finfo(torch.float32).min)
    return additive[None, None].expand(batch, 1, TOTAL, TOTAL).clone()


def reference_attention(q, k, v, mask, scaling, visual: int, rows: int):
    """Independent per-head/row loop; returns (full_out, action_rows_full, visual_part, mass)."""
    batch = q.shape[0]
    out = torch.zeros(batch, TOTAL, HEADS * HEAD_DIM)
    row_full = torch.zeros(batch, rows, HEADS * HEAD_DIM)
    visual_part = torch.zeros(batch, rows, HEADS * HEAD_DIM)
    mass = torch.zeros(batch, HEADS, rows)
    for b in range(batch):
        for h in range(HEADS):
            kv = h % k.shape[1]  # broadcast the single KV head
            for t in range(TOTAL):
                scores = torch.zeros(TOTAL)
                for s in range(TOTAL):
                    scores[s] = torch.dot(q[b, h, t], k[b, kv, s]) * scaling + mask[b, 0, t, s]
                probs = torch.softmax(scores, dim=-1)
                acc = torch.zeros(HEAD_DIM)
                vis_acc = torch.zeros(HEAD_DIM)
                for s in range(TOTAL):
                    acc = acc + probs[s] * v[b, kv, s]
                    if s < visual:
                        vis_acc = vis_acc + probs[s] * v[b, kv, s]
                out[b, t, h * HEAD_DIM : (h + 1) * HEAD_DIM] = acc
                if t >= TOTAL - rows:
                    r = t - (TOTAL - rows)
                    row_full[b, r, h * HEAD_DIM : (h + 1) * HEAD_DIM] = acc
                    visual_part[b, r, h * HEAD_DIM : (h + 1) * HEAD_DIM] = vis_acc
                    mass[b, h, r] = probs[:visual].sum()
    return out, row_full, visual_part, mass


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def test_plain_attention_is_unchanged_and_returns_no_bundle():
    q, k, v = make_qkv()
    mask = attention_mask(q.shape[0])
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    out, bundle = pi0.joint_attention(q, k, v, mask, scaling, HEADS // KV_HEADS)
    assert bundle is None
    ref, _, _, _ = reference_attention(q, k, v, mask, scaling, VISUAL, ROWS)
    assert rel_err(out, ref) < 1e-5


def test_recording_does_not_change_the_attention_output():
    q, k, v = make_qkv()
    mask = attention_mask(q.shape[0])
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    plain, _ = pi0.joint_attention(q, k, v, mask, scaling, HEADS // KV_HEADS)
    recorded, bundle = pi0.joint_attention(
        q, k, v, mask, scaling, HEADS // KV_HEADS, visual_rows=ROWS, visual_tokens=VISUAL, group_bounds=GROUPS
    )
    assert torch.equal(plain, recorded)
    assert bundle is not None


def test_visual_part_and_mass_match_an_independent_reference():
    q, k, v = make_qkv()
    mask = attention_mask(q.shape[0])
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    _, bundle = pi0.joint_attention(
        q, k, v, mask, scaling, HEADS // KV_HEADS, visual_rows=ROWS, visual_tokens=VISUAL, group_bounds=GROUPS
    )
    _, row_full, visual_ref, mass_ref = reference_attention(q, k, v, mask, scaling, VISUAL, ROWS)
    assert bundle["visual"].shape == (q.shape[0], ROWS, HEADS * HEAD_DIM)
    assert rel_err(bundle["visual"], visual_ref) < 1e-5
    assert rel_err(bundle["full"], row_full) < 1e-5
    assert torch.allclose(bundle["mass"], mass_ref, atol=1e-6)
    # The visual part is a strict sub-sum: strictly less mass than the full row.
    assert bool((bundle["mass"] < 1.0 - 1e-6).all())


def test_group_parts_add_back_up_to_the_full_action_rows():
    q, k, v = make_qkv(seed=3)
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    mask = attention_mask(q.shape[0])
    _, bundle = pi0.joint_attention(
        q, k, v, mask, scaling, HEADS // KV_HEADS, visual_rows=ROWS, visual_tokens=VISUAL, group_bounds=GROUPS
    )
    assert len(bundle["parts"]) == len(GROUPS)
    assert rel_err(sum(bundle["parts"]), bundle["full"]) < 1e-5
    # Group 0 must be the same tensor as the exported visual evidence.
    assert torch.equal(bundle["parts"][0], bundle["visual"])


def test_recording_without_group_bounds_skips_the_identity_tensors():
    q, k, v = make_qkv()
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    _, bundle = pi0.joint_attention(
        q, k, v, attention_mask(q.shape[0]), scaling, HEADS // KV_HEADS, visual_rows=ROWS, visual_tokens=VISUAL
    )
    assert bundle["parts"] == ()
    assert bundle["full"] is None
    assert bundle["visual"].shape == (q.shape[0], ROWS, HEADS * HEAD_DIM)


def test_boolean_mask_path_is_supported_for_recording():
    """``PI05_JOINT_ATTN=sdpa`` builds a bool mask; the recording layers still use
    the eager softmax, so the two must not be silently incompatible."""
    q, k, v = make_qkv()
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    _, bundle = pi0.joint_attention(
        q, k, v, attention_mask(q.shape[0], bool_mask=True), scaling, HEADS // KV_HEADS,
        visual_rows=ROWS, visual_tokens=VISUAL, group_bounds=GROUPS,
    )
    _, row_full, visual_ref, _ = reference_attention(q, k, v, attention_mask(q.shape[0]), scaling, VISUAL, ROWS)
    assert rel_err(bundle["visual"], visual_ref) < 1e-5
    assert rel_err(bundle["full"], row_full) < 1e-5


def test_bad_arguments_fail_loudly():
    q, k, v = make_qkv()
    scaling = 1.0 / math.sqrt(HEAD_DIM)
    mask = attention_mask(q.shape[0])
    with pytest.raises(ValueError, match="visual_tokens"):
        pi0.joint_attention(q, k, v, mask, scaling, 1, visual_rows=ROWS, visual_tokens=TOTAL + 1)
    with pytest.raises(ValueError, match="group_bounds"):
        pi0.joint_attention(
            q, k, v, mask, scaling, 1, visual_rows=ROWS, visual_tokens=VISUAL, group_bounds=(VISUAL, VISUAL)
        )
    with pytest.raises(ValueError, match="group_bounds"):
        pi0.joint_attention(
            q, k, v, mask, scaling, 1, visual_rows=ROWS, visual_tokens=VISUAL, group_bounds=(VISUAL, TOTAL - 1)
        )
