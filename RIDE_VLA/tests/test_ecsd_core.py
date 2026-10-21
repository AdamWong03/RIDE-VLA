"""CPU tests for the actual ECSD tensors and gradients, no CUDA or diffusers needed."""
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

SRC = Path(__file__).resolve().parents[2] / 'starVLA/model/framework/ecsd_core.py'
spec = importlib.util.spec_from_file_location('ecsd_core', SRC)
core = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = core
spec.loader.exec_module(core)


def image_example():
    # Two disjoint image-token runs (view 1 and view 2), plus text/action.
    ids = torch.tensor([[4, 99, 99, 99, 8, 9, 99, 99, 1, 2, 3],
                        [4, 99, 99, 99, 99, 8, 99, 99, 99, 1, 2]])
    hidden = torch.arange(2*11*8, dtype=torch.float32).reshape(2, 11, 8)
    queries = torch.ones(2, 3, 8)
    return queries, hidden, ids


def test_visual_memory_is_fixed_and_uses_both_views():
    queries, hidden, ids = image_example()
    mem = core.build_visual_action_memory(queries, hidden, ids, 99, visual_budget=6)
    assert mem.shape == (2, 9, 8)
    assert torch.allclose(mem[:, :3], queries)
    # 3 slots per view, unlike global slice that favors the first view.
    assert torch.equal(mem[0, 3:6], hidden[0, torch.tensor([1, 2, 3])])
    assert torch.equal(mem[0, 6:9], hidden[0, torch.tensor([6, 6, 7])])


def test_visual_memory_missing_image_fails():
    q, h, ids = image_example()
    with pytest.raises(ValueError, match='no expanded image tokens'):
        core.build_visual_action_memory(q, h, ids+1000, 99)


class FakeAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
    def forward(self, tokens, encoder_hidden_states=None):
        context = encoder_hidden_states.mean(1, keepdim=True)
        return self.q_proj(tokens) + self.k_proj(context)


class FakeBlock(nn.Module):
    def __init__(self, width, cross=True):
        super().__init__()
        self.cross_attention_dim = width if cross else None
        self.attn1 = FakeAttention(width)
    def forward(self, x, memory):
        return x + self.attn1(x, memory if self.cross_attention_dim is not None else x)


class FakeDiT(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([FakeBlock(width, True), FakeBlock(width, False), FakeBlock(width, True)])
        self.proj = nn.Linear(width, width)
    def forward(self, hidden_states, encoder_hidden_states, timestep=None, return_all_hidden_states=False):
        x = hidden_states
        for block in self.transformer_blocks:
            x = block(x, encoder_hidden_states)
        return self.proj(x)


class FakeActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 8)
        self.time = nn.Embedding(100, 8)
    def forward(self, actions, timesteps):
        return self.proj(actions) + self.time(timesteps).unsqueeze(1)


class FakeActionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeDiT(8)
        self.future_tokens = nn.Embedding(2, 8)
        self.action_encoder = FakeActionEncoder()
        self.action_decoder = nn.Linear(8, 4)
        self.state_encoder = nn.Linear(3, 8)
        self.position_embedding = nn.Embedding(4, 8)
        self.config = type('C', (), {'add_pos_embed':True})()
        self.action_horizon = 4
        self.num_timestep_buckets = 100
    def sample_time(self, b, device, dtype):
        return torch.rand(b, device=device, dtype=dtype)


def test_evidence_loss_backprop_and_teacher_frozen():
    torch.manual_seed(0)
    student, teacher = FakeActionHead(), FakeActionHead()
    teacher.load_state_dict(student.state_dict())
    teacher.requires_grad_(False)
    m_s = torch.randn(2, 7, 8, requires_grad=True)
    m_t = torch.randn(2, 7, 8)
    actions = torch.randn(2, 4, 4)
    state = torch.randn(2, 1, 3)
    flow = core.shared_flow_inputs(student, actions, state, repetitions=3)
    assert flow.actions.shape[0] == 6
    with torch.no_grad():
        t = core.action_evidence_forward(teacher, m_t, flow)
    s = core.action_evidence_forward(student, m_s, flow)
    assert len(s.evidence) == 2
    assert all(x.shape == (6,4,8) for x in s.evidence)
    total = s.action_loss + 0.5*core.evidence_distillation_loss(s.evidence, t.evidence)
    total.backward()
    assert m_s.grad is not None and m_s.grad.abs().sum()>0
    assert m_s.grad[:, 3:, :].abs().sum() > 0  # visual memory is on gradient path
    assert student.model.transformer_blocks[0].attn1.q_proj.weight.grad is not None
    assert all(p.grad is None for p in teacher.parameters())
    # No stray hooks after the forward; important for inference/checkpointing.
    for block in student.model.transformer_blocks:
        assert not block.attn1._forward_hooks


def test_teacher_ema_and_state_dict():
    t, s = FakeActionHead(), FakeActionHead()
    with torch.no_grad():
        for p in t.parameters():p.zero_()
        for p in s.parameters():p.fill_(2)
    core.ema_update_modules(t,s,0.75)
    assert torch.allclose(next(t.parameters()),torch.full_like(next(t.parameters()),0.5))
    assert set(t.state_dict()) == set(s.state_dict())


def test_no_evidence_when_no_cross_attention():
    bad = FakeActionHead()
    for b in bad.model.transformer_blocks:
        b.cross_attention_dim = None
    with pytest.raises(RuntimeError,match='No cross-attention'):
        core.validate_action_head(bad)


def test_evidence_loss_alignment():
    x = torch.randn(2, 4, 8, requires_grad=True)
    assert core.evidence_distillation_loss((x,),(x.detach(),)).abs()<1e-5
