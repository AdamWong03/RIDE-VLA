"""Goal-Referenced Flow Distillation (GRFD), explicit SE(3) task-goal conditioning.

The goal is a demonstration-future *end-effector* pose in the robot/world frame.
This is NOT an object pose or a guaranteed task-success goal. Its supervision
is available from clean LIBERO demonstration states at indices [0, ..., H].
The deployed model sees only RGB, task language and *current* 6D EEF pose.

All rotations are axis-angle vectors in radians; state layout [xyz, rotvec,
...]. No geometry is inferred from normalized action deltas. Never feed future
state to the inference method or use an oracle future goal in the action head.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def hat(x: Tensor) -> Tensor:
    """Skew matrix for vectors (...,3)."""
    if x.shape[-1] != 3:
        raise ValueError(f"expected (...,3), got {tuple(x.shape)}")
    a, b, c = x.unbind(-1)
    z = torch.zeros_like(a)
    return torch.stack([z, -c, b, c, z, -a, -b, a, z], -1).reshape(*x.shape[:-1], 3, 3)


def rotvec_to_matrix(w: Tensor) -> Tensor:
    """Stable Rodrigues, including zero-angle input. Float32 recommended."""
    theta2 = (w*w).sum(-1, keepdim=True)
    theta = theta2.clamp_min(1e-16).sqrt()
    small = theta2 < 1e-7
    A = torch.where(small, 1 - theta2/6 + theta2*theta2/120, torch.sin(theta)/theta)
    B = torch.where(small, .5 - theta2/24 + theta2*theta2/720, (1-torch.cos(theta))/theta2.clamp_min(1e-16))
    W = hat(w)
    eye = torch.eye(3, device=w.device, dtype=w.dtype).expand(*w.shape[:-1], 3, 3)
    return eye + A[..., None] * W + B[..., None] * (W @ W)


def matrix_to_rotvec(R: Tensor) -> Tensor:
    """SO(3) logarithm, with a near-pi branch; avoids acos gradients at I."""
    if R.shape[-2:] != (3, 3):
        raise ValueError("R must end in [3,3]")
    v = torch.stack((R[..., 2, 1]-R[..., 1, 2],
                     R[..., 0, 2]-R[..., 2, 0],
                     R[..., 1, 0]-R[..., 0, 1]), -1)
    sin_theta = .5 * torch.linalg.vector_norm(v, dim=-1)
    cos_theta = ((R.diagonal(dim1=-2, dim2=-1).sum(-1)-1)*.5).clamp(-1, 1)
    angle = torch.atan2(sin_theta, cos_theta)
    factor = (angle / (2 * sin_theta.clamp_min(1e-7)))[..., None]
    out = v * factor
    near_zero = sin_theta < 1e-5
    out = torch.where(near_zero[..., None] & (cos_theta > 0)[..., None], .5 * v, out)
    # Stable near-pi axis extraction from R+I. This branch is used only for
    # numerical edge cases (the LIBERO EEF pose rarely differs by pi).
    near_pi = cos_theta < -0.9999
    diag = (R.diagonal(dim1=-2, dim2=-1) + 1).clamp_min(0)
    pivot = diag.argmax(-1)
    col = torch.gather(R + torch.eye(3, dtype=R.dtype, device=R.device),
                       -1, pivot[..., None, None].expand(*pivot.shape, 3, 1)).squeeze(-1)
    axis = F.normalize(col, dim=-1, eps=1e-8)
    out = torch.where(near_pi[..., None], axis * angle[..., None], out)
    return out


def relative_pose(current: Tensor, target: Tensor) -> Tensor:
    """6D base-frame translation and spatial rotation error log(Rg Rc^-1)."""
    if current.shape != target.shape or current.shape[-1] != 6:
        raise ValueError("current and target must be matching [B,6] poses")
    rc = rotvec_to_matrix(current[..., 3:].float())
    rt = rotvec_to_matrix(target[..., 3:].float())
    rel_rot = matrix_to_rotvec(rt @ rc.transpose(-1, -2))
    return torch.cat((target[..., :3].float()-current[..., :3].float(), rel_rot), -1)


def goal_supervision(pred: Tensor, target: Tensor, *, rotation_weight: float = 0.25) -> Tensor:
    """Metric XYZ Huber + SO(3) geodesic angle penalty (radians)."""
    if pred.shape != target.shape or pred.shape[-1] != 6:
        raise ValueError("pose prediction/label must match [B,6]")
    pos = F.smooth_l1_loss(pred[..., :3].float(), target[..., :3].float(), beta=.05)
    rel = relative_pose(pred.float(), target.float())[..., 3:]
    rot = torch.linalg.vector_norm(rel, dim=-1).mean()
    return pos + rotation_weight * rot


def current_and_future_pose(state_sequences: Tensor, horizon: int) -> tuple[Tensor, Tensor]:
    """Return [B,6] current pose and demonstration-future pose.

    Train input MUST be [B,H+1,8] from indices 0,...,H. This strict shape
    guard prevents accidentally treating the old [-16,0] history as future.
    """
    if state_sequences.ndim != 3 or state_sequences.shape[1] != horizon+1 or state_sequences.shape[2] != 8:
        raise ValueError(f"GRFD requires unnormalized [B,{horizon+1},8] future state sequence; got {tuple(state_sequences.shape)}")
    if not torch.isfinite(state_sequences).all():
        raise ValueError("nonfinite EEF states")
    current = state_sequences[:, 0, :6].float()
    future = state_sequences[:, -1, :6].float()
    if (current[..., :3].abs() > 5).any() or (future[..., :3].abs() > 5).any():
        raise ValueError("expected metric/world EEF positions, not normalized tokens")
    return current, future


class FutureGoalHead(nn.Module):
    """Derive base-frame future EEF pose from action queries and visual memory.

    No access to future labels or current state. It must infer a goal from
    observation and language, making goal consistency meaningful across views.
    """
    def __init__(self, hidden_dim: int, action_queries: int = 32, inner_dim: int = 512):
        super().__init__()
        self.action_queries = action_queries
        self.net = nn.Sequential(
            nn.LayerNorm(2*hidden_dim), nn.Linear(2*hidden_dim, inner_dim),
            nn.SiLU(), nn.Linear(inner_dim, inner_dim), nn.SiLU(),
            nn.Linear(inner_dim, 6),
        )
        # Start near origin; pose head is supervised from the first step.
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, memory: Tensor) -> Tensor:
        if memory.ndim != 3 or memory.size(1) <= self.action_queries:
            raise ValueError("goal head needs action queries plus visual tokens")
        a = memory[:, :self.action_queries].float().mean(1)
        v = memory[:, self.action_queries:].float().mean(1)
        out = self.net(torch.cat((a, v), -1))
        # Rotvec magnitude within the principal SO3 logarithm range.
        rot = out[..., 3:]
        mag = torch.linalg.vector_norm(rot, dim=-1, keepdim=True).clamp_min(1e-6)
        rot = rot * (math.pi * torch.tanh(mag / math.pi) / mag)
        return torch.cat((out[..., :3], rot), -1)


class GoalMotionToken(nn.Module):
    """Encode current measured pose and predicted relative motion as DiT memory.

    The action decoder can thus change actions under a changed robot pose while
    the predicted task-reference goal remains in a common world frame.
    """
    def __init__(self, hidden_dim: int, inner_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(12), nn.Linear(12, inner_dim),
                                 nn.SiLU(), nn.Linear(inner_dim, hidden_dim))
        self.logit_scale = nn.Parameter(torch.tensor(-1.0))

    def forward(self, memory: Tensor, current: Tensor, goal: Tensor) -> Tensor:
        if memory.shape[0] != current.shape[0]:
            raise ValueError("memory and proprioception batch mismatch")
        delta = relative_pose(current, goal)
        token = self.net(torch.cat((current.float(), delta), -1))
        token = torch.sigmoid(self.logit_scale) * token
        return torch.cat((memory, token[:, None, :].to(memory.dtype)), 1)


def goal_velocity_consistency(student_velocity: Tensor, teacher_velocity: Tensor) -> Tensor:
    if student_velocity.shape != teacher_velocity.shape:
        raise ValueError("velocity tensor mismatch")
    return F.mse_loss(student_velocity.float(), teacher_velocity.detach().float())
