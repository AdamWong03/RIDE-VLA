"""CPU correctness and gradient tests for the exact GRFD components."""
import importlib.util
from pathlib import Path
import sys
import torch
import pytest

p=Path(__file__).resolve().parents[2]/'ride_vla/frameworks/grfd_core.py'
spec=importlib.util.spec_from_file_location('grfd_core',p)
g=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=g
spec.loader.exec_module(g)


def test_so3_roundtrip_and_relative_pose():
    w=torch.tensor([[0.,0.,0.],[.2,-.3,.1],[2.1,-.4,.9]],dtype=torch.float64)
    r=g.rotvec_to_matrix(w)
    got=g.matrix_to_rotvec(r)
    assert torch.allclose(got,w,atol=1e-6)
    assert torch.allclose(g.relative_pose(torch.zeros(2,6),torch.zeros(2,6)),torch.zeros(2,6),atol=1e-6)
    a=torch.tensor([[0.,0.,0.,0.,0.,0.]])
    b=torch.tensor([[.4,-.2,.1,0.,0.,.5]])
    err=g.relative_pose(a,b)
    assert torch.allclose(err,b,atol=1e-6)


def test_future_state_contract_enforces_horizon_and_no_normalized_values():
    x=torch.zeros(3,9,8)
    x[:,8,:3]=.15
    curr,fut=g.current_and_future_pose(x,8)
    assert curr.shape==(3,6) and fut.shape==(3,6)
    assert torch.allclose(fut[:,:3],torch.full((3,3),.15))
    with pytest.raises(ValueError):g.current_and_future_pose(torch.zeros(3,16,8),8)
    with pytest.raises(ValueError):g.current_and_future_pose(torch.zeros(3,9,7),8)
    x[0,0,1]=float('nan')
    with pytest.raises(ValueError):g.current_and_future_pose(x,8)


def test_goal_and_motion_gradients_and_ema_detach():
    h=torch.randn(2,9,20,requires_grad=True)
    goal=g.FutureGoalHead(20,4,32)
    motion=g.GoalMotionToken(20,32)
    cur=torch.randn(2,6)
    pred=goal(h)
    actual=pred.detach().clone()+.25
    augmented=motion(h,cur,pred)
    assert augmented.shape==(2,10,20)
    fake_decoder=torch.nn.Linear(20,7)
    velocity=fake_decoder(augmented[:,-1,:])
    teacher_velocity=velocity.detach()+.1
    loss=(g.goal_supervision(pred,actual)+g.goal_velocity_consistency(velocity,teacher_velocity))
    loss.backward()
    assert h.grad is not None and h.grad.abs().sum()>0
    assert goal.net[-1].weight.grad is not None
    assert motion.net[-1].weight.grad is not None


def test_pose_loss_distinguishes_rotation():
    z=torch.zeros(1,6)
    r=z.clone();r[0,-1]=.4
    assert g.goal_supervision(z,z).item()==0
    assert g.goal_supervision(z,r)>0


def test_matrix_to_rotvec_near_pi():
    x=torch.tensor([[3.14,0.,0.]],dtype=torch.float64)
    z=g.matrix_to_rotvec(g.rotvec_to_matrix(x))
    assert torch.isfinite(z).all()
    assert torch.allclose(g.rotvec_to_matrix(z),g.rotvec_to_matrix(x),atol=2e-3)
