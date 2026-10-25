"""Complete train/inference integration for Goal-Referenced Flow Distillation.

This is a separate opt-in IntentVLA variant. Existing ECSD remains unchanged.
Critical invariants:
  - train observes *current* EEF pose in both action conditioning branches;
  - future demonstration pose is a SUPERVISION LABEL only;
  - inference uses neither future pose nor an EMA teacher;
  - no LIBERO-Plus images, states, or reward data enter training;
  - on the same physical state, clean and perturbed-view teachers share flow noise.
"""
from __future__ import annotations

import copy
import random
import numpy as np
import torch
from torch import nn

from .grfd_core import (FutureGoalHead, GoalMotionToken, current_and_future_pose,
                        goal_supervision, goal_velocity_consistency)
from .grfd_views import augment_view_pair
from .ecsd_core import (shared_flow_inputs, action_evidence_forward,
                        ema_update_modules, validate_action_head)


def init_grfd(model):
    if model.train_variant != 'grfd':
        return
    cfg=model.config.framework.grfd
    validate_action_head(model.action_model)
    if model.action_model.state_encoder is not None:
        raise RuntimeError('GRFD needs action_model.state_dim=0: current pose uses goal-motion token')
    model.ecsd_visual_budget=int(cfg.get('visual_budget',96))
    hidden=int(model.hidden_dim)
    model.grfd_goal_head=FutureGoalHead(hidden,model.num_latent_action_query)
    model.grfd_motion_token=GoalMotionToken(hidden)
    model.register_buffer('grfd_ema_step',torch.zeros((),dtype=torch.long))
    model.grfd_teacher=nn.ModuleDict({
        'vlm':copy.deepcopy(model.qwen_vl_interface),
        'action_head':copy.deepcopy(model.action_model),
        'goal':copy.deepcopy(model.grfd_goal_head),
        'motion':copy.deepcopy(model.grfd_motion_token),
    })
    model.grfd_teacher.requires_grad_(False)
    model.grfd_teacher.eval()
    # Different workers sample distinct augmentations, reproducibly under the
    # same rank/config. No global random seed changes.
    import torch.distributed as dist
    rank=dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    model.grfd_view_rng=random.Random(int(cfg.get('view_seed',1847))+100003*rank)
    model.grfd_cfg=cfg


def forward_grfd(model, batch_images_raw, instructions_raw, actions, state, tokenizer):
    if model.grfd_teacher is None:
        raise RuntimeError('GRFD teacher not initialized')
    if state is None:
        raise RuntimeError('GRFD training requires unnormalized current + H future EEF poses')
    device=next(model.qwen_vl_interface.parameters()).device
    horizon=int(model.action_model.action_horizon)
    all_states=torch.as_tensor(np.array(state),dtype=torch.float32,device=device)
    current, target_goal=current_and_future_pose(all_states,horizon)

    # The existing sampler handles photometric/sensor disturbances. An explicit
    # paired_view, if provided, must be guaranteed state/action aligned by its
    # source. Otherwise apply only a bounded 2D affine *proxy*, not a fabricated
    # 3D camera re-render; do not call it geometrically exact.
    pert_images, pert_languages=model._sample_perturbed_views(batch_images_raw,instructions_raw)
    pert_images=[augment_view_pair(imgs,rng=model.grfd_view_rng,
        scene_probability=float(model.grfd_cfg.get('scene_affine_prob',.65)),
        wrist_dropout=float(model.grfd_cfg.get('wrist_dropout_prob',.05)))
        for imgs in pert_images]

    with torch.no_grad():
        teacher_memory=model._ecsd_encode_memory(
            model.grfd_teacher['vlm'],batch_images_raw,instructions_raw,
            tokenizer,no_grad=True)
        teacher_goal=model.grfd_teacher['goal'](teacher_memory)
        teacher_memory=model.grfd_teacher['motion'](teacher_memory,current,teacher_goal)

    student_memory=model._ecsd_encode_memory(
        model.qwen_vl_interface,pert_images,pert_languages,tokenizer)
    student_goal=model.grfd_goal_head(student_memory)
    student_memory=model.grfd_motion_token(student_memory,current,student_goal)
    action_target,_=model._prep_action_tensors(actions,None,student_memory.device,student_memory.dtype)
    flow=shared_flow_inputs(model.action_model,action_target,None,
       repetitions=int(model.grfd_cfg.get('repeated_diffusion_steps',4)))
    with torch.no_grad():
        t_out=action_evidence_forward(model.grfd_teacher['action_head'],teacher_memory,flow)
    s_out=action_evidence_forward(model.action_model,student_memory,flow)

    # Ground-truth future state supervises goal predictions, but is never fed to
    # action expert, student/teacher goal encoders, or deployed model.
    goal_loss=goal_supervision(student_goal,target_goal)
    goal_consistency=goal_supervision(student_goal,teacher_goal.detach())
    velocity_consistency=goal_velocity_consistency(s_out.predicted_velocity,t_out.predicted_velocity)
    step=int(model.grfd_ema_step.item())
    ramp=min((step+1)/max(1,int(model.grfd_cfg.get('distill_warmup_steps',1500))),1.0)
    loss=s_out.action_loss+float(model.grfd_cfg.get('goal_weight',2.0))*goal_loss \
         +ramp*float(model.grfd_cfg.get('view_goal_weight',.2))*goal_consistency \
         +ramp*float(model.grfd_cfg.get('velocity_distill_weight',.25))*velocity_consistency
    z=loss.detach().new_zeros(())
    return {'loss':loss,'action_loss':s_out.action_loss.detach(),
            'action_loss_teacher':z,'distill_loss':velocity_consistency.detach(),
            'output_consistency_loss':z,'goal_loss':goal_loss.detach(),
            'goal_consistency_loss':goal_consistency.detach(),
            'grfd_ema_step':model.grfd_ema_step.detach().float()}


@torch.no_grad()
def update_grfd_ema(model):
    step=int(model.grfd_ema_step.item())
    rate=min(step/max(model.ema_rampup_steps,1),1.)
    decay=model.ema_decay_init+(model.ema_decay_final-model.ema_decay_init)*rate
    for key,student in [('vlm',model.qwen_vl_interface),
                        ('action_head',model.action_model),
                        ('goal',model.grfd_goal_head),
                        ('motion',model.grfd_motion_token)]:
        ema_update_modules(model.grfd_teacher[key],student,decay)
    model.grfd_ema_step.add_(1)
    model.grfd_teacher.eval()


@torch.inference_mode()
def predict_grfd(model,examples,batch_images):
    poses=[]
    for i,ex in enumerate(examples):
        if 'state' not in ex:
            raise ValueError(f'GRFD inference sample {i} lacks current EEF state; enable RIDE_GRFD_PASS_STATE=1 in the benchmark client')
        state=np.asarray(ex['state'],dtype=np.float32).reshape(-1)
        if state.size != 8 or not np.isfinite(state).all():
            raise ValueError(f'GRFD sample {i}: expected raw 8D proprioception, got shape {state.shape}')
        poses.append(state[:6])
    memory=model._ecsd_encode_memory(model.qwen_vl_interface,batch_images,
        [ex['lang'] for ex in examples],model.qwen_vl_interface.processor.tokenizer)
    curr=torch.tensor(np.stack(poses),device=memory.device,dtype=torch.float32)
    goal=model.grfd_goal_head(memory)
    memory=model.grfd_motion_token(memory,curr,goal)
    with torch.autocast('cuda',dtype=torch.float32):
        pred=model.action_model.predict_action(memory,None)
    return {'normalized_actions':pred.detach().cpu().numpy()}
