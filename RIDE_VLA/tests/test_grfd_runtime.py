"""Train-path test: fake VLM/GR00T attention validates fresh variant integration."""
import importlib.util,sys, types
from pathlib import Path
import numpy as np, torch
from torch import nn
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
# Import the runtime with its real relative imports through a minimal package.
for name,sub in [('ride_vla',ROOT/'ride_vla'),('ride_vla.frameworks',ROOT/'ride_vla/frameworks')]:
    m=types.ModuleType(name);m.__path__=[str(sub)];sys.modules[name]=m
from ride_vla.frameworks import grfd_runtime
from test_ecsd_core import FakeActionHead

class FakeVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.feats=nn.Linear(3,8)

class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.train_variant='grfd'
        self.qwen_vl_interface=FakeVLM()
        self.action_model=FakeActionHead()
        self.action_model.state_encoder=None
        self.hidden_dim=8
        self.num_latent_action_query=2
        self.ecsd_visual_budget=3
        self.config=types.SimpleNamespace(framework=types.SimpleNamespace(grfd={
            'visual_budget':3, 'repeated_diffusion_steps':2,'distill_warmup_steps':2,
            'goal_weight':2.,'view_goal_weight':.1,'velocity_distill_weight':.25,
            'scene_affine_prob':.5,'wrist_dropout_prob':.0,
        }))
        self.ema_decay_init=.99
        self.ema_decay_final=.999
        self.ema_rampup_steps=5
        grfd_runtime.init_grfd(self)
    def _ecsd_encode_memory(self,vlm,images,instructions,tokenizer,*,no_grad=False):
        # Must retain gradients from the student image encoder to the head.
        x=torch.tensor(np.array([np.stack([np.asarray(im).mean((0,1)) for im in pair]).mean(0)
                        for pair in images]),dtype=torch.float32)/255.
        features=vlm.feats(x)
        return features[:,None,:].expand(-1,5,-1).clone()
    def _sample_perturbed_views(self,images,instructions):
        return images,instructions
    def _prep_action_tensors(self, actions,state,device,dtype):
        return torch.tensor(actions,device=device,dtype=dtype),None


def test_full_train_backward_teacher_ema():
    m=FakeModel()
    imgs=[[Image.new('RGB',(16,16),color=(128,70,20)),Image.new('RGB',(16,16),'red')] for _ in range(2)]
    q=np.zeros((2,5,8),dtype=np.float32)
    q[:,4,0]=.4
    acts=np.random.default_rng(2).standard_normal((2,4,4)).astype('float32')
    out=grfd_runtime.forward_grfd(m,imgs,['pick block','place bowl'],acts,list(q),None)
    assert out['loss'].isfinite()
    out['loss'].backward()
    assert m.qwen_vl_interface.feats.weight.grad is not None
    assert m.grfd_goal_head.net[-1].weight.grad is not None
    assert m.grfd_motion_token.net[-1].weight.grad is not None
    assert all(p.grad is None for p in m.grfd_teacher.parameters())
    grfd_runtime.update_grfd_ema(m)
    assert int(m.grfd_ema_step)==1


def test_inference_missing_state_fails_before_model_forward():
    m=FakeModel()
    import pytest
    with pytest.raises(ValueError,match='lacks current EEF state'):
        grfd_runtime.predict_grfd(m,[{'lang':'pick','image':[]}],[])
