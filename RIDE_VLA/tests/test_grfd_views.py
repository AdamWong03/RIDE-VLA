import importlib.util,sys,random
from pathlib import Path
from PIL import Image
import numpy as np
import pytest
p=Path(__file__).resolve().parents[2]/'ride_vla/frameworks/grfd_views.py'
s=importlib.util.spec_from_file_location('grfd_views',p)
m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)

def test_shape_order_and_determinism():
    im0=Image.fromarray(np.arange(64*64*3,dtype=np.uint8).reshape(64,64,3))
    im1=Image.new('RGB',(64,64),(0,255,0))
    a=m.augment_view_pair([im0,im1],rng=random.Random(3),scene_probability=1.,wrist_dropout=0)
    b=m.augment_view_pair([im0,im1],rng=random.Random(3),scene_probability=1.,wrist_dropout=0)
    assert a[0].size==im0.size and a[1].size==im1.size
    assert np.array_equal(a[0],b[0])
    assert np.array_equal(a[1],im1)
    assert not np.array_equal(a[0],im0)

def test_explicit_simulator_pair_is_used_without_warp():
    im0=Image.new('RGB',(32,32),'red'); im1=Image.new('RGB',(32,32),'green')
    paired=[Image.new('RGB',(32,32),'blue'),im1.copy()]
    out=m.augment_view_pair([im0,im1],rng=random.Random(0),explicit_pair=paired)
    assert np.array_equal(out[0],paired[0])
    assert out[0] is not paired[0]
    with pytest.raises(ValueError):m.augment_view_pair([im0],rng=random.Random(0))
