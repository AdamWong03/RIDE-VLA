"""View augmentation for GRFD: differentiates proxy image warps from real camera poses.

A 2-D warp is NOT physically equivalent to translating an RGB camera in 3-D.
This augmenter is only a bounded training regularizer. Exact re-rendered
scene-camera observations can be supplied by a future dataset as paired_views;
they must share the underlying MuJoCo state and action targets.
"""
from __future__ import annotations

import random
from typing import Sequence
import numpy as np
from PIL import Image, ImageOps


def scene_affine(image: Image.Image, *, rng: random.Random, degrees: float = 7.,
                 shift: float = .06, scale_range=(.94, 1.06)) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")
    import math
    angle=math.radians(rng.uniform(-degrees,degrees))
    scale=rng.uniform(*scale_range)
    c=math.cos(angle)/scale
    s=math.sin(angle)/scale
    w,h=image.size
    dx=rng.uniform(-shift,shift)*w
    dy=rng.uniform(-shift,shift)*h
    x0=(w-1)*.5
    y0=(h-1)*.5
    # inverse affine x'=a*x+b*y+c0, y'=d*x+e*y+f0
    a,b=c,s
    d,e=-s,c
    c0=x0-a*x0-b*y0-dx
    f0=y0-d*x0-e*y0-dy
    return image.transform((w,h),Image.Transform.AFFINE,(a,b,c0,d,e,f0),
                           resample=Image.Resampling.BILINEAR,
                           fillcolor=(122,122,122))


def augment_view_pair(images: Sequence[Image.Image], *, rng: random.Random,
                      scene_probability: float=.65, wrist_dropout: float=.05,
                      explicit_pair=None) -> list[Image.Image]:
    """Two-camera input: scene camera index 0, wrist camera index 1.

    Preserve view *order* even on dropout. The first camera is visually
    transformed; wrist dropout is rare and never applied if it is the only view.
    Verified exact simulator re-renders override the proxy scene warp.
    """
    if len(images)!=2 or not all(isinstance(i,Image.Image) for i in images):
        raise ValueError("GRFD requires two ordered PIL images (scene,wrist)")
    if explicit_pair is not None:
        if len(explicit_pair)!=2 or any(i.size!=j.size for i,j in zip(images,explicit_pair)):
            raise ValueError("paired camera views must match original count and size")
        return [i.copy() for i in explicit_pair]
    out=[i.copy() for i in images]
    if rng.random()<scene_probability:
        out[0]=scene_affine(out[0],rng=rng)
    if rng.random()<wrist_dropout:
        out[1]=Image.new('RGB',out[1].size,(122,122,122))
    return out
