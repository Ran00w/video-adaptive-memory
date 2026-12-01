"""VidCom^2 - Video Compression Commander (EMNLP 2025, arXiv 2505.14454).

Official code: https://github.com/xuyang-liu16/VidCom2 (Apache-2.0), see
token_compressor/vidcom2/vidcom2.py and token_compressor/vidcom2/models/qwen3_vl.py.

Two stages:
  1. frame compression adjustment: per-frame budget scaled by frame uniqueness,
     scale_t = base * (1 + p_t - mean(p)), p = softmax(-sim_t / temp);
  2. adaptive token compression: keep the k_t tokens that are LEAST similar to
     both the global video centre and their own frame centre (multi-scale
     Gaussian kernels on the lowest-variance half of the channels).

Static baseline as used in the protocol: stage 1 with a constant scale (the
official "uniform" setting), i.e. FrameUniquenessBudget with base = R and the
scale term disabled -> use FixedBudget. Dynamic variant: FrameUniquenessBudget.
"""
from __future__ import annotations

from typing import Dict

from ..budget import FixedBudget, FrameUniquenessBudget
from ..selectors import VidCom2Selector
from .base import PolicyMethod


def make_vidcom2_static(ratio: float = 0.25, **kw) -> PolicyMethod:
    """Static VidCom2: uniform per-frame budget, VidCom2 scoring."""
    return PolicyMethod(policy=FixedBudget(ratio), operator=VidCom2Selector(**kw),
                        name="vidcom2", family="static")


def make_vidcom2_dynamic(base_scale: float = 0.25, **kw) -> PolicyMethod:
    """VidCom2 with its native frame-uniqueness budget (dynamic)."""
    return PolicyMethod(policy=FrameUniquenessBudget(base_scale), operator=VidCom2Selector(**kw),
                        name="vidcom2-dyn", family="adaptive (frame uniqueness)")
