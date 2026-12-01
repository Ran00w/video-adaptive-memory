"""E-AdaPrune (arXiv 2603.05950) - energy-driven adaptive token budget.

The method only decides HOW MANY tokens to keep: the smallest rank k* whose
cumulative squared-singular-value energy reaches tau (eq. 6 / Algorithm 1). The
original paper plugs this budget into an existing selector (FastV, VisionZip,
PyramidDrop). Here the selector is configurable and defaults to VisionZip, the
pre-LLM selector the paper also reports, because the unified protocol prunes
before the LLM (FastV prunes inside the LLM, which is a different latency model).

No official code was released; this is implemented from the paper.
"""
from __future__ import annotations

import torch

from ..budget import EnergyBudget
from ..selectors import make_selector
from .base import PolicyMethod


def make_eadaprune(tau: float = 0.99, selector: str = "visionzip", **sel_kwargs) -> PolicyMethod:
    return PolicyMethod(
        policy=EnergyBudget(tau),
        operator=make_selector(selector, **sel_kwargs),
        name="eadaprune",
        family="adaptive (budget only)",
    )
