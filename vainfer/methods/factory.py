"""Method registry: one name -> one constructor, plus a fast output-count path.

Calibration needs K_i for many candidate params without running the selection
step (which is the expensive part for DivPrune/Scissor). Every method here is
constructed from a single scalar so bisection is well defined.
"""
from __future__ import annotations

from .eadaprune import make_eadaprune
from .pruemerge import PruMerge
from .scissor import Scissor
from .twostage import make_twostage
from .vidcom2 import make_vidcom2_static
from .vista import Vista

METHODS = ["pruemerge", "scissor", "eadaprune", "twostage", "vidcom2", "vista"]


def build(name: str, param: float, **opts):
    if name == "pruemerge":
        return PruMerge(adaptive=False, ratio=param, **opts)
    if name == "scissor":
        return Scissor(tau=param, **opts)
    if name == "eadaprune":
        return make_eadaprune(tau=param, **opts)
    if name == "twostage":                     # Content-Aware adaptive pruning
        return make_twostage(kappa=param, **opts)
    if name == "vidcom2":
        return make_vidcom2_static(ratio=param, **opts)
    if name == "vista":
        return Vista(total_ratio=param, **opts)
    raise KeyError(f"unknown method {name!r}; known: {METHODS}")


def n_out_of(method, tokens, ctx=None) -> int:
    """K_i without running the selection step when the budget policy is analytic."""
    policy = getattr(method, "policy", None)
    if policy is not None and hasattr(policy, "counts"):
        k = int(sum(policy.counts(tokens)))
        extra = int(getattr(method, "extra_aggregate", 0)) * tokens.num_frames
        return k + extra
    return int(method.compress(tokens, ctx).feats.shape[0])
