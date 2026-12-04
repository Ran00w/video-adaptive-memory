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

# protocol split: 4 dynamic papers (pruemerge/scissor/eadaprune/twostage) + 2 static
# baselines (vidcom2/vista). The *_fixed / *_dyn entries are the swapped-budget
# ablations kept from the first pass.
METHODS = ["pruemerge", "pruemerge_fixed", "scissor", "eadaprune", "twostage",
           "vidcom2", "vista", "vista_dyn",
           # E1-E4 controls (docs/EXPERIMENT_SPEC_dyn_budget.md)
           "randbudget", "divprune_fixed", "antisignal", "novelty_alloc",
           "twostage_centered"]


def build(name: str, param: float, **opts):
    import os

    from ..budget import CenteredSpectralBudget, FixedBudget, NoveltyAllocBudget, RandomBudget, TableBudget
    from ..selectors import make_selector
    from .base import PolicyMethod

    if name == "randbudget":                  # E1: random per-sample budget, DivPrune selector
        return PolicyMethod(policy=RandomBudget(param, cv=float(opts.pop("cv", 0.35))),
                            operator=make_selector("divprune", **opts),
                            name="randbudget", family="control (random budget)")
    if name == "divprune_fixed":              # E1/E3 control: fixed budget, DivPrune selector
        return PolicyMethod(policy=FixedBudget(param), operator=make_selector("divprune", **opts),
                            name="divprune_fixed", family="control (fixed budget)")
    if name == "antisignal":                  # E2: mirrored budget table (hard samples get less)
        return PolicyMethod(policy=TableBudget(param, path=os.environ.get("ANTISIGNAL_TABLE")),
                            operator=make_selector("divprune", **opts),
                            name="antisignal", family="control (anti-signal)")
    if name == "novelty_alloc":               # E3: same total, redistributed by temporal novelty
        return PolicyMethod(policy=NoveltyAllocBudget(param), operator=make_selector("divprune", **opts),
                            name="novelty_alloc", family="control (L1 novelty)")
    if name == "twostage_centered":           # E4: 2608.03112 on the centred correlation spectrum
        return PolicyMethod(policy=CenteredSpectralBudget(param), operator=make_selector("divprune", **opts),
                            name="twostage_centered", family="control (centred spectral)")
    if name == "pruemerge":                    # dynamic: IQR count x calibrated scale
        return PruMerge(adaptive=True, scale=param, **opts)
    if name == "pruemerge_fixed":              # ablation: fixed per-frame ratio
        return PruMerge(adaptive=False, ratio=param, **opts)
    if name == "scissor":
        return Scissor(tau=param, **opts)
    if name == "eadaprune":
        return make_eadaprune(tau=param, **opts)
    if name == "twostage":                     # Content-Aware adaptive pruning
        return make_twostage(kappa=param, **opts)
    if name == "vidcom2":
        return make_vidcom2_static(ratio=param, **opts)
    if name == "vista":                        # static baseline: fixed budget
        return Vista(total_ratio=param, static_budget=True, **opts)
    if name == "vista_dyn":                    # ablation: query-guided budget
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