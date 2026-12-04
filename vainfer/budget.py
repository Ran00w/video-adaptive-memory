"""Budget policies: decide HOW MANY visual tokens survive, decoupled from WHICH ones.

The experiment protocol compares budget policy and token selector separately
(docs/PROTOCOL.md, blocks A/B). Every policy returns per-frame counts so that
the same policy can drive any selector, and every policy exposes a single
scalar knob (param) that is monotone in the produced budget, which is what
calibration by bisection needs.

Policies implemented here
-------------------------
fixed            : k = round(R * N) per sample                      (static baseline)
energy           : E-AdaPrune (arXiv 2603.05950) eq.(6) - smallest rank that
                   keeps tau of the spectral energy of the visual features
spectral_decay   : Content-Aware two-stage (arXiv 2608.03112) - beta = kappa/alpha,
                   alpha = decay rate fitted on the top-K eigenvalues
frame_uniqueness : VidCom^{2} (EMNLP'25) - per-frame budget scaled by frame
                   uniqueness probability
vista_segment    : Vista-LLM (ACL'26) eq.(5) - segment-level query relevance with
                   a per-frame floor b_min
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch

from .tokens import VisualTokens, per_frame_counts


# --------------------------------------------------------------------- helpers
def _as_tokens_per_frame(tokens: VisualTokens) -> List[int]:
    return [int(c) for c in tokens.tokens_per_frame]


def split_total(total: int, tokens: VisualTokens) -> List[int]:
    return per_frame_counts(total, _as_tokens_per_frame(tokens))


def spectral_energy_rank(feats: torch.Tensor, tau: float) -> int:
    """Smallest k whose cumulative squared-singular-value energy >= tau (E-AdaPrune)."""
    x = feats.float()
    if x.numel() == 0:
        return 0
    n = int(min(x.shape))
    s = torch.linalg.svdvals(x)
    e = s[:n].pow(2)
    cum = torch.cumsum(e, dim=0) / e.sum().clamp_min(1e-12)
    k = int(torch.searchsorted(cum, torch.tensor(float(tau), device=cum.device)).item()) + 1
    return max(1, min(n, k))


def spectral_decay_alpha(feats: torch.Tensor, k_eigs: int = 32) -> float:
    """Fit log(lambda_n) = log A - alpha * n on the top eigenvalues (Content-Aware)."""
    x = feats.float()
    n = int(min(x.shape))
    k = int(min(k_eigs, n))
    if k < 3:
        return 1.0
    try:
        _, s, _ = torch.svd_lowrank(x, q=min(k + 8, n), niter=2)
    except Exception:
        s = torch.linalg.svdvals(x)[:k]
    s = torch.sort(s, descending=True).values[:k]
    lam = s.pow(2).clamp_min(1e-12)
    n_idx = torch.arange(1, k + 1, dtype=torch.float32, device=lam.device)
    y = torch.log(lam)
    # least squares slope of y = a + b*n  -> b = -alpha
    n_mean, y_mean = n_idx.mean(), y.mean()
    num = ((n_idx - n_mean) * (y - y_mean)).sum()
    den = ((n_idx - n_mean) ** 2).sum().clamp_min(1e-12)
    slope = (num / den).item()
    return float(max(0.01, -slope))


# ---------------------------------------------------------------------- policy
class BudgetPolicy:
    """Base class. param is the scalar knob used by calibration."""

    name = "base"
    #: +1 -> larger param means larger budget, -1 -> the opposite
    direction = 1

    def __init__(self, param: float):
        self.param = float(param)

    def set_param(self, value: float) -> "BudgetPolicy":
        self.param = float(value)
        return self

    def param_bounds(self) -> tuple:
        raise NotImplementedError

    def counts(self, tokens: VisualTokens) -> List[int]:
        raise NotImplementedError

    def total(self, tokens: VisualTokens) -> int:
        return int(sum(self.counts(tokens)))

    def describe(self) -> dict:
        return {"policy": self.name, "param": self.param}


class FixedBudget(BudgetPolicy):
    """k = round(r * N) per video window; 'r' is the requested retention."""

    name = "fixed"

    def param_bounds(self):
        return (0.01, 1.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        r = float(min(max(self.param, 0.0), 1.0))
        return split_total(int(round(r * tokens.n)), tokens)


class EnergyBudget(BudgetPolicy):
    """E-AdaPrune: keep the smallest rank that preserves tau of the spectral energy.

    tau is a ratio in (0, 1]; larger tau -> larger budget. Note the paper applies
    it per image; here it is applied per video window (all frames stacked), which
    is the natural analogue for a video window and is documented in
    docs/METHOD_SPECS.md.
    """

    name = "energy"

    def param_bounds(self):
        return (0.5, 0.99999)

    def counts(self, tokens: VisualTokens) -> List[int]:
        k = spectral_energy_rank(tokens.feats, float(min(max(self.param, 0.0), 1.0)))
        return split_total(k, tokens)


class SpectralDecayBudget(BudgetPolicy):
    """Content-Aware two-stage: retention beta = kappa / alpha, alpha from eig-decay."""

    name = "spectral_decay"

    def param_bounds(self):
        return (0.005, 12.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        alpha = spectral_decay_alpha(tokens.feats)
        beta = float(np.clip(self.param / alpha, 0.0, 1.0))
        return split_total(int(round(beta * tokens.n)), tokens)


class FrameUniquenessBudget(BudgetPolicy):
    """VidCom^2 stage-1: per-frame retention scaled by frame uniqueness.

    scores_t = -mean cosine distance of frame t to the global video center,
    probs = softmax((scores - max)/temp), scale_t = base * (1 + p_t - mean(p)).
    With base = requested retention this reproduces the official behaviour.
    """

    name = "frame_uniqueness"
    temp = 0.01

    def param_bounds(self):
        return (0.01, 1.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        base = float(np.clip(self.param, 0.0, 1.0))
        fm = tokens.frame_means().float()
        fm = torch.nn.functional.normalize(fm, dim=-1)
        vid_center = torch.nn.functional.normalize(fm.mean(dim=0, keepdim=True), dim=-1)
        sim = (fm * vid_center).sum(dim=-1)          # (T,) higher = more redundant
        scores = -sim
        probs = torch.softmax((scores - scores.max()) / self.temp, dim=0)
        scales = (base * (1 + probs - probs.mean())).clamp(max=1.0)
        counts = []
        for s, n in zip(scales.tolist(), _as_tokens_per_frame(tokens)):
            counts.append(int(max(1, min(n, round(s * n)))))
        return counts


class VistaSegmentBudget(BudgetPolicy):
    """Vista-LLM eq.(5): B(S_m) = |S_m| * b_min + a_m * (B_total - T * b_min).

    Segments are cut where the cosine similarity of consecutive frame means drops
    below 'tau_seg'. 'param' is the total budget ratio B_total / N; b_min is fixed.
    """

    name = "vista_segment"

    def __init__(self, param: float, tau_seg: float = 0.80, b_min: float = 0.05,
                 query: Optional[torch.Tensor] = None):
        super().__init__(param)
        self.tau_seg = float(tau_seg)
        self.b_min = float(b_min)
        self.query = query

    def segments(self, tokens: VisualTokens) -> List[List[int]]:
        fm = torch.nn.functional.normalize(tokens.frame_means().float(), dim=-1)
        T = fm.shape[0]
        if T <= 1:
            return [list(range(T))]
        sims = (fm[:-1] * fm[1:]).sum(dim=-1).tolist()
        segs, cur = [], [0]
        for i, s in enumerate(sims):
            if s < self.tau_seg:
                segs.append(cur)
                cur = [i + 1]
            else:
                cur.append(i + 1)
        segs.append(cur)
        return segs

    def counts(self, tokens: VisualTokens) -> List[int]:
        segs = self.segments(tokens)
        T = tokens.num_frames
        n_pf = _as_tokens_per_frame(tokens)
        b_total = int(round(float(np.clip(self.param, 0.0, 1.0)) * tokens.n))
        floor = max(1, int(round(self.b_min * min(n_pf)))) if n_pf else 1
        floor_total = min(b_total, floor * T)
        rest = max(0, b_total - floor_total)

        # segment prototypes -> relevance to query (falls back to uniformity)
        if self.query is not None:
            q = torch.nn.functional.normalize(self.query.float().view(-1), dim=-1)
            prots = []
            for seg in segs:
                m = tokens.feats[torch.as_tensor(
                    [i for f in seg for i in range(sum(n_pf[:f]), sum(n_pf[:f + 1]))])].float().mean(0)
                prots.append(torch.nn.functional.normalize(m, dim=-1))
            prots = torch.stack(prots)
            rel = (prots * q).sum(dim=-1)
        else:
            rel = torch.zeros(len(segs))
        alpha = torch.softmax(rel, dim=0)

        counts = [0] * T
        for si, seg in enumerate(segs):
            bonus = alpha[si].item() * rest
            per_frame = floor + bonus / len(seg)
            for f in seg:
                counts[f] = int(max(0, min(n_pf[f], round(per_frame))))
        # repair rounding so that sum(counts) == b_total (as close as possible)
        diff = b_total - sum(counts)
        order = np.argsort([-n for n in n_pf])
        i = 0
        guard = 0
        while diff != 0 and guard < 10 * T * max(1, max(n_pf)):
            f = int(order[i % T])
            step = 1 if diff > 0 else -1
            if 0 <= counts[f] + step <= n_pf[f]:
                counts[f] += step
                diff -= step
            i += 1
            guard += 1
        return counts


POLICIES = {
    "fixed": FixedBudget,
    "energy": EnergyBudget,
    "spectral_decay": SpectralDecayBudget,
    "frame_uniqueness": FrameUniquenessBudget,
    "vista_segment": VistaSegmentBudget,
}


def make_policy(name: str, param: float, **kwargs) -> BudgetPolicy:
    if name not in POLICIES:
        raise KeyError(f"unknown budget policy {name!r}; available: {sorted(POLICIES)}")
    return POLICIES[name](param, **kwargs)

# ===================================================================== controls
class RandomBudget(BudgetPolicy):
    """E1 control: per-sample retention drawn from a lognormal matched to
    mean = param and coefficient of variation = cv. Seeded by a hash of the
    feature tensor, so a re-run of the same sample draws the same budget."""

    name = "random_budget"

    def __init__(self, param: float, cv: float = 0.35, seed: int = 0):
        super().__init__(param)
        self.cv = float(cv)
        self.seed = int(seed)

    def param_bounds(self):
        return (0.02, 1.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        import hashlib
        import random
        key = int(hashlib.md5(tokens.feats[:4].float().detach().cpu().numpy().tobytes())
                  .hexdigest()[:8], 16)
        rng = random.Random(self.seed * 1000003 + key)
        sig = math.sqrt(math.log(1.0 + self.cv ** 2))        # exact CV match
        ln_mu = math.log(max(float(self.param), 1e-6)) - sig ** 2 / 2
        r = min(1.0, max(0.01, rng.lognormvariate(ln_mu, sig)))
        return split_total(int(round(r * tokens.n)), tokens)


class TableBudget(BudgetPolicy):
    """Per-sample retention read from a qid -> r table.

    Used for the anti-signal control (E2): the table is the mirror image of an
    adaptive method's realised budget, so mean and variance are matched by
    construction and only the *direction* of the signal flips.
    """

    name = "table_budget"

    def __init__(self, param: float, table: Optional[dict] = None, path: Optional[str] = None):
        super().__init__(param)
        self.table = dict(table or {})
        if path:
            import json
            with open(path) as f:
                self.table.update(json.load(f))

    def param_bounds(self):
        return (0.02, 1.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        r = float(self.table.get(tokens.meta.get("qid"), self.param))
        r = min(1.0, max(0.0, r))
        return split_total(int(round(r * tokens.n)), tokens)


class NoveltyAllocBudget(BudgetPolicy):
    """E3: total budget is FIXED at round(param * N); it is only redistributed
    across frames by causal temporal novelty nov[t] = 1 - cos(f_t, f_{t-1}).

    Every frame keeps at least floor_frac of an equal share, so no frame starves.
    """

    name = "novelty_alloc"
    floor_frac = 0.25

    def param_bounds(self):
        return (0.02, 1.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        total = int(round(float(self.param) * tokens.n))
        fm = torch.nn.functional.normalize(tokens.frame_means().float(), dim=-1)
        T = fm.shape[0]
        if T == 1:
            return split_total(total, tokens)
        nov = torch.ones(T, device=fm.device)
        nov[1:] = (1.0 - (fm[1:] * fm[:-1]).sum(-1)).clamp_min(1e-4)
        w = nov / nov.sum()
        n_pf = _as_tokens_per_frame(tokens)
        w = torch.maximum(w, torch.full_like(w, self.floor_frac / T))
        w = w / w.sum()
        counts = [int(max(1, min(n, round(float(wi) * total)))) for wi, n in zip(w.tolist(), n_pf)]
        # clipping at each frame's capacity drops tokens; redistribute the remainder
        # so that sum(counts) == total (the policy's whole point is a FIXED total)
        diff = int(min(total, tokens.n)) - sum(counts)
        order = sorted(range(T), key=lambda i: -n_pf[i])
        i, guard = 0, 0
        while diff != 0 and guard < 10 * tokens.n:
            f = order[i % T]
            step = 1 if diff > 0 else -1
            if 0 <= counts[f] + step <= n_pf[f]:
                counts[f] += step
                diff -= step
            i += 1
            guard += 1
        return counts


class CenteredSpectralBudget(BudgetPolicy):
    """E4: 2608.03112 measured on the *correlation* matrix (L2-normalise then
    mean-centre), so the spectrum reflects correlation structure instead of the
    mean direction. beta = kappa / alpha, alpha = slope of log eigenvalue vs rank."""

    name = "centered_spectral"
    k_eigs = 32

    def param_bounds(self):
        return (0.005, 12.0)

    def counts(self, tokens: VisualTokens) -> List[int]:
        x = torch.nn.functional.normalize(tokens.feats.float(), dim=-1)
        x = x - x.mean(0, keepdim=True)
        lam = torch.linalg.svdvals(x)[: self.k_eigs].pow(2).clamp_min(1e-12)
        n_idx = torch.arange(1, lam.numel() + 1, dtype=lam.dtype, device=lam.device)
        y = lam.log()
        nm, ym = n_idx.mean(), y.mean()
        alpha = float(max(0.01, -(((n_idx - nm) * (y - ym)).sum()
                                 / ((n_idx - nm) ** 2).sum().clamp_min(1e-12))))
        beta = float(min(1.0, max(0.0, self.param / alpha)))
        return split_total(int(round(beta * tokens.n)), tokens)
