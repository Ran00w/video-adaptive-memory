"""Token selectors: decide WHICH visual tokens survive a given per-frame budget.

A selector is a pure function of (visual tokens, per-frame counts) and returns a
Compressed object. Keeping selectors separate from budget policies is what makes
the plug-in experiments in the protocol possible, e.g.
"Vista selector + E-AdaPrune budget".

Official references ported here
-------------------------------
visionzip   Yang et al., "VisionZip" (dominant + contextual tokens)
divprune    Alvar et al., "DivPrune" (arXiv 2406.08786) diversity selection
vidcom2     Liu et al., "Video Compression Commander" (EMNLP'25)
            https://github.com/xuyang-liu16/VidCom2 (Apache-2.0)
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F

from .tokens import Compressed, VisualTokens, compress_by_selection


# ------------------------------------------------------------------ importance
def importance_l2(tokens: VisualTokens) -> torch.Tensor:
    return tokens.feats.float().norm(dim=-1)


def importance_from_attention(attn: torch.Tensor, num_frames: int,
                              tokens_per_frame: Sequence[int]) -> torch.Tensor:
    """Column-sum attention received by each visual token, averaged over heads.

    attn: (heads, P, P) for a single frame, or (T, heads, P, P).
    Tokens are already 2x2-merged, so patch-level scores are averaged inside the
    2x2 block that formed each merged token.
    """
    if attn.dim() == 3:
        attn = attn.unsqueeze(0)
    a = attn.float().mean(dim=1)                       # (T, P, P)
    recv = a.mean(dim=-2)                              # (T, P) mean over queries
    out = []
    for t, n in enumerate(tokens_per_frame):
        p = recv[t]
        q = int(round((p.numel() / n) ** 0.5)) or 1
        if q * q * n == p.numel():
            out.append(p.view(q, q, -1).permute(2, 0, 1).reshape(n, -1).mean(-1))
        else:  # fall back to a uniform resample
            out.append(F.interpolate(p.view(1, 1, -1), size=n, mode="linear").view(-1))
    return torch.cat(out)


# ------------------------------------------------------------------- selectors
class Selector:
    name = "base"

    def select(self, tokens: VisualTokens, counts: Sequence[int],
               importance: Optional[torch.Tensor] = None, **kwargs) -> Compressed:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.name}>"


def _per_frame_topk(scores: torch.Tensor, counts: Sequence[int],
                    tokens_per_frame: Sequence[int], largest: bool = True) -> torch.Tensor:
    keep = []
    for sl, k in zip(frame_slices(tokens_per_frame), counts):
        if k <= 0:
            continue
        k = min(int(k), sl.stop - sl.start)
        idx = torch.topk(scores[sl], k=k, largest=largest, sorted=False).indices + sl.start
        keep.append(idx)
    if not keep:
        return torch.zeros(0, dtype=torch.long, device=scores.device)
    return torch.cat(keep).sort().values


def frame_slices(tokens_per_frame: Sequence[int]) -> List[slice]:
    """Slices of the flat token axis, one per frame (boundaries from tokens_per_frame)."""
    out, s = [], 0
    for c in tokens_per_frame:
        c = int(c)
        out.append(slice(s, s + c))
        s += c
    return out


class UniformSelector(Selector):
    name = "uniform"

    def select(self, tokens, counts, importance=None, **kw):
        keep = []
        for sl, k in zip(frame_slices(tokens.tokens_per_frame), counts):
            m = sl.stop - sl.start
            k = min(int(k), m)
            if k <= 0:
                continue
            if k == m:
                keep.append(torch.arange(sl.start, sl.stop, device=tokens.feats.device))
            else:
                pos = torch.linspace(0, m - 1, k).round().long() + sl.start
                keep.append(torch.unique(pos))
        idx = torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long)
        return compress_by_selection(tokens, idx, {"selector": self.name})


class RandomSelector(Selector):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def select(self, tokens, counts, importance=None, **kw):
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        keep = []
        for sl, k in zip(frame_slices(tokens.tokens_per_frame), counts):
            m = sl.stop - sl.start
            k = min(int(k), m)
            if k <= 0:
                continue
            perm = torch.randperm(m, generator=g)[:k].sort().values
            keep.append(perm + sl.start)
        idx = torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long)
        return compress_by_selection(tokens, idx, {"selector": self.name})


class L2Selector(Selector):
    name = "l2norm"

    def select(self, tokens, counts, importance=None, **kw):
        imp = importance if importance is not None else importance_l2(tokens)
        idx = _per_frame_topk(imp, counts, tokens.tokens_per_frame)
        return compress_by_selection(tokens, idx, {"selector": self.name})


class VisionZipSelector(Selector):
    """Dominant tokens by importance + contextual tokens sampled uniformly.

    Paper: Yang et al. 2025, dominant:contextual ~ 5.4 : 1 at moderate budgets.
    We expose dominant_ratio instead of a fixed split.
    """

    name = "visionzip"

    def __init__(self, dominant_ratio: float = 0.844):
        self.dominant_ratio = float(dominant_ratio)

    def select(self, tokens, counts, importance=None, **kw):
        imp = importance if importance is not None else importance_l2(tokens)
        keep = []
        for sl, k in zip(frame_slices(tokens.tokens_per_frame), counts):
            m = sl.stop - sl.start
            k = min(int(k), m)
            if k <= 0:
                continue
            k_dom = max(1, int(round(self.dominant_ratio * k))) if k > 1 else 1
            k_ctx = k - k_dom
            dom = torch.topk(imp[sl], k=k_dom, largest=True, sorted=False).indices
            dom_set = torch.zeros(m, dtype=torch.bool, device=imp.device)
            dom_set[dom] = True
            rest = torch.nonzero(~dom_set).view(-1)
            if k_ctx > 0 and rest.numel() > 0:
                sel = torch.linspace(0, rest.numel() - 1, min(k_ctx, rest.numel())).round().long()
                ctx = rest[sel]
                idx = torch.cat([dom, ctx])
            else:
                idx = dom
            keep.append(idx.sort().values + sl.start)
        idx = torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long)
        return compress_by_selection(tokens, idx, {"selector": self.name})


class DivPruneSelector(Selector):
    """Greedy diversity (k-center) selection over the whole window.

    DivPrune selects the token subset maximising pairwise cosine diversity by
    greedy farthest-point sampling: start from the mean-nearest token, then always
    add the token with the smallest maximum similarity to the selected set.
    Complexity O(k * N) with chunked matmuls.
    """

    name = "divprune"

    def select(self, tokens, counts, importance=None, **kw):
        k = int(sum(int(c) for c in counts))
        n = tokens.n
        k = max(1, min(k, n))
        x = F.normalize(tokens.feats.float(), dim=-1)
        # start: token closest to the global mean (most "central" token)
        mu = F.normalize(x.mean(dim=0, keepdim=True), dim=-1)
        first = int(torch.argmax(x @ mu.t()).item())
        selected = torch.full((k,), -1, dtype=torch.long, device=x.device)
        selected[0] = first
        sim_max = (x @ x[first:first + 1].t()).view(-1)      # (N,) max similarity to selected set
        for i in range(1, k):
            sim_max[selected[:i]] = 2.0
            nxt = int(torch.argmin(sim_max).item())
            selected[i] = nxt
            sim_max = torch.maximum(sim_max, (x @ x[nxt:nxt + 1].t()).view(-1))
        return compress_by_selection(tokens, selected.sort().values,
                                     {"selector": self.name})


# --------------------------------------------------------------- VidCom2 scorer
def vidcom2_scores(feats: torch.Tensor, tpf: int, low_var_ratio: float = 0.5):
    """Official VidCom2 scoring (token_compressor/vidcom2/vidcom2.py).

    Returns (vid_score + frame_score) with LOW values = more distinctive tokens.
    """
    x = feats.float()
    var = x.var(dim=0, unbiased=False)
    k = max(1, int(x.shape[-1] * low_var_ratio))
    _, low_idx = torch.topk(var, k=k, largest=False)
    sel = x[:, low_idx]

    frames = sel.view(-1, tpf, sel.shape[-1])
    frames = F.normalize(frames, dim=-1)
    vid_center = frames.mean(dim=(0, 1), keepdim=True)
    frame_center = frames.mean(dim=1, keepdim=True)
    alphas = [2.0 ** i for i in range(-3, 2)]

    def gauss(t, c):
        d = ((t - c) ** 2).sum(dim=-1)
        return sum(torch.exp(-d / (2 * a)) for a in alphas)

    v = gauss(frames, vid_center)
    f = gauss(frames, frame_center)
    return (v + f).view(-1), v.mean(dim=1), f


class VidCom2Selector(Selector):
    """VidCom2 stage-2: keep the k least similar tokens per frame (largest outliers)."""

    name = "vidcom2"

    def __init__(self, low_var_ratio: float = 0.5):
        self.low_var_ratio = float(low_var_ratio)

    def select(self, tokens, counts, importance=None, **kw):
        n_pf = [int(c) for c in tokens.tokens_per_frame]
        if len(set(n_pf)) != 1:
            raise ValueError("VidCom2 selector expects a constant number of tokens per frame")
        scores, _, _ = vidcom2_scores(tokens.feats, n_pf[0], self.low_var_ratio)
        keep = _per_frame_topk(scores, counts, tokens.tokens_per_frame, largest=False)
        return compress_by_selection(tokens, keep, {"selector": self.name})


SELECTORS = {
    "uniform": UniformSelector,
    "random": RandomSelector,
    "l2norm": L2Selector,
    "visionzip": VisionZipSelector,
    "divprune": DivPruneSelector,
    "vidcom2": VidCom2Selector,
}


def make_selector(name: str, **kwargs) -> Selector:
    if name not in SELECTORS:
        raise KeyError(f"unknown selector {name!r}; available: {sorted(SELECTORS)}")
    return SELECTORS[name](**kwargs)
