"""PruMerge / PruMerge+ (arXiv 2403.15388) - reference port.

Paper algorithm (per image):
  1. importance a_i = attention between the [CLS] token and patch i in the last
     ViT layer (a sparse distribution);
  2. adaptive count via IQR outlier detection: keep tokens with
     a_i > Q3 + 1.5 * IQR  (PruMerge), or a fixed top-k ratio;
  3. merge: every kept token absorbs its 32 nearest neighbours (cosine on the
     layer's key vectors) with weights = class attention:
        x_i' = x_i + sum_{k in NN(i)} a_k * x_k
  4. one extra aggregated token: sum_j a_j * x_j over the pruned tokens;
     PruMerge+ replaces step 3/4 by spatially uniform sampling.

Deviations for the Qwen3-VL / EgoBlind setting (documented in METHOD_SPECS.md):
  * Qwen3-VL's ViT has no [CLS] token -> a_i is the mean attention *received* by
    each patch in the last ViT layer (column mean of the attention matrix),
    averaged inside each 2x2 merge block. This is the standard substitute used by
    later work for SigLIP-style encoders.
  * key vectors are not exposed by the HF Qwen3-VL implementation, so cosine
    similarity is computed on the projected visual tokens instead.
  * everything is done per frame (a video window is a stack of independent images),
    which is what the original video experiment does too.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from ..tokens import Compressed, VisualTokens
from .base import Method


def importance_for(tokens, ctx=None) -> torch.Tensor:
    """Per-token importance used by PruMerge and by the anti-signal control.

    The paper uses last-layer class attention; Qwen3-VL has no [CLS] token, so the
    fallback is the L2 norm of the projected feature.
    """
    imp = (ctx or {}).get("importance")
    if imp is None:
        imp = tokens.importance
    if imp is None:
        imp = tokens.feats.float().norm(dim=-1)
    return imp.float()


def iqr_count(scores: torch.Tensor, k: float = 1.5) -> int:
    """Number of outliers above the upper fence Q3 + k*IQR (paper's adaptive count)."""
    q1 = torch.quantile(scores, 0.25)
    q3 = torch.quantile(scores, 0.75)
    upper = q3 + k * (q3 - q1)
    return int((scores > upper).sum().item())


class PruMerge(Method):
    name = "pruemerge"
    family = "static+adaptive-count"

    def __init__(self, adaptive: bool = True, ratio: float = 0.25, cluster_k: int = 32,
                 plus: bool = False, extra_aggregate: bool = True,
                 policy=None, iqr_k: float = 1.5, seed: int = 0, scale: float = 1.0):
        self.adaptive = bool(adaptive)
        self.ratio = float(ratio)
        self.cluster_k = int(cluster_k)
        self.plus = bool(plus)
        self.extra_aggregate = bool(extra_aggregate)
        self.policy = policy          # optional BudgetPolicy: overrides ratio/adaptive count
        self.iqr_k = float(iqr_k)
        self.seed = int(seed)
        # adaptive count is IQR-based; 'scale' is the single calibrated knob that
        # keeps the per-frame shape while matching the target average budget.
        self.scale = float(scale)
        self.name = "pruemerge+" if self.plus else "pruemerge"

    # ---- calibration -------------------------------------------------------
    def param(self) -> float:
        if self.policy is not None:
            return self.policy.param
        return self.scale if self.adaptive else self.ratio

    def set_param(self, value: float) -> "PruMerge":
        if self.policy is not None:
            self.policy.set_param(value)
        elif self.adaptive:
            self.scale = float(value)
        else:
            self.ratio = float(value)
        return self

    def param_bounds(self):
        if self.policy is not None:
            return self.policy.param_bounds()
        # native IQR count keeps only ~2% of these features, so the calibrated
        # scale has to reach ~30-40x to match R50/R75
        return (0.05, 200.0) if self.adaptive else (0.01, 1.0)

    def describe(self) -> Dict:
        d = {"method": self.name, "adaptive": self.adaptive, "ratio": self.ratio,
             "scale": self.scale,
             "cluster_k": self.cluster_k, "extra_aggregate": self.extra_aggregate}
        if self.policy is not None:
            d.update(self.policy.describe())
        return d

    # ---- compression ------------------------------------------------------
    def compress(self, tokens: VisualTokens, ctx: Optional[Dict] = None) -> Compressed:
        imp = importance_for(tokens, ctx)

        n_pf = [int(c) for c in tokens.tokens_per_frame]
        counts = self.policy.counts(tokens) if self.policy is not None else None

        rows: List[torch.Tensor] = []
        anchors: List[int] = []
        offset = 0
        for t, n in enumerate(n_pf):
            frame_imp = imp[offset:offset + n]
            if counts is not None:
                k = int(min(max(counts[t], 0), n))
            elif self.adaptive:
                k = min(n, max(1, int(round(self.scale * iqr_count(frame_imp, self.iqr_k)))))
            else:
                k = max(1, min(n, int(round(self.ratio * n))))
            x = tokens.feats[offset:offset + n].float()
            xn = F.normalize(x, dim=-1)
            idx = torch.topk(frame_imp, k=k, largest=True, sorted=False).indices
            x_sel = x[idx]
            a_sel = frame_imp[idx]

            row = torch.zeros((k, tokens.n), dtype=torch.float32, device=x.device)
            row[torch.arange(k, device=x.device), idx + offset] = 1.0
            anchors.extend((idx + offset).tolist())

            if self.plus:
                # supplement: spatially uniform tokens from the pruned set
                mask = torch.ones(n, dtype=torch.bool, device=x.device)
                mask[idx] = False
                rest = torch.nonzero(mask).view(-1)
                k_sup = min(rest.numel(), k)
                if k_sup > 0:
                    pos = torch.linspace(0, rest.numel() - 1, k_sup).round().long()
                    sup = rest[pos]
                    row_sup = torch.zeros((k_sup, tokens.n), dtype=torch.float32, device=x.device)
                    row_sup[torch.arange(k_sup, device=x.device), sup + offset] = 1.0
                    row = torch.cat([row, row_sup], dim=0)
                    anchors.extend((sup + offset).tolist())
            else:
                # merge: each kept token absorbs the nearest candidates
                sim = F.normalize(x_sel, dim=-1) @ xn.t()          # (k, n)
                only_self = torch.zeros_like(sim, dtype=torch.bool)
                only_self[torch.arange(k, device=x.device), idx] = True
                sim = sim.masked_fill(only_self, -2.0)
                kk = min(self.cluster_k, n - 1) if n > 1 else 0
                if kk > 0:
                    nn_idx = torch.topk(sim, k=kk, dim=-1, largest=True).indices  # (k, kk)
                    # paper: weights are class-attention probabilities, i.e. they sum
                    # to 1 over the merged neighbours. Raw importance norms do not, and
                    # using them unnormalised multiplies the feature scale by ~|a|.
                    w = torch.gather(frame_imp.unsqueeze(0).expand(k, -1), 1, nn_idx)
                    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    row.scatter_add_(1, nn_idx + offset, w)
                    row_sum = row.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    row = row / row_sum
                if self.extra_aggregate:
                    extra = frame_imp / frame_imp.sum().clamp_min(1e-6)
                    extra_row = torch.zeros((1, tokens.n), dtype=torch.float32, device=x.device)
                    extra_row[0, offset:offset + n] = extra
                    row = torch.cat([row, extra_row], dim=0)
                    anchors.append(int(idx[0]) + offset)
            rows.append(row)
            offset += n

        proj = torch.cat(rows, dim=0)
        feats = (proj @ tokens.feats.float()).to(tokens.feats.dtype)
        keep = torch.as_tensor(sorted(anchors), dtype=torch.long, device=tokens.feats.device)
        return Compressed(keep_idx=keep, feats=feats, groups=None, proj=proj,
                          stats={"method": self.name, "n_in": tokens.n,
                                 "n_out": int(proj.shape[0]),
                                 "params": self.describe()})