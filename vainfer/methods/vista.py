"""Vista-LLM (ACL 2026) - decoupled query-guided token pruning, reference port.

Paper: "Vista-LLM: Decoupled Query-Guided Visual Token Pruning for Efficient
Long-Video Large Language Models". Official repo only ships BLIP-2 training and
frame-extraction helpers (https://github.com/lizhenyu-123/Vista-LLM), so this is
a from-paper reimplementation and is labelled as such in the result tables.

Pipeline (all pre-LLM, Flash-Attention compatible):
  1. Query-Guided Dynamic Budgeting (eq. 1-5): cut segments where the cosine
     similarity between consecutive frame means drops below tau_seg; score each
     segment prototype against the query embedding; allocate
     B(S_m) = |S_m| * b_min + a_m * (B_total - T * b_min).
  2. Lightweight Semantic Scout (eq. 6-7): per-frame importance
     s_i = query-vision similarity; keep the top rho * B_t "foveal" tokens.
  3. Global compensation (eq. 8-12): fill the rest of the budget with density-peak
     clustering anchors (gamma_i = rho_i * delta_i, KNN density), then absorb the
     discarded tokens into their nearest anchor with weight alpha.

Deviation: the paper's Scout is a BLIP-2 Q-Former fine-tuned on Visual Genome.
We use the backbone's own text/vision embedding space for the query-vision
similarity (no extra model, no training), which keeps the comparison on one
backbone. The BLIP-2 variant is left as an optional extension in
docs/METHOD_SPECS.md.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from ..budget import VistaSegmentBudget
from ..tokens import Compressed, VisualTokens
from .base import Method


class Vista(Method):
    name = "vista"
    family = "adaptive (query-guided)"

    def __init__(self, total_ratio: float = 0.25, tau_seg: float = 0.80,
                 b_min: float = 0.05, rho: float = 0.85, alpha: float = 0.5,
                 knn: int = 8, query: Optional[torch.Tensor] = None,
                 static_budget: bool = False):
        self.rho = float(rho)
        self.alpha = float(alpha)
        self.knn = int(knn)
        self.query = query
        # static_budget=True is the protocol's VISTA baseline: same selector, but the
        # token budget is a fixed ratio instead of the query-guided segment allocation.
        self.static_budget = bool(static_budget)
        if self.static_budget:
            from ..budget import FixedBudget
            self.policy = FixedBudget(total_ratio)
        else:
            self.policy = VistaSegmentBudget(total_ratio, tau_seg=tau_seg, b_min=b_min, query=query)
        self.total_ratio = float(total_ratio)
        self.tau_seg = float(tau_seg)
        self.b_min = float(b_min)

    # ---- calibration -------------------------------------------------------
    def param(self) -> float:
        return self.policy.param

    def set_param(self, value: float) -> "Vista":
        self.policy.set_param(value)
        print_dbg = False
        return self

    def param_bounds(self):
        return (0.02, 1.0)

    def describe(self) -> Dict:
        return {"method": self.name, "rho": self.rho, "alpha": self.alpha,
                "tau_seg": self.tau_seg, "b_min": self.b_min,
                "total_ratio": self.policy.param}

    def set_query(self, query: Optional[torch.Tensor]) -> "Vista":
        self.query = query
        if hasattr(self.policy, "query"):
            self.policy.query = query
        return self

    # ---- helper: density peak scores --------------------------------------
    def _dpc_scores(self, x: torch.Tensor) -> torch.Tensor:
        xn = F.normalize(x.float(), dim=-1)
        sim = xn @ xn.t()
        dist2 = (2.0 - 2.0 * sim).clamp_min(0.0)          # squared euclidean on unit sphere
        n = x.shape[0]
        k = min(self.knn, n - 1) if n > 1 else 0
        if k <= 0:
            return torch.zeros(n, device=x.device)
        knn_d, _ = torch.topk(dist2, k=k + 1, dim=-1, largest=False)
        rho = torch.exp(-knn_d[:, 1:].mean(dim=-1))        # local density (eq. 8)
        order = torch.argsort(rho)
        delta = torch.zeros(n, device=x.device)
        for rank, i in enumerate(order.tolist()):
            if rank == 0:
                delta[i] = dist2[i].max()
            else:
                higher = order[:rank]
                delta[i] = dist2[i, higher].min()
        return rho * delta

    # ---- compression -------------------------------------------------------
    def compress(self, tokens: VisualTokens, ctx: Optional[Dict] = None) -> Compressed:
        query = (ctx or {}).get("query_embedding", self.query)
        if query is not None:
            self.policy.query = query
        counts: List[int] = self.policy.counts(tokens)
        n_pf = [int(c) for c in tokens.tokens_per_frame]
        feats = tokens.feats.float()
        qn = F.normalize(query.float().view(-1), dim=-1) if query is not None else None

        rows, anchors = [], []
        offset = 0
        for t, n in enumerate(n_pf):
            k = int(max(1, min(counts[t], n)))
            x = feats[offset:offset + n]
            xn = F.normalize(x, dim=-1)
            scout = (xn @ qn) if qn is not None else xn.norm(dim=-1)
            k_f = int(min(max(round(self.rho * k), 0), k))
            foveal = torch.topk(scout, k=k_f, largest=True, sorted=False).indices if k_f > 0 else \
                torch.zeros(0, dtype=torch.long, device=x.device)
            used = torch.zeros(n, dtype=torch.bool, device=x.device)
            used[foveal] = True
            rest = torch.nonzero(~used).view(-1)
            k_r = min(k - k_f, rest.numel())
            if k_r > 0:
                gamma = self._dpc_scores(x[rest])
                periph = rest[torch.topk(gamma, k=k_r, largest=True, sorted=False).indices]
            else:
                periph = torch.zeros(0, dtype=torch.long, device=x.device)
            anchors_local = torch.cat([foveal, periph])
            anchors_local, _ = torch.sort(anchors_local)

            # soft aggregation: discarded tokens absorbed into nearest anchor
            row = torch.zeros((anchors_local.numel(), tokens.n), dtype=torch.float32, device=x.device)
            row[torch.arange(anchors_local.numel(), device=x.device), anchors_local + offset] = 1.0 - self.alpha
            discarded = torch.ones(n, dtype=torch.bool, device=x.device)
            discarded[anchors_local] = False
            disc = torch.nonzero(discarded).view(-1)
            if disc.numel() and anchors_local.numel():
                sim = F.normalize(x[disc], dim=-1) @ F.normalize(x[anchors_local], dim=-1).t()
                assign = torch.argmax(sim, dim=-1)
                w = torch.full((disc.numel(),), self.alpha / max(1, disc.numel()), device=x.device)
                row[assign, disc + offset] += w.float()
                # renormalise rows so the mixing is a convex combination
                row = row / row.sum(dim=1, keepdim=True).clamp_min(1e-6)
            rows.append(row)
            anchors.extend((anchors_local + offset).tolist())
            offset += n

        proj = torch.cat(rows, dim=0) if rows else torch.zeros((0, tokens.n))
        feats_out = (proj @ feats).to(tokens.feats.dtype)
        keep = torch.as_tensor(sorted(anchors), dtype=torch.long, device=tokens.feats.device)
        return Compressed(keep_idx=keep, feats=feats_out, groups=None, proj=proj,
                          stats={"method": self.name, "n_in": tokens.n,
                                 "n_out": int(proj.shape[0]), "params": self.describe()})