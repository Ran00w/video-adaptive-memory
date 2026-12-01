"""LLaVA-Scissor (arXiv 2506.21862) - reference port of the SCC compressor.

Algorithm (per video window):
  * build the cosine similarity matrix, binarise at tau -> adjacency A;
  * connected components of A give "semantic regions"; each region is averaged
    into one representative token (spatial step, per frame);
  * repeat once over the concatenated representatives (temporal step);
  * finally every original token is assigned to its most similar representative
    and averaged into it (Eq. 8 of the paper).

Ported from the official implementation (HumanMLLM/LLaVA-Scissor,
llava/model/llava_arch_zip.py: approximate_components). Two deliberate changes:
  * the random vertex sampling inside the approximate connected-component
    solver is seeded, so runs are reproducible (the official code is not);
  * the budget knob is tau (similarity threshold), calibrated by bisection to hit
    the target average retention, exactly like the paper's Fig. 3.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..tokens import Compressed, VisualTokens
from .base import Method


class UnionFind:
    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int32)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union_all(self, xs: Sequence[int], ys: Sequence[int]) -> None:
        for x, y in zip(xs, ys):
            rx, ry = self.find(x), self.find(y)
            if rx == ry:
                continue
            if self.rank[rx] < self.rank[ry]:
                self.parent[rx] = ry
            else:
                self.parent[ry] = rx
                if self.rank[rx] == self.rank[ry]:
                    self.rank[rx] += 1


def approximate_components(adj: np.ndarray, epsilon: float = 0.05,
                           rng: Optional[np.random.Generator] = None) -> List[List[int]]:
    """Approximate connected components (official algorithm, seeded sampling)."""
    n = adj.shape[0]
    if n == 0:
        return []
    rng = rng or np.random.default_rng(0)
    all_nodes = np.ones(n, dtype=np.int8)
    sample_size = min(n, int(np.ceil(np.log(n) / epsilon ** 2)))
    sampled = rng.choice(n, size=sample_size, replace=False)
    all_nodes[sampled] = 0
    neighbour = defaultdict(list)
    for i in sampled:
        neigh = np.nonzero(adj[i])[0]
        neighbour[int(i)] = neigh
        all_nodes[neigh] = 0
    remain = [[int(x)] for x in np.nonzero(all_nodes)[0]]

    uf = UnionFind(n)
    xs, ys = [], []
    for i in sampled:
        for j in neighbour[int(i)]:
            xs.append(int(i)); ys.append(int(j))
    if xs:
        uf.union_all(xs, ys)

    # group every node by its component root in O(n log n): the original loop
    # called find() for all n nodes once per root, which is O(n^2) in Python and
    # dominated the whole compression time at video-window sizes.
    all_roots = np.array([uf.find(int(i)) for i in range(n)])
    roots = np.unique(np.array([uf.find(int(i)) for i in sampled]))
    comps: List[List[int]] = []
    if roots.size:
        mask = np.isin(all_roots, roots)
        idx = np.nonzero(mask)[0]
        order = np.argsort(all_roots[idx], kind="stable")
        idx = idx[order]
        vals = all_roots[idx]
        cuts = np.nonzero(np.diff(vals))[0] + 1
        comps = [c.tolist() for c in np.split(idx, cuts)]
    comps.extend(remain)

    degrees = np.count_nonzero(adj, axis=1)

    def sort_key(cluster):
        best_deg, best_node = -1, float("inf")
        for node in cluster:
            d = degrees[node]
            if d > best_deg or (d == best_deg and node < best_node):
                best_deg, best_node = d, node
        return best_node

    comps.sort(key=sort_key)
    return comps


class Scissor(Method):
    name = "scissor"
    family = "adaptive (count by content)"

    def __init__(self, tau: float = 0.95, epsilon: float = 0.05, seed: int = 0,
                 temporal: bool = True, merge: bool = True):
        self.tau = float(tau)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        self.temporal = bool(temporal)
        self.merge = bool(merge)

    # ---- calibration -------------------------------------------------------
    def param(self) -> float:
        return self.tau

    def set_param(self, value: float) -> "Scissor":
        self.tau = float(value)
        return self

    def param_bounds(self):
        return (0.50, 0.999)

    def describe(self) -> Dict:
        return {"method": self.name, "tau": self.tau, "epsilon": self.epsilon,
                "temporal": self.temporal, "merge": self.merge}

    # ---- internals ---------------------------------------------------------
    def _components(self, feats: torch.Tensor, rng) -> List[List[int]]:
        x = F.normalize(feats.float(), dim=-1)
        sim = x @ x.t()
        adj = (sim > self.tau).cpu().numpy()
        return approximate_components(adj, self.epsilon, rng)

    def compress(self, tokens: VisualTokens, ctx: Optional[Dict] = None) -> Compressed:
        rng = np.random.default_rng(self.seed)
        n_pf = [int(c) for c in tokens.tokens_per_frame]
        feats = tokens.feats.float()

        # --- spatial step: per frame -----------------------------------------
        frames_rep: List[torch.Tensor] = []
        for sl in tokens.frame_slices():
            comps = self._components(feats[sl], rng)
            reps = torch.stack([feats[sl][torch.as_tensor(c, dtype=torch.long)].mean(0) for c in comps])
            frames_rep.append(reps)
        reps_all = torch.cat(frames_rep, dim=0)

        # --- temporal step ---------------------------------------------------
        if self.temporal and reps_all.shape[0] > 1:
            comps = self._components(reps_all, rng)
            final_reps = torch.stack([reps_all[torch.as_tensor(c, dtype=torch.long)].mean(0)
                                      for c in comps])
        else:
            final_reps = reps_all

        m = final_reps.shape[0]
        if not self.merge:
            # select the nearest original token for each representative
            sim = F.normalize(feats, dim=-1) @ F.normalize(final_reps, dim=-1).t()
            keep = torch.sort(torch.argmax(sim, dim=0)).values
            return Compressed(keep_idx=keep, feats=tokens.feats[keep], groups=None, proj=None,
                              stats={"method": self.name, "n_in": tokens.n, "n_out": int(keep.numel()),
                                     "params": self.describe()})

        # --- Eq.(8): assign every token to its nearest representative --------
        sim = F.normalize(feats, dim=-1) @ F.normalize(final_reps, dim=-1).t()   # (N, M)
        assign = torch.argmax(sim, dim=1)                                        # (N,)
        proj = torch.zeros((m, tokens.n), dtype=torch.float32, device=feats.device)
        proj.scatter_add_(0, assign.unsqueeze(0), torch.ones((1, tokens.n), device=feats.device))
        proj[torch.arange(m, device=feats.device), torch.arange(m, device=feats.device)] += 1.0
        proj = proj / proj.sum(dim=1, keepdim=True)
        keep = torch.sort(torch.unique(assign)).values
        feats_out = (proj @ feats).to(tokens.feats.dtype)
        return Compressed(keep_idx=keep, feats=feats_out, groups=None, proj=proj,
                          stats={"method": self.name, "n_in": tokens.n, "n_out": int(m),
                                 "params": self.describe()})