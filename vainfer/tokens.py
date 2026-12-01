"""Visual-token containers, budget bookkeeping and Micro/Macro accounting.

Definitions follow the experiment protocol (see docs/PROTOCOL.md):

    R_i      = K_i / N_i            per video window (retention, not pruning)
    R_macro  = mean_i(K_i / N_i)    every window weighs the same
    R_micro  = sum_i K_i / sum_i N_i  every original token weighs the same  <-- primary

N_i is the number of visual tokens the *uncompressed* input would put into the
LLM (frames x tokens-per-frame after the Qwen3-VL 2x2 merge), K_i is the number
of visual tokens that actually reach the LLM after compression/merging.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class VisualTokens:
    """Post-projector visual tokens of ONE video window, frames laid out in order."""

    feats: torch.Tensor                      # (N, d) float32/bf16
    tokens_per_frame: Sequence[int]          # (T,) ints, sum == N
    grid_thw: Optional[torch.Tensor] = None  # (T, 3) patch grid before 2x2 merge
    deepstack: Optional[List[torch.Tensor]] = None  # list over layers, each (N, d)
    importance: Optional[torch.Tensor] = None       # (N,) optional method-provided score
    meta: Dict = field(default_factory=dict)        # question embedding, qid, ...

    # ---- basic properties -------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.feats.shape[0])

    @property
    def num_frames(self) -> int:
        return len(self.tokens_per_frame)

    @property
    def dim(self) -> int:
        return int(self.feats.shape[-1])

    def frame_ids(self, device=None) -> torch.Tensor:
        return torch.repeat_interleave(
            torch.arange(self.num_frames, device=device or self.feats.device),
            torch.as_tensor(self.tokens_per_frame, device=device or self.feats.device),
        )

    def frame_slices(self) -> List[slice]:
        out, start = [], 0
        for c in self.tokens_per_frame:
            out.append(slice(start, start + int(c)))
            start += int(c)
        return out

    def frame_means(self) -> torch.Tensor:
        """(T, d) mean token per frame."""
        return torch.stack([self.feats[s].mean(dim=0) for s in self.frame_slices()])

    def as_float(self) -> torch.Tensor:
        return self.feats.float()


@dataclass
class Compressed:
    """Result of one compression method: what reaches the LLM.

    proj, when not None, is an (M, N) row-stochastic-ish matrix that maps the
    original tokens (and every deepstack layer) to the compressed ones; it is the
    general form that also covers merging methods. keep_idx keeps the position
    bookkeeping well defined (each output token is anchored at one input token).
    """

    keep_idx: torch.Tensor                    # (M,) ascending indices into VisualTokens.feats
    feats: torch.Tensor                       # (M, d)
    groups: Optional[List[List[int]]] = None  # merge groups (original indices) if any
    proj: Optional[torch.Tensor] = None       # (M, N) float32 mixing matrix
    stats: Dict = field(default_factory=dict)

    @property
    def n_out(self) -> int:
        return int(self.feats.shape[0])


def compress_by_selection(tokens: VisualTokens, keep_idx: torch.Tensor,
                          stats: Optional[Dict] = None) -> Compressed:
    keep_idx = keep_idx.to(torch.long).sort().values
    return Compressed(keep_idx=keep_idx, feats=tokens.feats[keep_idx],
                      groups=None, proj=None, stats=(stats or {}))


def proj_from_groups(n_in: int, groups: List[Sequence[int]], device=None) -> torch.Tensor:
    """(M, N) matrix averaging the members of each group (one output row per group)."""
    m = len(groups)
    p = torch.zeros((m, n_in), dtype=torch.float32, device=device)
    for r, g in enumerate(groups):
        idx = torch.as_tensor(sorted(int(i) for i in g), dtype=torch.long, device=device)
        if idx.numel():
            p[r, idx] = 1.0 / idx.numel()
    return p


def compress_by_groups(tokens: VisualTokens, groups: List[Sequence[int]],
                       stats: Optional[Dict] = None) -> Compressed:
    """Merge tokens per group (mean), keep one token per group.

    keep_idx is the sorted list of each group's *anchor* (first element after
    sorting the group), which keeps downstream position bookkeeping well defined.
    """
    keep_idx, feats = [], []
    for g in groups:
        idx = torch.as_tensor(sorted(int(i) for i in g), dtype=torch.long,
                              device=tokens.feats.device)
        if idx.numel() == 0:
            continue
        keep_idx.append(int(idx[0]))
        feats.append(tokens.feats[idx].mean(dim=0))
    if not keep_idx:
        return Compressed(keep_idx=torch.zeros(0, dtype=torch.long, device=tokens.feats.device),
                          feats=tokens.feats[:0], groups=[], proj=None, stats=(stats or {}))
    valid = [sorted(int(i) for i in g) for g in groups if len(g) > 0]
    return Compressed(
        keep_idx=torch.as_tensor(keep_idx, dtype=torch.long, device=tokens.feats.device),
        feats=torch.stack(feats, dim=0),
        groups=valid,
        proj=proj_from_groups(tokens.n, valid, device=tokens.feats.device),
        stats=(stats or {}),
    )


# --------------------------------------------------------------------- budgets
def counts_to_total(counts: Sequence[int], n_per_frame: Sequence[int]) -> int:
    return int(sum(min(int(c), int(n)) for c, n in zip(counts, n_per_frame)))


def per_frame_counts(total: int, n_per_frame: Sequence[int]) -> List[int]:
    """Split a total token budget over frames proportionally to their size (largest-remainder)."""
    n_per_frame = [int(x) for x in n_per_frame]
    n_total = sum(n_per_frame)
    total = int(max(0, min(int(total), n_total)))
    if total == n_total:
        return n_per_frame[:]
    raw = [total * n / n_total for n in n_per_frame]
    base = [int(np.floor(x)) for x in raw]
    rem = total - sum(base)
    order = np.argsort([-(raw[i] - base[i]) for i in range(len(raw))])
    for i in range(rem):
        base[int(order[i % len(order)])] += 1
    return [min(b, n) for b, n in zip(base, n_per_frame)]


def match_micro(counts: Sequence[int], n_per_frame: Sequence[int], target: float) -> List[int]:
    """Nudge per-frame counts so that sum(K)/sum(N) hits the target as closely as possible.

    Methods that are adaptive by construction (energy / spectral / scissor tau) are
    calibrated globally; this helper is for the *fixed* policies where we want the
    realised R_micro to be exact rather than approximately right.
    """
    n_total = int(sum(n_per_frame))
    want = int(round(target * n_total))
    counts = [min(int(c), int(n)) for c, n in zip(counts, n_per_frame)]
    diff = want - sum(counts)
    if diff == 0:
        return counts
    step = 1 if diff > 0 else -1
    order = np.argsort([-n for n in n_per_frame])  # take from / give to big frames first
    i = 0
    guard = 0
    while diff != 0 and guard < 10 * n_total:
        j = int(order[i % len(order)])
        new = counts[j] + step
        if 0 <= new <= n_per_frame[j]:
            counts[j] = new
            diff -= step
        i += 1
        guard += 1
    return counts
