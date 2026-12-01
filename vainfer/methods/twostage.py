"""Content-Aware Adaptive Token Pruning (arXiv 2608.03112, Amazon) - "Two-Stage".

Stage 1 (frame level): diversity selection keeps gamma * T frames.
Stage 2 (token level): retention beta = kappa / alpha, where alpha is the decay
rate of the token-correlation eigenvalue spectrum (top 32 eigenvalues, fitted as
log(lambda_n) = log A - alpha * n), and kappa is the global budget knob
calibrated so that the average retention matches the baselines.

Selector in stage 2 is DivPrune (diversity), as in the paper's primary
implementation. Set gamma = 1.0 to compare token-level compression alone (the
protocol's main table keeps the original input length, so gamma = 1.0 there and
the two-stage behaviour is reported as an ablation).

No official code was released; implemented from the paper (Algorithm 1).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from ..budget import SpectralDecayBudget
from ..selectors import DivPruneSelector, make_selector
from ..tokens import Compressed, VisualTokens
from .base import PolicyMethod


class TwoStage(PolicyMethod):
    name = "twostage"
    family = "adaptive (spectral decay)"

    def __init__(self, kappa: float = 2.0, gamma: float = 1.0,
                 selector: str = "divprune", **sel_kwargs):
        super().__init__(policy=SpectralDecayBudget(kappa),
                         operator=make_selector(selector, **sel_kwargs),
                         name="twostage", family="adaptive (spectral decay)")
        self.gamma = float(gamma)

    def describe(self) -> Dict:
        d = super().describe()
        d["gamma"] = self.gamma
        return d

    # -- stage 1 ------------------------------------------------------------
    def _select_frames(self, tokens: VisualTokens) -> torch.Tensor:
        """Return original indices of the kept frames (diversity on frame means)."""
        T = tokens.num_frames
        m = max(1, min(T, int(round(self.gamma * T))))
        if m >= T:
            return torch.arange(T, device=tokens.feats.device)
        fm = torch.nn.functional.normalize(tokens.frame_means().float(), dim=-1)
        mu = torch.nn.functional.normalize(fm.mean(dim=0, keepdim=True), dim=-1)
        first = int(torch.argmax(fm @ mu.t()).item())
        chosen = [first]
        sim_max = (fm @ fm[first:first + 1].t()).view(-1)
        for _ in range(m - 1):
            sim_max[torch.as_tensor(chosen, device=fm.device)] = 2.0
            nxt = int(torch.argmin(sim_max).item())
            chosen.append(nxt)
            sim_max = torch.maximum(sim_max, (fm @ fm[nxt:nxt + 1].t()).view(-1))
        return torch.sort(torch.as_tensor(chosen, device=fm.device)).values

    def compress(self, tokens: VisualTokens, ctx: Optional[Dict] = None) -> Compressed:
        kept_frames = self._select_frames(tokens)
        n_pf = [int(c) for c in tokens.tokens_per_frame]
        if kept_frames.numel() == tokens.num_frames:
            sub = tokens
        else:
            sl = tokens.frame_slices()
            keep_tok = torch.cat([torch.arange(sl[int(f)].start, sl[int(f)].stop,
                                               device=tokens.feats.device) for f in kept_frames])
            sub = VisualTokens(feats=tokens.feats[keep_tok],
                               tokens_per_frame=[n_pf[int(f)] for f in kept_frames],
                               grid_thw=None, deepstack=None,
                               importance=None, meta=dict(tokens.meta))
            sub.meta["frame_keep_idx"] = keep_tok
        out = super().compress(sub, ctx)
        if sub is not tokens:
            # map local indices back to the original window
            out.keep_idx = sub.meta["frame_keep_idx"][out.keep_idx]
            n_full = tokens.n
            proj_full = torch.zeros((out.feats.shape[0], n_full), dtype=torch.float32,
                                    device=tokens.feats.device)
            if out.proj is not None:
                proj_full[:, sub.meta["frame_keep_idx"]] = out.proj
                out.proj = proj_full
            else:
                proj_full.scatter_(1, out.keep_idx.unsqueeze(0), 1.0)
                out.proj = proj_full
        out.stats["gamma"] = self.gamma
        out.stats["n_in"] = tokens.n
        return out


def make_twostage(kappa: float = 2.0, gamma: float = 1.0, **kw) -> TwoStage:
    return TwoStage(kappa=kappa, gamma=gamma, **kw)
