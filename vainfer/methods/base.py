"""Method interface: a method maps VisualTokens -> Compressed (what reaches the LLM).

Design rule: a method is a composition of a *budget policy* (how many tokens) and
a *token operator* (which tokens / how to merge them). This is what makes both
protocol blocks possible:

    A. standalone reproduction   -> each method's native (policy, operator) pair
    B. plug-in dynamic budget    -> keep the method's operator, swap the policy

Every method must also implement param()/set_param() so that the global
calibration can bisect a single scalar to hit a target average budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

from ..tokens import Compressed, VisualTokens


class Method:
    name = "base"
    #: qualitative label used in result tables
    family = "unknown"

    def compress(self, tokens: VisualTokens, ctx: Optional[Dict] = None) -> Compressed:
        raise NotImplementedError

    # ---- calibration hooks -------------------------------------------------
    def param(self) -> float:
        raise NotImplementedError

    def set_param(self, value: float) -> "Method":
        raise NotImplementedError

    def param_bounds(self) -> tuple:
        raise NotImplementedError

    def describe(self) -> Dict:
        return {"method": self.name, "param": self.param()}

    def __repr__(self) -> str:
        return f"<{self.name} param={self.param():.4f}>"


class PolicyMethod(Method):
    """Convenience base: a budget policy + a token operator."""

    def __init__(self, policy, operator=None, name: Optional[str] = None,
                 family: str = "adaptive", **opts):
        self.policy = policy
        self.operator = operator
        self.opts = opts
        if name:
            self.name = name
        self.family = family

    def param(self) -> float:
        return self.policy.param

    def set_param(self, value: float) -> "PolicyMethod":
        self.policy.set_param(value)
        return self

    def param_bounds(self) -> tuple:
        return self.policy.param_bounds()

    def counts(self, tokens: VisualTokens):
        return self.policy.counts(tokens)

    def compress(self, tokens: VisualTokens, ctx=None) -> Compressed:
        counts = self.counts(tokens)
        out = self.operator.select(tokens, counts, importance=self._importance(tokens, ctx))
        out.stats.update({"method": self.name, "budget_policy": self.policy.name,
                          "param": self.policy.param, "n_in": tokens.n})
        return out

    def _importance(self, tokens: VisualTokens, ctx) -> Optional[torch.Tensor]:
        if ctx and ctx.get("importance") is not None:
            return ctx["importance"]
        return tokens.importance

    def describe(self) -> Dict:
        d = {"method": self.name, "family": self.family}
        d.update(self.policy.describe())
        if self.operator is not None:
            d["operator"] = getattr(self.operator, "name", type(self.operator).__name__)
        d.update(self.opts)
        return d
