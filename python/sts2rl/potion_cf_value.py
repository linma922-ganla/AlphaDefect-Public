"""Fit a V4-compatible run-value network to matched use/hold continuations."""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from .potion_v4_value import HIDDEN, NAMES, N_SCALARS, RunValue


class Pairs:
    """One difference per intervention and one absolute label per distinct observation.

    Repeated PPO results across arms or slots of a decision are counted once.
    Only a real terminal branch has no observation. Its value is already known.
    """

    def __init__(self, cases):
        x, y, groups, index = [], [], [], {}
        targets, pair_ids, seeds = [], [], []
        for seed, case in cases:
            ids = []
            for name in ("use", "hold", "ppo"):
                arm = case["arms"][name]
                if (arm.get("done") is not True or arm.get("stuck") or
                        arm.get("won") not in (0, 1) or "state" not in arm):
                    raise ValueError(f"Incomplete continuation: {seed}/{case['step']}/{name}")
                state = arm["state"]
                if state is None:
                    ids.append(-1)
                    continue
                vector = np.asarray(state, dtype=np.float64)
                if vector.shape != (len(NAMES),) or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid observation: {seed}/{case['step']}/{name}")
                key = seed, case["step"], vector.tobytes(), int(arm["won"])
                if key not in index:
                    index[key] = len(x)
                    x.append(vector)
                    y.append(int(arm["won"]))
                    groups.append(seed)
                ids.append(index[key])
            pair_ids.append(ids[:2])
            targets.append([int(case["arms"][k]["won"]) for k in ("use", "hold")])
            seeds.append(seed)
        self.x = np.array(x, dtype=np.float64).reshape(-1, len(NAMES))
        self.y = np.array(y, dtype=np.float64)
        self.ids = np.array(pair_ids, dtype=int).reshape(-1, 2)
        self.targets = np.array(targets, dtype=np.float64).reshape(-1, 2)
        self.state_weights = seed_weights(groups)
        self.pair_weights = seed_weights(seeds)

    def constant(self):
        return float(self.state_weights @ self.y) if len(self.y) else .5

    def predictions(self, model):
        """Return predicted use/hold values, substituting known terminal outcomes."""
        pred = self.targets.copy()
        pending = self.ids >= 0
        if pending.any():
            p = model.predict(self.x) if isinstance(model, RunValue) else np.full(len(self.y), model)
            pred[pending] = p[self.ids[pending]]
        return pred


def seed_weights(seeds):
    counts = Counter(seeds)
    return np.asarray([1. / (len(counts) * counts[s]) for s in seeds])


def fit(batch: Pairs, *, pair_weight=2.):
    """Seed-balanced cross entropy + squared error of the signed probability gap."""
    dtype = torch.float64
    gen = torch.Generator().manual_seed(41)
    hidden = (torch.randn(N_SCALARS, HIDDEN, generator=gen, dtype=dtype) * .1).requires_grad_()
    linear = torch.zeros(len(NAMES), dtype=dtype, requires_grad=True)
    offset = torch.zeros(HIDDEN, dtype=dtype, requires_grad=True)
    output = torch.zeros(HIDDEN, dtype=dtype, requires_grad=True)
    bias = torch.zeros((), dtype=dtype, requires_grad=True)
    params = dict(skip=linear, bias=bias, hidden=hidden, offset=offset, output=output)
    x, y = map(torch.as_tensor, (batch.x, batch.y))
    ids, target = map(torch.as_tensor, (batch.ids, batch.targets))
    w, pw = map(torch.as_tensor, (batch.state_weights, batch.pair_weights))
    opt = torch.optim.LBFGS(params.values(), max_iter=100, line_search_fn="strong_wolfe")

    def logits():
        return x @ linear + bias + torch.tanh(x[:, :N_SCALARS] @ hidden + offset) @ output

    def closure():
        opt.zero_grad()
        z = logits()
        absolute = w @ F.binary_cross_entropy_with_logits(z, y, reduction="none")
        # Terminal branches have zero residual. They never enter the learned value head.
        errors = torch.where(ids >= 0, z.sigmoid()[ids.clamp_min(0)] - target, 0.)
        paired = pw @ (errors[:, 0] - errors[:, 1]).square()
        # Shrink rare types toward the shared inventory effect. A weak prior on
        # the intercept keeps the fit finite even if a training fold has no wins.
        reg = sum(p.square().sum() for p in params.values()) + 9 * linear[N_SCALARS:].square().sum()
        loss = absolute + pair_weight * paired + .005 * reg
        loss.backward()
        return loss

    if len(y):
        opt.step(closure)
    config = dict(format="a10-postfight-v4", features=list(NAMES),
                  **{k: v.detach().tolist() for k, v in params.items()})
    np.testing.assert_allclose(RunValue(config).predict(batch.x), logits().sigmoid().detach().numpy(),
                               atol=1e-10)
    return config
