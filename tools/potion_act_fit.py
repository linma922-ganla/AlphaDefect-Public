"""Controlled A10 ablations on the frozen V4 whole-run dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from potion_fit_v4 import fit, folds, load_runs, metrics
from sts2rl.potion_v4_value import HIDDEN, N_SCALARS, NAMES, RunValue, features

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments/potion_v4/fit/model.json"
ARMS = ("ppo", "v4", "A", "B", "C", "AB", "AC", "BC", "ABC")
WEIGHTS = np.array([0.05, 0.10, 0.85])
# A changes the objective. B adds two auxiliary heads, independent of A.
# C changes the valuation of resources after the first two bosses.
MODELS = {"A": "A", "B": "B", "C": "C", "AB": "B", "AC": "AC", "BC": "BC", "ABC": "BC"}


def carry(x):
    """At an act exit substitute projected entry HP. Keep every other resource."""
    z = np.array(x, dtype=float, copy=True)
    active = (z[..., 12] == 1) & (z[..., 2] == 0) & (z[..., 13] == 0)
    cap = np.maximum(1, np.rint(z[..., 4] * 100))
    current = np.rint(cap * z[..., 3])
    hp = (current + (4 * np.maximum(0, cap - current)) // 5) / cap
    z[..., 3] = np.where(active, hp, z[..., 3])
    z[..., 5] = np.where(active, np.minimum(hp - 0.35, 0), z[..., 5])
    return z


def past(x):
    # The raw observation encodes the second and third act as two one-hot fields.
    return np.stack(
        [x[..., 1] + x[..., 2], x[..., 2], np.zeros_like(x[..., 2])], axis=-1
    )


def fit_heads(x, targets):
    """V4 width, shared tanh representation, independent linear skips and logits."""
    data, labels, mask = (
        torch.as_tensor(a, dtype=torch.float64) for a in (x, targets, 1 - past(x))
    )
    gen = torch.Generator().manual_seed(41)
    params = {
        k: torch.zeros(*s, dtype=torch.float64, requires_grad=True)
        for k, s in {
            "skip": (len(NAMES), 3),
            "bias": (3,),
            "offset": (HIDDEN,),
            "output": (HIDDEN, 3),
        }.items()
    }
    params["hidden"] = (
        0.1 * torch.randn(N_SCALARS, HIDDEN, dtype=torch.float64, generator=gen)
    ).requires_grad_()
    opt = torch.optim.LBFGS(
        params.values(), max_iter=100, line_search_fn="strong_wolfe"
    )

    def logits():
        z = torch.tanh(data[:, :N_SCALARS] @ params["hidden"] + params["offset"])
        return data @ params["skip"] + params["bias"] + z @ params["output"]

    def closure():
        opt.zero_grad()
        reg = sum(v.square().sum() for k, v in params.items() if k != "bias")
        reg = reg + 9 * params["skip"][N_SCALARS:].square().sum()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits(), labels, reduction="none"
        )
        # Per-head means preserve the scale of the original win loss and penalty.
        loss = ((bce * mask).sum(0) / mask.sum(0)).sum() + 0.002 * reg
        loss.backward()
        return loss

    opt.step(closure)
    cfg = dict(
        format="a10-three-head",
        features=list(NAMES),
        **{k: v.detach().tolist() for k, v in params.items()},
    )
    np.testing.assert_allclose(
        heads(cfg, x), logits().detach().sigmoid().numpy(), atol=1e-10
    )
    return cfg


def heads(cfg, x):
    z = np.tanh(x[..., :N_SCALARS] @ cfg["hidden"] + cfg["offset"])
    return np.exp(
        -np.logaddexp(0.0, -(x @ cfg["skip"] + cfg["bias"] + z @ cfg["output"]))
    )


def train_one(key, x, y):
    if "C" in key:
        x = carry(x)
    if "B" in key:
        net = fit_heads(x, y)
    elif "A" in key:
        # Regress the remaining share of the cumulative reward into [0, 1].
        earned = past(x) @ WEIGHTS
        net = fit(x, ((y @ WEIGHTS) - earned) / (1.0 - earned))
    else:
        net = fit(x, y[:, 2])
    return {"variant": key, "weights": WEIGHTS.tolist(), "net": net}


class ActValue:
    def __init__(self, arm, cfg):
        if (
            cfg["variant"] != MODELS[arm]
            or cfg["weights"] != WEIGHTS.tolist()
            or cfg["net"]["features"] != list(NAMES)
        ):
            raise ValueError("Incompatible ablation model")
        self.arm = arm
        self.net = cfg["net"]
        if "B" in arm:
            if self.net["format"] != "a10-three-head":
                raise ValueError("Expected three heads")
            self.net = {
                k: np.asarray(self.net[k])
                for k in ("hidden", "offset", "output", "skip", "bias")
            }
        else:
            self.net = RunValue(self.net)

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if "C" in self.arm:
            x = carry(x)
        if "B" in self.arm:
            p = np.maximum(past(x), heads(self.net, x))
            return p @ WEIGHTS if "A" in self.arm else p[..., 2]
        p = self.net.predict(x)
        if "A" in self.arm:
            earned = past(x) @ WEIGHTS
            p = earned + (1.0 - earned) * p
        return p

    def score(self, o):
        if o.stuck:
            raise ValueError("No value for stuck simulator")
        if o.done:
            if o.victory:
                return 1.0
            return float(WEIGHTS[: o.act].sum()) if "A" in self.arm else 0.0
        return float(self.predict(features(o)))


def train(folder, out):
    runs, seen = load_runs(folder)
    if sorted(seen) != json.loads(OLD.read_text())["train_seeds"]:
        raise ValueError("Use the original V4 training seeds")
    x = np.concatenate([r[2] for r in runs])
    idx = np.repeat(np.arange(len(runs)), [len(r[2]) for r in runs])
    last = [json.loads((folder / (s + ".json")).read_text())["act"] for s, _, _ in runs]
    labels = np.array([[a >= 2, a >= 3, r[1]] for a, r in zip(last, runs)], dtype=float)
    y = labels[idx]
    if (y < past(x)).any() or (labels[:, 2] > labels[:, 1]).any():
        raise ValueError("Inconsistent act labels")
    fold = folds(runs)[idx]
    pred = {k: np.empty(len(x)) for k in ARMS[1:]}
    reference = {k: np.empty(len(x)) for k in ("win", "stage")}
    head_oof = {k: np.empty_like(y) for k in ("B", "BC", "constant")}
    for group in np.unique(fold):
        test = fold == group
        xt, yt = x[~test], y[~test]
        reference["win"][test] = yt[:, 2].mean()
        reference["stage"][test] = (yt @ WEIGHTS).mean()
        pred["v4"][test] = RunValue(fit(xt, yt[:, 2])).predict(x[test])
        configs = {k: train_one(k, xt, yt) for k in sorted(set(MODELS.values()))}
        for key in ("B", "BC"):
            inputs = carry(x[test]) if key == "BC" else x[test]
            head_oof[key][test] = np.maximum(
                past(inputs), heads(configs[key]["net"], inputs)
            )
        for j in range(3):
            head_oof["constant"][test, j] = yt[past(xt)[:, j] == 0, j].mean()
        for arm, key in MODELS.items():
            pred[arm][test] = ActValue(arm, configs[key]).predict(x[test])
    out.mkdir(parents=True, exist_ok=False)
    for key in sorted(set(MODELS.values())):
        cfg = dict(train_one(key, x, y), train_seeds=sorted(seen))
        (out / (key + ".json")).write_text(json.dumps(cfg, allow_nan=False, indent=2))
    oof = {}
    for key, label in (("win", y[:, 2]), ("stage", y @ WEIGHTS)):
        oof[key] = {"constant": metrics(label, reference[key])}
        for arm, p in pred.items():
            if ("A" in arm) == (key == "stage"):
                oof[key][arm] = metrics(label, p)
    pending_metrics = {}
    for j, name in enumerate(("reach2", "reach3", "win")):
        pending = past(x)[:, j] == 0
        pending_metrics[name] = {
            "states": int(pending.sum()),
            "oof": {
                k: metrics(y[pending, j], p[pending, j]) for k, p in head_oof.items()
            },
        }
    refit = RunValue(fit(x, y[:, 2])).predict(x)
    delta = np.abs(RunValue.load(OLD).predict(x) - refit)
    report = {
        "runs": len(runs),
        "states": len(x),
        "outcomes": labels.sum(0).tolist(),
        "carry_states": int(np.sum((x[:, 12] == 1) & (x[:, 2] == 0))),
        "v4_max_refit_diff": float(delta.max()),
        "folds": len(np.unique(fold)),
        "oof": oof,
        "pending_heads": pending_metrics,
        "order_violations": {
            k: int(np.any(np.diff(head_oof[k], axis=1) > 0, axis=1).sum())
            for k in ("B", "BC")
        },
    }
    (out / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(train(args.data, args.out), indent=2))
