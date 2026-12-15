"""Train a post-combat value network on full A10 run outcomes, with whole-seed folds."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2rl.potion_v4_value import HIDDEN, NAMES, N_SCALARS, RunValue  # noqa: E402


def load_runs(folder):
    """One JSON per complete run. A death before the first reward has no training state."""
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise ValueError("No A10 run files")
    runs, seen = [], set()
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        seed = str(row["seed"])
        if seed in seen:
            raise ValueError(f"Duplicate seed {seed}")
        seen.add(seed)
        if row.get("stuck") or row.get("done") is False or row["won"] not in (0, 1):
            raise ValueError(f"Invalid run outcome {seed}")
        if not row["states"]:
            continue
        x = np.asarray(row["states"], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(NAMES) or not np.isfinite(x).all():
            raise ValueError(f"Invalid training observations {seed}")
        runs.append((seed, int(row["won"]), x))
    return runs, seen


def folds(runs):
    # Keep every state of a seed together. Adapt to class imbalance in small pilots.
    classes = [[i for i, (_, label, _) in enumerate(runs) if label == y] for y in (0, 1)]
    k = min(4, *map(len, classes))
    if k < 2:
        raise ValueError("Need at least two winning and two losing runs with post-combat observations")
    result = np.empty(len(runs), dtype=int)
    for ids in classes:
        ids.sort(key=lambda i: hashlib.sha256(runs[i][0].encode()).digest())
        result[ids] = np.arange(len(ids)) % k
    return result


def fit(x, y):
    """Full-batch binary cross-entropy with extra shrinkage for rare potion types."""
    data = torch.as_tensor(x, dtype=torch.float64)
    labels = torch.as_tensor(y, dtype=torch.float64)
    gen = torch.Generator().manual_seed(41)
    linear = torch.zeros(len(NAMES), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    hidden = (torch.randn(N_SCALARS, HIDDEN, dtype=torch.float64, generator=gen) * .1).requires_grad_()
    offset = torch.zeros(HIDDEN, dtype=torch.float64, requires_grad=True)
    output = torch.zeros(HIDDEN, dtype=torch.float64, requires_grad=True)
    params = dict(skip=linear, bias=bias, hidden=hidden, offset=offset, output=output)
    opt = torch.optim.LBFGS(params.values(), max_iter=100, line_search_fn="strong_wolfe")

    def logits():
        z = torch.tanh(data[:, :N_SCALARS] @ hidden + offset)
        return data @ linear + bias + z @ output

    def closure():
        opt.zero_grad()
        reg = sum(p.square().sum() for p in (linear, hidden, offset, output))
        reg = reg + 9 * linear[N_SCALARS:].square().sum()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits(), labels) + .002 * reg
        loss.backward()
        return loss

    opt.step(closure)
    config = dict(format="a10-postfight-v4", features=list(NAMES),
                  **{k: v.detach().tolist() for k, v in params.items()})
    np.testing.assert_allclose(RunValue(config).predict(x), logits().detach().sigmoid().numpy(), atol=1e-10)
    return config


def metrics(y, pred):
    p = np.clip(pred, 1e-12, 1 - 1e-12)
    return {"brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))),
            "mean_prediction": float(np.mean(p))}


def train(folder, out):
    runs, seen = load_runs(folder)
    fold = folds(runs)
    x = np.concatenate([r[2] for r in runs])
    idx = np.repeat(np.arange(len(runs)), [len(r[2]) for r in runs])
    y = np.asarray([r[1] for r in runs], dtype=float)[idx]
    oof, constant = np.empty_like(y), np.empty_like(y)
    for group in np.unique(fold):
        valid = fold[idx] == group
        model = RunValue(fit(x[~valid], y[~valid]))
        oof[valid] = model.predict(x[valid])
        constant[valid] = y[~valid].mean()
    config = fit(x, y)
    config["train_seeds"] = sorted(seen)
    report = dict(runs=len(seen), used_runs=len(runs), wins=sum(r[1] for r in runs),
                  states=len(y), folds=int(fold.max()) + 1, state_win_rate=float(y.mean()),
                  oof=metrics(y, oof), oof_constant=metrics(y, constant))
    out.mkdir(parents=True, exist_ok=False)
    for name, obj in (("model", config), ("metrics", report)):
        with (out / f"{name}.json").open("x", encoding="utf-8") as f:
            json.dump(obj, f, allow_nan=False, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(train(args.data, args.out), indent=2))
