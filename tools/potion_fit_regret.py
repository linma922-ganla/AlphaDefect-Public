"""Select a continuation ridge using held-out regret, grouped by encounter."""
import argparse
import json
from pathlib import Path

import numpy as np
from potion_fit_v3 import ROOT, centered, matrices, predict, read_rows
from sts2rl.potion_v3_value import ValueModel

V3 = ROOT / "experiments/potion_value_v3"


def diagnostics(pred, y, sizes):
    """Only nonterminal arms: an already resolved outcome has no continuation error."""
    offsets = np.cumsum(sizes) - sizes
    err = pred - y
    gap = np.maximum.reduceat(pred, offsets) - np.maximum.reduceat(y, offsets)
    regret_err = gap.repeat(sizes) - err
    mse = np.add.reduceat(regret_err ** 2, offsets) / sizes
    mae = np.add.reduceat(abs(regret_err), offsets) / sizes
    pair = np.add.reduceat(centered(err[:, None], sizes).ravel() ** 2, offsets)
    best = np.maximum.reduceat(y, offsets)
    picked = np.array([y[i + np.argmax(pred[i:i+n])] for i, n in zip(offsets, sizes)])
    flip = (best >= 1) & (np.minimum.reduceat(y, offsets) < 1)
    mask = sizes > 1
    return dict(cases=len(sizes), paired_cases=int(sum(mask)), flips=int(sum(flip)),
                flip_error_share=float(mse[flip].sum() / max(mse.sum(), 1e-15)),
                regret_rmse=float(np.sqrt(mse.mean())), regret_mae=float(mae.mean()),
                pair_rmse=float(np.sqrt(pair[mask].mean())) if mask.any() else None,
                selected_loss=float((best - picked).mean()),
                value_rmse=float(np.sqrt(np.mean(np.add.reduceat(err**2, offsets) / sizes))))


def solve(batch, alpha, pair_weight):
    x, y, sizes = batch
    xy = np.column_stack((x, y))
    mat = np.vstack((xy / np.sqrt(sizes.repeat(sizes))[:, None],
                     np.sqrt(pair_weight) * centered(xy, sizes)))
    gram = mat[:, :-1].T @ mat[:, :-1]
    gram[1:, 1:] += alpha * np.eye(len(gram) - 1)
    return np.linalg.solve(gram, mat[:, :-1].T @ mat[:, -1])


def fit(data, out):
    from hashlib import sha256
    old = json.loads((data / "model/model.json").read_text())
    model = ValueModel(old)
    seen = set()
    for split in ("train", "valid"):
        path = data / (split + ".jsonl.gz")
        if sha256(path.read_bytes()).hexdigest() != old[split + "_sha"]:
            raise ValueError("Incorrect comparison data")
    train = read_rows(data / "train.jsonl.gz", seen)
    # Four consecutive groups of complete cases, never splitting their arms.
    blocks = np.array_split(np.arange(len(train)), 4)
    folds = [(matrices([r for i, r in enumerate(train) if i not in b], model.inventory),
              matrices([train[i] for i in b], model.inventory)) for b in blocks]
    full = matrices(train, model.inventory)
    grid = []
    for alpha in (.125, .5, 2, 8, 32, 128):
        for pw in (.25, 1., 4.):
            pred = np.concatenate([predict(x, solve(tr, alpha, pw)) for tr, (x, _, _) in folds])
            grid.append(dict(alpha=alpha, pair_weight=pw, **diagnostics(pred, *full[1:])))
    best = min(grid, key=lambda x: x["regret_rmse"])
    weights = solve(full, best["alpha"], best["pair_weight"])
    # Validation and benchmark never select the fit.
    valid = matrices(read_rows(data / "valid.jsonl.gz", seen), model.inventory)
    report = dict(grid=grid, selected=best, old={}, new={})
    for label, w in [("old", model.weights), ("new", weights)]:
        report[label] = diagnostics(predict(valid[0], w), *valid[1:])
    config = dict(old, weights=weights.tolist(), alpha=best["alpha"],
                  pair_weight=best["pair_weight"], selection="grouped_regret_rmse")
    out.mkdir(parents=True, exist_ok=False)
    for name, doc in [("model", config), ("fit", report)]:
        with (out / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=V3)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    doc = fit(args.data, args.out)
    print({k: doc[k] for k in ("selected", "old", "new")})
