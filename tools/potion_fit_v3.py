"""Fit paired continuation values on V3 train and valid encounters only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sts2rl.potion_dynamic import FAIRY, InventoryModel  # noqa: E402
from sts2rl.potion_v3_value import ValueModel, features, predict, utility  # noqa: E402

PRIOR = ROOT / "experiments/potion_value_v2/model/model.json"


def read_rows(path, seen):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        case = row["case"]
        seed = case["seed"]
        if seed in seen:
            raise ValueError(f"Duplicate or overlapping seed {seed}")
        seen.add(seed)
        pots = case["potions"]
        capacity = case.get("capacity", 2)
        active = {i for i, p in enumerate(pots) if p and p != FAIRY}
        if len(pots) > capacity or len(row["arms"]) != 2 ** len(active):
            raise ValueError(f"Invalid paired arms for {seed}")
        for mask, arm in row["arms"].items():
            if len(mask) != capacity or any(
                bit != "0" and (bit != "1" or i not in active) for i, bit in enumerate(mask)
            ):
                raise ValueError(f"Invalid action mask for {seed}/{mask}")
            first, last = arm["first"], arm["last"]
            if not 0 <= first["used"] <= mask.count("1"):
                raise ValueError(f"Unexpected use for {seed}/{mask}")
            for end in (first, last):
                if end["won"] != (end["hp"] > 0):
                    raise ValueError(f"Inconsistent outcome for {seed}/{mask}")
            if (not first["won"] or case["second"]) and utility(first) != utility(last):
                raise ValueError(f"Invalid terminal outcome for {seed}/{mask}")
    return rows


def matrices(rows, inventory):
    """Each case has unit total arm weight and, if possible, unit pair weight."""
    x, y, sizes = [], [], []
    for row in rows:
        start = len(y)
        for arm in row["arms"].values():
            vector = features(row["case"], arm["first"], inventory)
            if vector is not None:
                x.append(vector)
                y.append(utility(arm["last"]))
        if len(y) > start:
            sizes.append(len(y) - start)
    if not y:
        raise ValueError("No surviving first fights with a continuation")
    return np.array(x), np.array(y), np.array(sizes)


def centered(values, sizes):
    # Mean squared difference over all unordered pairs equals 2 * sample variance.
    # Center per case to avoid materializing quadratically many mask pairs.
    starts = np.cumsum(sizes) - sizes
    means = np.add.reduceat(values, starts, axis=0) / sizes[:, None]
    scale = np.sqrt(2.0 / np.maximum(1, sizes - 1))
    return (values - means.repeat(sizes, axis=0)) * scale.repeat(sizes)[:, None]


def errors(pred, batch):
    _, y, sizes = batch
    residual = pred - y
    mse = np.average(residual ** 2, weights=1 / sizes.repeat(sizes))
    pair_sum = np.sum(centered(residual[:, None], sizes) ** 2)
    paired = np.count_nonzero(sizes > 1)
    return dict(
        cases=len(sizes), arms=len(y), pairs=int(np.sum(sizes * (sizes - 1) // 2)),
        rmse=float(np.sqrt(mse)),
        pair_rmse=float(np.sqrt(pair_sum / paired)) if paired else None,
        loss=float(mse + pair_sum / len(sizes)),
    )


def fit(tr, va):
    x, y, sizes = tr
    xy = np.column_stack((x, y))
    rows = np.vstack((xy / np.sqrt(sizes.repeat(sizes))[:, None], centered(xy, sizes)))
    design, target = rows[:, :-1], rows[:, -1]
    gram = design.T @ design
    rhs = design.T @ target
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    grid, candidates = [], []
    for alpha in (0.125, 0.5, 2, 8, 32, 128):
        w = np.linalg.solve(gram + alpha * penalty, rhs)
        grid.append(dict(alpha=alpha, **errors(predict(va[0], w), va)))
        candidates.append(w)
    best = min(range(len(grid)), key=lambda k: grid[k]["loss"])
    return candidates[best], grid[best], grid


def train(data, out):
    seen, hashes = set(), {}
    splits = []
    for split in ("train", "valid"):
        path = data / (split + ".jsonl.gz")
        hashes[split + "_sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
        splits.append(read_rows(path, seen))
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    inventory = InventoryModel(prior)
    tr, va = [matrices(rows, inventory) for rows in splits]
    w, best, grid = fit(tr, va)
    _, hp_only, _ = fit(*(matrices(rows, None) for rows in splits))
    model = dict(format=3, base=prior["base"], inventory=prior, weights=w.tolist(),
                 alpha=best["alpha"], **hashes)
    report = dict(
        train_n=len(splits[0]), valid_n=len(splits[1]), alpha=best["alpha"],
        train=errors(predict(tr[0], w), tr), valid=best, grid=grid,
        valid_constant=errors(np.average(tr[1], weights=1 / tr[2].repeat(tr[2])), va),
        valid_hp_only=hp_only,
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, doc in (("model", model), ("fit", report)):
        with (out / (name + ".json")).open("x", encoding="utf-8") as f:
            f.write(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    check = ValueModel(json.loads((out / "model.json").read_text(encoding="utf-8")))
    np.testing.assert_array_equal(w, check.weights)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.data, args.out)
