"""Train with paired full-run outcomes. Keep entire seeds together at every split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2rl.potion_cf_value import Pairs, fit
from sts2rl.potion_v4_value import RunValue


def read_cases(folder):
    cases, seen = [], set()
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        seed = row["seed"]
        if not seed or seed in seen:
            raise ValueError(f"Missing or duplicate seed in {path}")
        seen.add(seed)
        keys = set()
        for case in row["cases"]:
            key = case["step"], case["slot"]
            if key in keys:
                raise ValueError(f"Duplicate intervention: {seed}/{key}")
            keys.add(key)
            cases.append((seed, case))
    if not seen:
        raise ValueError(f"No input seeds in {folder}")
    return cases, seen


def folds(cases):
    seeds = sorted({seed for seed, _ in cases},
                   key=lambda s: hashlib.sha256(s.encode()).digest())
    lookup = {seed: i % min(4, len(seeds)) for i, seed in enumerate(seeds)}
    return np.asarray([lookup[seed] for seed, _ in cases], dtype=int)


def metrics(targets, pred):
    delta = targets[:, 0] - targets[:, 1]
    estimate = pred[:, 0] - pred[:, 1]
    decisive = delta != 0
    right = int(np.sum(delta * estimate > 0))
    n = int(decisive.sum())
    return dict(pairs=len(delta), use_wins=int((delta > 0).sum()), hold_wins=int((delta < 0).sum()),
                delta_rmse=float(np.sqrt(np.mean((estimate - delta) ** 2))) if len(delta) else None,
                mean_delta=float(estimate.mean()) if len(delta) else None,
                decisive=n, correct=right, tied_predictions=int(np.sum(decisive & (estimate == 0))),
                direction_accuracy=right / n if n else None)


def evaluate(batch, predictions):
    # Separate the learned comparison from easy terminal wins/losses.
    both = (batch.ids >= 0).all(axis=1)
    return dict(unique_states=len(batch.y),
                all={name: metrics(batch.targets, p) for name, p in predictions.items()},
                both_nonterminal={name: metrics(batch.targets[both], p[both])
                                  for name, p in predictions.items()})


def train(folder, out, test=None, baseline=None):
    cases, seen = read_cases(folder)
    if not cases:
        raise ValueError("No complete use/hold pairs")
    batch = Pairs(cases)
    if not len(batch.y):
        raise ValueError("No nonterminal observations to fit")
    held, test_seeds = read_cases(test) if test is not None else ([], set())
    if seen & test_seeds:
        raise ValueError("Training and test seeds overlap")
    previous = None
    if baseline is not None:
        old = json.loads(baseline.read_text(encoding="utf-8"))
        if (seen | test_seeds).intersection(old["train_seeds"]):
            raise ValueError("Baseline was trained on evaluation seeds")
        previous = RunValue(old)
    groups = folds(cases)
    k = len(np.unique(groups))
    report = dict(seeds=len(seen), used_seeds=len({s for s, _ in cases}),
                  pairs=len(cases), unique_states=len(batch.y),
                  folds=k if k >= 2 else 0, oof=None)
    if k >= 2:
        oof = {name: np.empty_like(batch.targets) for name in ("paired", "absolute_only", "constant")}
        for group in range(k):
            tr = Pairs([row for i, row in enumerate(cases) if groups[i] != group])
            valid = Pairs([row for i, row in enumerate(cases) if groups[i] == group])
            oof["paired"][groups == group] = valid.predictions(RunValue(fit(tr)))
            oof["absolute_only"][groups == group] = valid.predictions(RunValue(fit(tr, pair_weight=0.)))
            oof["constant"][groups == group] = valid.predictions(tr.constant())
        if previous is not None:
            oof["v4"] = batch.predictions(previous)
        report["oof"] = evaluate(batch, oof)
    config = fit(batch)
    config.update(train_seeds=sorted(seen), objective="paired-a10-v1")
    if test is not None:
        valid = Pairs(held)
        predictions = dict(paired=valid.predictions(RunValue(config)),
                           absolute_only=valid.predictions(RunValue(fit(batch, pair_weight=0.))),
                           constant=valid.predictions(batch.constant()))
        if previous is not None:
            predictions["v4"] = valid.predictions(previous)
        report["test"] = dict(seeds=len(test_seeds), used_seeds=len({s for s, _ in held}),
                              **evaluate(valid, predictions))
    out.mkdir(parents=True, exist_ok=False)
    for name, obj in (("model", config), ("metrics", report)):
        with (out / f"{name}.json").open("x", encoding="utf-8") as f:
            json.dump(obj, f, allow_nan=False, indent=2)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--test", type=Path)
    cli.add_argument("--baseline", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(train(args.data, args.out, args.test, args.baseline), indent=2))
