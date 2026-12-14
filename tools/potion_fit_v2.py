"""Estimate the value of one extra usable bottle from matched A10 combat outcomes."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from potion_collect_v2 import BASE
from potion_dataset import read_rows
from potion_fit import sha
from potion_scenes import POTIONS, cases
from sts2rl.potion_dynamic import (
    FAIRY,
    InventoryModel,
    design,
    drop_probability,
    pool_probabilities,
    targets,
)


def validate(rows, split, worlds):
    reps, rem = divmod(len(rows), 9 * len(POTIONS))
    if (
        not reps
        or rem
        or [r["case"] for r in rows] != [json.loads(json.dumps(asdict(c))) for c in cases(split, reps)]
    ):
        raise ValueError("wrong split, seed order or missing cases")
    for row in rows:
        c, p, r = row["case"], row["point"], row["reward"]
        prob = drop_probability(c["act"], c["room"], c["odds"])
        if (not prob and r["offer"]) or r["eligible"] != (prob > 0):
            raise ValueError("invalid drop")
        expected = c["odds"] + ((-0.1 if r["offer"] else 0.1) if r["eligible"] else 0)
        if abs(r["odds"] - expected) > 1e-5:
            raise ValueError("invalid reward odds update")
        if "use" not in p:
            if (
                row["probes"]
                or row["actual"]["U"] != row["actual"]["B"]
                or row["actual"]["D"] != row["actual"]["B"]
            ):
                raise ValueError("bad no-op record")
            continue
        if (
            len(row["probes"]) != worlds
            or p["use"] == p["defer"]
            or p["base"] not in (p["use"], p["defer"])
        ):
            raise ValueError("bad window")
        for arms in [row["actual"], *row["probes"]]:
            if arms["U"]["used"] != 1 or arms["B"]["used"] or arms["D"]["used"] not in (0, 1):
                raise ValueError("bad intervention")
            for a in arms.values():
                if a["won"] != (a["hp"] > 0) or (c["potions"][0] in a["inv"]) == bool(a["used"]):
                    raise ValueError(("bad outcome", c, a))


def matrices(rows):
    x, y = [], []
    for r in rows:
        c = r["case"]
        x.append(
            design(
                c["act"],
                c["room"],
                c["second"],
                c["hp"],
                FAIRY in c["potions"],
                c["potions"][0],
                POTIONS,
            )
        )
        y.append(targets(r["actual"]))
    return np.array(x), np.array(y)


def errors(pred, y):
    return {
        "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        "mae": float(np.abs(pred - y).mean()),
        "rmse_arms": np.sqrt(np.mean((pred - y) ** 2, axis=0)).tolist(),
    }


def train(data, out):
    train_file, valid_file = data / "train.jsonl.gz", data / "valid.jsonl.gz"
    pool = json.loads((data / "pool.json").read_text())
    tr, va = read_rows(train_file), read_rows(valid_file)
    validate(tr, "train", 0)
    validate(va, "valid", 0)
    x, y = matrices(tr)
    vx, vy = matrices(va)
    grid = []
    for alpha in [0.5, 2, 8, 32, 128, 512]:
        penalty = np.eye(x.shape[1]) * alpha
        penalty[0, 0] = 0.0
        w = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        grid.append({"alpha": alpha, "weights": w.tolist(), "valid": errors(vx @ w, vy)})
    choice = min(grid, key=lambda g: g["valid"]["rmse"])
    model = dict(
        format=2,
        types=list(POTIONS),
        pool=pool_probabilities(pool),
        base=BASE,
        train_sha=sha(train_file),
        valid_sha=sha(valid_file),
        **choice,
    )
    report = {
        "train_n": len(tr),
        "valid_n": len(va),
        "alpha": choice["alpha"],
        "mean": y.mean(0).tolist(),
        "grid": [dict(alpha=g["alpha"], **g["valid"]) for g in grid],
        "train": errors(x @ np.array(choice["weights"]), y),
        "valid_constant": errors(y.mean(0), vy),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, doc in [("model", model), ("fit", report)]:
        (out / (name + ".json")).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    check = InventoryModel(json.loads((out / "model.json").read_text()))
    np.testing.assert_array_equal(check.weights, np.array(choice["weights"]))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train(args.data, args.out)
