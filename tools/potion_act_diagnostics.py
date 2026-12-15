"""Check the sign of use/hold rankings on independent archives and inventory sensitivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from potion_act_fit import MODELS, OLD, ROOT, ActValue
from sts2rl.potion_v4_value import N_SCALARS, RunValue


def sensitivity(x, model):
    # Shift stock and one potion's type count together. Do not add any effect.
    r, c = np.where(x[:, N_SCALARS:] > 0)
    less = x[r].copy()
    less[:, 11] -= 1
    less[np.arange(len(r)), c + N_SCALARS] -= 1
    delta = model.predict(less) - model.predict(x[r])
    act = x[r, 1] + 2 * x[r, 2] + 1
    return {
        k: {
            "pairs": len(d),
            "prefer_less": int((d > 0).sum()),
            "mean_delta": float(d.mean()),
        }
        for k, d in [("all", delta)]
        + [(f"act{i}", delta[act == i]) for i in range(1, 4)]
    }


def direction(cases, model):
    # Only rank pairs requiring two predictions. Never use victory or floor as an input.
    arms = [[case["arms"][key] for key in ("use", "hold")] for case in cases]
    pending = [pair for pair in arms if all(a["state"] is not None for a in pair)]
    x = np.array([[a["state"] for a in pair] for pair in pending])
    p = model.predict(x)
    y = np.array([[int(a["won"]) for a in pair] for pair in pending])
    observed, predicted = np.sign(y[:, 0] - y[:, 1]), np.sign(p[:, 0] - p[:, 1])
    return {
        "pairs": len(cases),
        "nonterminal": len(pending),
        "decisive": int((observed != 0).sum()),
        "use_only": int((observed == 1).sum()),
        "hold_only": int((observed == -1).sum()),
        "correct": int((observed * predicted > 0).sum()),
        "tied": int(((observed != 0) & (predicted == 0)).sum()),
        "prefer_use": int((predicted > 0).sum()),
    }


def diagnostic(fit):
    models = {"v4": RunValue.load(OLD)}
    train = set(json.loads(OLD.read_text())["train_seeds"])
    for arm, key in MODELS.items():
        cfg = json.loads((fit / f"{key}.json").read_text())
        if train != set(cfg["train_seeds"]):
            raise ValueError("Inconsistent training data")
        models[arm] = ActValue(arm, cfg)
    with ZipFile(ROOT / "experiments/potion_v4/train.zip") as z:
        x = np.array(
            [
                s
                for seed in sorted(train)
                for s in json.loads(z.read(f"{seed}.json"))["states"]
            ]
        )
    result = {"remove_one": {a: sensitivity(x, m) for a, m in models.items()}}
    with ZipFile(ROOT / "experiments/potion_cf/runs.zip") as z:
        for folder in ("cftrain", "cftest"):
            rows = [
                json.loads(z.read(f))
                for f in sorted(z.namelist())
                if f.startswith(folder + "/") and f.endswith(".json")
            ]
            if {r["seed"] for r in rows} & train:
                raise ValueError("Training overlap")
            cases = [c for r in rows for c in r["cases"]]
            result[folder] = {a: direction(cases, m) for a, m in models.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=ROOT / "experiments/potion_v42/fit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = diagnostic(args.fit)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    for k, v in report["remove_one"].items():
        print(k, v["all"], report["cftrain"][k]["correct"], report["cftest"][k])
