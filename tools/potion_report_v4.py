"""Audit matched full runs, summarize the search, and check stock sensitivity."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2rl.potion_v4_value import NAMES, N_SCALARS, RunValue


def sensitivity(model, rows):
    """Remove one of each available potion in turn, holding other inputs fixed."""
    changes = []
    for x in rows:
        for i in range(N_SCALARS, len(x)):
            if x[i] > 0:
                y = x.copy()
                y[i] -= 1
                y[NAMES.index("stock")] -= 1
                changes.append(float(model.predict(y) - model.predict(x)))
    return dict(n=len(changes), increased=sum(d > 0 for d in changes),
                mean_delta=float(np.mean(changes)) if changes else None)


def summarize(folder, config):
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("V4E*.json"))]
    seen = set(config["train_seeds"])
    if not rows:
        raise ValueError("No matched runs")
    for r in rows:
        if r["seed"] in seen or any(not r[k]["done"] or r[k]["seed"] != r["seed"]
                                     for k in ("ppo", "v4")):
            raise ValueError("Duplicate, incomplete or unpaired run")
        seen.add(r["seed"])
        for p in r["v4"]["plans"]:
            if "fallback" in p:
                if p["choice"] != "ppo":
                    raise ValueError("Invalid fallback")
                continue
            if (p["worlds"] != r["worlds"] or p["q"][p["choice"]] != max(p["q"].values())
                    or any(not 0 <= q <= 1 or abs(max(p["q"].values()) - q - p["regret"][k]) > 1e-10
                           for k, q in p["q"].items())):
                raise ValueError("Invalid paired score")
    choices = Counter()
    for r in rows:
        for p in r["v4"]["plans"]:
            k = p["choice"]
            choices[p.get("fallback", "protect" if k.isdigit() else k.split(":")[0])] += 1
    out = dict(pairs=len(rows), excluded=sorted(p.stem for p in folder.glob("*.invalid")),
               decisions=dict(choices), gained=sum(r["v4"]["won"] and not r["ppo"]["won"] for r in rows),
               lost=sum(r["ppo"]["won"] and not r["v4"]["won"] for r in rows))
    for k in ("ppo", "v4"):
        runs = [r[k] for r in rows]
        out[k] = dict(wins=sum(s["won"] for s in runs), uses=sum(len(s["used"]) for s in runs),
                      mean_floor=sum(s["floor"] for s in runs) / len(runs))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--test", type=Path, required=True)
    cli.add_argument("--train", type=Path)
    args = cli.parse_args()
    cfg = json.loads(args.model.read_text(encoding="utf-8"))
    report = summarize(args.test, cfg)
    if args.train:
        xs = (x for seed in cfg["train_seeds"]
              for x in json.loads((args.train / (seed+".json")).read_text(encoding="utf-8"))["states"])
        report["remove_one"] = sensitivity(RunValue(cfg), xs)
    print(json.dumps(report, indent=2))
