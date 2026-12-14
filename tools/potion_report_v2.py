"""Replay decisions from logged probes. No simulator or base weights needed for this report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from potion_dataset import read_rows
from potion_eval_v2 import policy_rows
from potion_fit import sha
from potion_fit_v2 import errors, matrices, validate
from sts2rl.potion_dynamic import CELLS, FAIRY, MODES, InventoryModel


def summarize(rows, mode):
    d = [r[mode] for r in rows]
    return dict(
        n=len(d),
        **{
            k: sum(x[k] for x in d)
            for k in (
                "now",
                "used",
                "first_won",
                "hp",
                "fairy_used",
                "eligible",
                "offered",
                "taken",
                "swapped",
                "skipped",
                "continued",
                "last_won",
                "last_hp",
                "next_used",
            )
        },
    )


def paired(rows, mode, ref):
    # Resample paired seeds within each act x room x active-potion stratum.
    keys = ("first_won", "hp", "used", "last_won", "last_hp")
    delta = np.array([[int(r[mode][k]) - int(r[ref][k]) for k in keys] for r in rows])
    rng = np.random.default_rng(20261214)
    draws = np.zeros((10000, len(keys)))
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["act"], r["room"], r["potion"]), []).append(i)
    for ids in groups.values():
        draw = rng.choice(ids, (len(draws), len(ids)))
        draws += delta[draw].sum(1)
    ci = np.quantile(draws / len(rows), [0.025, 0.975], axis=0)
    stats = {
        k: {
            "diff": int(delta[:, i].sum()),
            "mean": float(delta[:, i].mean()),
            "ci95": ci[:, i].tolist(),
            "better": int((delta[:, i] > 0).sum()),
            "worse": int((delta[:, i] < 0).sum()),
        }
        for i, k in enumerate(keys)
    }
    stats["arm_changes"] = sum(r[mode]["now"] != r[ref]["now"] for r in rows)
    return stats


def audit(data, results, model):
    if len(data) != len(results):
        raise ValueError("incomplete test")
    records = []
    for row, res in zip(data, results):
        c = row["case"]
        if c["seed"] != res["seed"]:
            raise ValueError("misaligned seeds")
        ref = policy_rows(row, model)
        price = model.price(c)
        for k, v in price.items():
            if not np.isclose(v, res["price"][k], atol=1e-7):
                raise ValueError("incorrect price")
        r = dict(
            seed=c["seed"],
            act=c["act"],
            room=c["room"],
            second=c["second"],
            potion=c["potions"][0],
            hp0=c["hp"],
            full=FAIRY in c["potions"],
            offer=row["reward"]["offer"],
            **price,
        )
        seen = {}
        for mode in MODES:
            d = json.loads(json.dumps(res["decisions"][mode]))
            expected = json.loads(json.dumps(ref[mode]))
            if any(d[k] != expected[k] for k in ("arm", "follow", "event")):
                raise ValueError(("policy mismatch", c["seed"], mode))
            for key, v in expected["scores"].items():
                np.testing.assert_allclose(v, d["scores"][key], atol=1e-7)
            first = row["actual"][d["arm"]]
            reward = row["reward"]
            last = d["last"]
            if d["follow"] is None:
                if last != first:
                    raise ValueError("terminal outcome changed")
            else:
                signature = json.dumps(d["follow"], sort_keys=True)
                if seen.setdefault(signature, last) != last or (last["hp"] > 0) != last["won"]:
                    raise ValueError("inconsistent continuation")
            event = d["event"]
            offered = first["won"] and bool(reward["offer"])
            if offered != (event != "none"):
                raise ValueError("reward mismatch")
            r[mode] = {
                "now": d["arm"] == "U",
                "used": first["used"],
                "first_won": first["won"],
                "hp": first["hp"],
                "fairy_used": FAIRY in c["potions"] and FAIRY not in first["inv"],
                "eligible": first["won"] and reward["eligible"],
                "offered": offered,
                "taken": event == "take",
                "swapped": event == "swap",
                "skipped": event == "skip",
                "continued": d["follow"] is not None,
                "last_won": last["won"],
                "last_hp": last["hp"],
                "next_used": last["used"] if d["follow"] else 0,
            }
        records.append(r)
    return records


def summarize_run(root):
    model_data = json.loads((root / "model/model.json").read_text())
    model = InventoryModel(model_data)
    splits = {}
    for s in ("train", "valid", "test"):
        path = root / (s + ".jsonl.gz")
        if s != "test" and sha(path) != model_data[s + "_sha"]:
            raise ValueError("weights and data mismatch")
        splits[s] = read_rows(path)
        validate(splits[s], s, 2 if s == "test" else 0)
    all_seeds = [r["case"]["seed"] for batch in splits.values() for r in batch]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("overlapping sets")
    test = splits["test"]
    rows = audit(test, read_rows(root / "outcomes.jsonl.gz"), model)
    fit = json.loads((root / "model/fit.json").read_text())
    x, y = matrices(test)
    out = {
        "n": {s: len(v) for s, v in splits.items()},
        "test_errors": errors(x @ model.weights, y),
        "constant": errors(np.array(fit["mean"]), y),
        "totals": {m: summarize(rows, m) for m in MODES},
        "comparison": {m: paired(rows, "dynamic", m) for m in MODES[:-1]},
        "cells": {},
        "distinct_worlds": sum(r["probes"][0] != r["probes"][1] for r in test if r["probes"]),
        "ready": sum(bool(r["probes"]) for r in test),
        "reward_draws": {
            "expected": sum(r["probability"] for r in rows),
            "sampled": sum(bool(r["offer"]) for r in rows),
        },
    }
    for act, room in CELLS:
        subset = [r for r in rows if r["act"] == act and r["room"] == room]
        out["cells"][f"{act}-{room}"] = dict(
            price=np.mean([r["cost"] for r in subset]),
            relief_full=np.mean([r["relief"] for r in subset if r["full"]]),
            **{m: summarize(subset, m) for m in MODES},
        )
    changed = [r["seed"] for r in rows if r["dynamic"]["now"] != r["no_refill"]["now"]]
    out["refill_changed"] = changed
    with (root / "paired.csv").open("w", newline="") as f:
        records = [
            dict(
                **{k: v for k, v in r.items() if k not in MODES},
                **{m + "_" + k: int(v) for m in MODES for k, v in r[m].items()},
            )
            for r in rows
        ]
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    result = summarize_run(p.parse_args().run)
    print(json.dumps({k: v for k, v in result.items() if k != "cells"}, indent=2))
