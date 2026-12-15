"""Paired full-run and 2^3 factorial analysis. The independent unit is one seed."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from potion_act_fit import ARMS, MODELS, OLD, ROOT, WEIGHTS
from potion_batch_stats import BOOTSTRAPS, RNG_SEED, compare, decision, describe
from potion_run_v4 import BASE, sha

COLUMNS = ("win_rate", "reach2", "reach3", "early_uses", "uses", "floor", "reward")
COMPARISONS = [(a, "ppo") for a in ARMS[1:]] + [(a, "v4") for a in ARMS[2:]]


def load(data, fit, arms=ARMS):
    data = Path(data)
    m = json.loads((data / "manifest.json").read_text())
    if (
        m["hashes"]["ppo"] != BASE
        or m["arms"] != list(arms)
        or min(m["runs"], m["worlds"]) < 1
        or m["offset"] < 0
    ):
        raise ValueError("Invalid manifest")
    for key in ["v4", *sorted(set(MODELS.values()))]:
        if m["hashes"][key] != sha(OLD if key == "v4" else fit / f"{key}.json"):
            raise ValueError(f"Incorrect model for {key}")
    seeds = [f"V4E{i:06d}" for i in range(m["offset"], m["offset"] + m["runs"])]
    if {p.stem for p in data.glob("V4E*.json")} != set(seeds):
        raise ValueError("Seed set incomplete or changed")
    rows = []
    for seed in seeds:
        row = json.loads((data / f"{seed}.json").read_text())
        if (
            row["seed"] != seed
            or row["worlds"] != m["worlds"]
            or {a for a in arms if row[a] is None} != set(row["errors"])
        ):
            raise ValueError(f"Invalid seed or coverage for {seed}")
        for arm in arms:
            r = row[arm]
            if r is None:
                if not row["errors"][arm]:
                    raise ValueError(f"Missing reason for {seed} {arm}")
                continue
            if (
                r["seed"] != seed
                or r["done"] is not True
                or type(r["won"]) is not bool
                or r.get("stuck")
                or r["act"] not in (1, 2, 3)
                or (r["won"] and r["act"] != 3)
                or (arm == "ppo" and r["plans"])
                or not 0 < r["steps"] <= 6000
                or any(
                    not 0 <= f <= r["floor"] or not 0 <= i < r["steps"]
                    for f, i, _ in r["used"]
                )
            ):
                raise ValueError(f"Invalid arm for {seed} {arm}")
            for p in r["plans"]:
                decision(p, m["worlds"])
        rows.append(row)
    return m, rows


def metrics(r):
    act2, act3 = r["act"] >= 2, r["act"] >= 3
    return (
        int(r["won"]),
        int(act2),
        int(act3),
        sum(f <= 16 for f, *_ in r["used"]),
        len(r["used"]),
        r["floor"],
        round(float(WEIGHTS @ [act2, act3, r["won"]]), 2),
    )


def holm(values):
    """Step-down adjusted p values for a single family of tests."""
    adjusted = {}
    p = 0.0
    for i, k in enumerate(sorted(values, key=values.get)):
        p = max(p, min(1.0, values[k] * (len(values) - i)))
        adjusted[k] = p
    return adjusted


def factor_pairs(factor):
    def off(arm):
        return arm.replace(factor, "") or "v4"

    return [(arm, off(arm)) for arm in ARMS[2:] if factor in arm]


def paired_ci(d):
    rng = np.random.default_rng(RNG_SEED)
    boot = np.empty((BOOTSTRAPS, d.shape[1]))
    for i in range(0, BOOTSTRAPS, 512):
        block = boot[i : i + 512]
        block[:] = d[rng.integers(len(d), size=(len(block), len(d)))].mean(axis=1)
    return np.quantile(boot, [0.025, 0.975], axis=0)


def effects(mats):
    # Average over four settings within a seed FIRST. The four comparisons
    # are correlated. Bootstrap entire seeds, not interventions or arms.
    effects = {}
    for factor in "ABC":
        pairs = factor_pairs(factor)
        individual = {f"{a}-{b}": mats[a] - mats[b] for a, b in pairs}
        d = np.mean(list(individual.values()), axis=0)
        ci = paired_ci(d)
        effects[factor] = {
            "delta": dict(zip(COLUMNS, d.mean(0).tolist())),
            "ci95": dict(zip(COLUMNS, ci.T.tolist())),
            "seed_signs": [int(np.sum(np.sign(d[:, 0]) == i)) for i in (1, 0, -1)],
            "conditional": {
                k: dict(zip(COLUMNS, v.mean(0).tolist())) for k, v in individual.items()
            },
        }
    return effects


def first_difference(left, right):
    """Descriptive only. A changed plan can still execute the same actions."""
    a, b = left["plans"], right["plans"]
    for x, y in zip(a, b):
        if (x["step"], x["floor"]) != (y["step"], y["floor"]):
            return "unmatched"
        if x["choice"] != y["choice"]:
            floor = x["floor"]
            if floor in (17, 32):
                return "boss_1_or_2"
            return "early" if floor <= 16 else "other"
    return "same" if len(a) == len(b) else "unmatched"


def win_bounds(rows, contrasts):
    """All assigned seeds, preserving known wins even on incomplete rows.

    Each arm occurs exactly once per contrast set, with a fixed sign, so these
    endpoints are attained by setting each unknown win indicator to 0 or 1.
    These are missing-data bounds and do not cover sampling uncertainty.
    """
    low = high = 0
    for r in rows:
        for a, b in contrasts:
            left, right = r[a], r[b]
            low += (left["won"] if left else 0) - (right["won"] if right else 1)
            high += (left["won"] if left else 1) - (right["won"] if right else 0)
    scale = len(rows) * len(contrasts)
    return [low / scale, high / scale]


def summarize(rows):
    full = [r for r in rows if not r["errors"]]
    if not full:
        raise ValueError("No complete seed")
    values = {a: np.array([metrics(r[a]) for r in full]) for a in ARMS}
    arms = {}
    for a, mat in values.items():
        sums = mat.sum(0)
        arms[a] = dict(
            describe(full, a),
            reach2=int(sums[1]),
            reach3=int(sums[2]),
            early_uses=int(sums[3]),
            mean_reward=float(mat[:, -1].mean()),
        )
    pairs = {}
    for a, b in COMPARISONS:
        item = compare(full, a, b)
        d = values[a] - values[b]
        intervals = paired_ci(d[:, 1:4])
        for i, key in enumerate(COLUMNS[1:4]):
            item["delta"][key] = float(d[:, i + 1].mean())
            item["ci95"][key] = intervals[:, i].tolist()
        item["stage_discordance"] = {
            key: {"gained": int((d[:, i] > 0).sum()), "lost": int((d[:, i] < 0).sum())}
            for i, key in enumerate(COLUMNS[1:3], start=1)
        }
        item["changed_use_logs"] = sum(r[a]["used"] != r[b]["used"] for r in full)
        item["changed_plan_logs"] = sum(
            [(x["step"], x["choice"]) for x in r[a]["plans"]]
            != [(x["step"], x["choice"]) for x in r[b]["plans"]]
            for r in full
        )
        pairs[f"{a}-{b}"] = item
    for key, p in holm({k: v["mcnemar_p"] for k, v in pairs.items()}).items():
        pairs[key]["holm_p"] = p
    available = {}
    if len(full) != len(rows):
        for a, b in COMPARISONS:
            matched = [r for r in rows if r[a] and r[b]]
            available[f"{a}-{b}"] = compare(matched, a, b)
    first = {
        f"{a}-{b}": dict(Counter(first_difference(r[a], r[b]) for r in full))
        for factor in "ABC"
        for a, b in factor_pairs(factor)
    }
    return {
        "unresolved_win_rate_bounds": {
            "pairs": {f"{a}-{b}": win_bounds(rows, [(a, b)]) for a, b in COMPARISONS},
            "effects": {f: win_bounds(rows, factor_pairs(f)) for f in "ABC"},
        },
        "first_plan_change": first,
        "requested": len(rows),
        "complete": len(full),
        "excluded": {r["seed"]: r["errors"] for r in rows if r["errors"]},
        "methods": {
            "ci95": "unadjusted percentile bootstrap of whole seeds",
            "resamples": BOOTSTRAPS,
            "rng_seed": RNG_SEED,
            "win_rate": "fraction",
            "holm_family": len(pairs),
            "effects": "on minus off within seed, equally weighted over four contexts",
        },
        "arms": arms,
        "comparisons": pairs,
        "effects": effects(values),
        "available": available,
    }


def write_report(data, fit, out):
    m, rows = load(data, fit)
    report = dict(manifest=m, **summarize(rows))
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / name).exists() for name in ("summary.json", "paired.csv", "runs.zip")
    ):
        raise FileExistsError("Choose a new report directory")
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    with (out / "paired.csv").open("x", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            ["seed", "complete", "arm", "win", *COLUMNS[1:], "steps", "plans", "error"]
        )
        for r in rows:
            for a in ARMS:
                x = r[a]
                numbers = (
                    (*metrics(x), x["steps"], len(x["plans"]))
                    if x
                    else ("",) * (len(COLUMNS) + 2)
                )
                writer.writerow(
                    [
                        r["seed"],
                        int(not r["errors"]),
                        a,
                        *numbers,
                        r["errors"].get(a, ""),
                    ]
                )
    with ZipFile(out / "runs.zip", "x", compression=ZIP_DEFLATED, compresslevel=9) as z:
        for name in ["manifest.json", *(r["seed"] + ".json" for r in rows)]:
            z.write(data / name, name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=ROOT / "experiments/potion_v42/fit")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = write_report(args.data, args.fit, args.out)
    for a, s in report["arms"].items():
        print(a, s["reach2"], s["reach3"], s["wins"], s["early_uses"], s["uses"])
    for a, s in report["effects"].items():
        print(a, s["delta"]["win_rate"], s["ci95"]["win_rate"])
