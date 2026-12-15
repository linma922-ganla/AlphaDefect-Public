"""Analyze a fixed, independent cohort of matched whole A10 runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from potion_act_fit import ROOT
from potion_act_stats import holm, load, metrics, paired_ci, win_bounds
from potion_batch_stats import BOOTSTRAPS, RNG_SEED, describe, mcnemar
from potion_run_v4 import sha

ARMS = ("ppo", "v4", "ABC")
OFFSET, N, BLOCK = 208, 1024, 128
METRICS = ("win_rate", "reach2", "reach3", "early_uses", "uses", "floor")
PRIMARY = tuple((k, "ppo") for k in ARMS[1:])
SECONDARY = (("ABC", "v4"),)
FIT = ROOT / "experiments/potion_v42/fit"


def read(data):
    manifest, rows = load(data, FIT, arms=ARMS)
    if (manifest["offset"], manifest["runs"], manifest["worlds"]) != (OFFSET, N, 2):
        raise ValueError("Unexpected cohort, seed range or budget")
    # Check frozen weights. Compiling the same engine on another host may change its hash.
    reference = json.loads((ROOT / "experiments/potion_v42/summary.json").read_text())[
        "manifest"
    ]
    if any(
        manifest["hashes"][k] != reference["hashes"][k] for k in ("ppo", "v4", "BC")
    ):
        raise ValueError("Weights changed since the pilot")
    manifest["matches_pilot_binary"] = (
        manifest["hashes"]["engine"] == reference["hashes"]["engine"]
    )
    if manifest["offset"] < reference["offset"] + reference["runs"]:
        raise ValueError("Overlap with pilot")
    return manifest, rows


def arm_summary(rows, key):
    result = describe(rows, key)
    result.update(
        reach2=sum(r[key]["act"] >= 2 for r in rows),
        reach3=sum(r[key]["act"] >= 3 for r in rows),
        early_uses=sum(metrics(r[key])[3] for r in rows),
    )
    return result


def difference(rows, left, right):
    if not rows:
        return {"n": 0, "delta": None}
    left_only = sum(r[left]["won"] and not r[right]["won"] for r in rows)
    right_only = sum(r[right]["won"] and not r[left]["won"] for r in rows)
    both = sum(r[left]["won"] and r[right]["won"] for r in rows)
    return {
        "n": len(rows),
        "left_wins": both + left_only,
        "right_wins": both + right_only,
        "gained": left_only,
        "lost": right_only,
        "delta": (left_only - right_only) / len(rows),
    }


def interval(rows, a, b):
    result = difference(rows, a, b)
    if rows:
        d = np.asarray([[int(r[a]["won"]) - int(r[b]["won"])] for r in rows])
        result["ci95"] = paired_ci(d)[:, 0].tolist()
        result["p"] = mcnemar(result["gained"], result["lost"])
    return result


def complete(rows):
    return [r for r in rows if not r["errors"]]


def assess(rows, block=BLOCK):
    if block <= 0 or len(rows) % (2 * block) or len(rows) < 2 * block:
        raise ValueError("Expected an even number of whole blocks")
    full = complete(rows)
    if not full:
        raise ValueError("No complete seed")
    sets = [rows[i : i + block] for i in range(0, len(rows), block)]
    halves = [complete(rows[: len(rows) // 2]), complete(rows[len(rows) // 2 :])]
    available = {a: [r for r in rows if r[a] is not None] for a in ARMS}
    summary = {
        "requested": len(rows),
        "complete": len(full),
        "excluded": {r["seed"]: r["errors"] for r in rows if r["errors"]},
        "methods": {
            "primary": "complete seeds, each search policy against PPO",
            "secondary": "contrasts among search policies",
            "p": "two-sided exact McNemar, Holm within each family",
            "ci95": "paired seed percentile bootstrap, individual intervals",
            "resamples": BOOTSTRAPS,
            "rng_seed": RNG_SEED,
            "units": "proportions, potion uses per run, floor",
            "block_size": block,
        },
        "arms": {a: arm_summary(full, a) for a in ARMS},
        "all_attempts": {
            a: {
                "resolved": len(rs),
                "unresolved": len(rows) - len(rs),
                "confirmed_wins": sum(r[a]["won"] for r in rs),
                "errors": dict(
                    Counter(r["errors"][a] for r in rows if a in r["errors"])
                ),
            }
            for a, rs in available.items()
        },
        "blocks": [
            {
                "first": rs[0]["seed"],
                "last": rs[-1]["seed"],
                "complete": len(complete(rs)),
                "wins": {a: sum(r[a]["won"] for r in complete(rs)) for a in ARMS},
            }
            for rs in sets
        ],
    }
    matrix = {a: np.array([metrics(r[a])[:-1] for r in full]) for a in ARMS}
    # With a common complete cohort, reuse the very same seed draws across arms.
    # For each draw the bootstrap count of a seed weights all policies equally.
    m = np.concatenate([matrix[a] for a in ARMS], axis=1)
    rng = np.random.default_rng(RNG_SEED)
    means = np.empty((BOOTSTRAPS, m.shape[1]))
    for i in range(0, BOOTSTRAPS, 256):
        slab = means[i : i + 256]
        ids = rng.integers(len(full), size=(len(slab), len(full)))
        counts = np.asarray([np.bincount(x, minlength=len(full)) for x in ids])
        slab[:] = counts @ m / len(full)
    boot = dict(zip(ARMS, np.split(means, len(ARMS), axis=1), strict=True))
    for family, pairs in [("primary", PRIMARY), ("secondary", SECONDARY)]:
        results = {}
        for a, b in pairs:
            key = f"{a}-{b}"
            t = results[key] = difference(full, a, b)
            t["p"] = mcnemar(t["gained"], t["lost"])
            ci = np.quantile(boot[a] - boot[b], [0.025, 0.975], axis=0)
            t["ci95"] = dict(zip(METRICS, ci.T.tolist(), strict=True))
            t["mean_change"] = dict(
                zip(METRICS, (matrix[a] - matrix[b]).mean(0).tolist(), strict=True)
            )
            t["pairwise"] = interval([r for r in rows if r[a] and r[b]], a, b)
            t["missing_bounds"] = win_bounds(rows, [(a, b)])
            t["halves"] = [difference(rs, a, b) for rs in halves]
            t["blocks"] = [difference(complete(rs), a, b) for rs in sets]
            t["omitted"] = [
                difference(complete(rows[:i] + rows[i + block :]), a, b)
                for i in range(0, len(rows), block)
            ]
            t["positive_blocks"] = sum(
                z["delta"] is not None and z["delta"] > 0 for z in t["blocks"]
            )
        for key, adj in holm({k: v["p"] for k, v in results.items()}).items():
            t = results[key]
            t["holm_p"] = adj
            checks = [t, t["pairwise"], *t["halves"], *t["omitted"]]
            t["stable_gain"] = adj < 0.05 and all(
                z["delta"] is not None and z["delta"] > 0 for z in checks
            )
            t["positive_under_all_missing_assignments"] = t["missing_bounds"][0] > 0
        summary[family] = results
    return summary


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def flat(row):
    record = {"seed": row["seed"], "complete": int(not row["errors"])}
    for key in ARMS:
        r = row[key]
        record[key + "_error"] = row["errors"].get(key, "")
        for name in ("won", "act", "floor", "steps"):
            record[f"{key}_{name}"] = int(r[name]) if r else ""
        for name in ("plans", "used"):
            record[f"{key}_{name}"] = len(r[name]) if r else ""
        record[key + "_early_uses"] = metrics(r)[3] if r else ""
    return record


def report(data, out):
    m, rows = read(data)
    stats = {"manifest": m, **assess(rows)}
    out.mkdir(exist_ok=True, parents=True)
    if any(
        (out / name).exists()
        for name in ("summary.json", "paired.csv", "blocks.csv", "runs")
    ):
        raise FileExistsError("Choose an unused report directory")
    (out / "runs").mkdir()
    write_csv(out / "paired.csv", [flat(r) for r in rows])
    write_csv(
        out / "blocks.csv",
        [
            {
                "first": b["first"],
                "last": b["last"],
                "complete": b["complete"],
                **{a + "_wins": v for a, v in b["wins"].items()},
                **{
                    k + "_delta": p["blocks"][i]["delta"]
                    for k, p in stats["primary"].items()
                },
            }
            for i, b in enumerate(stats["blocks"])
        ],
    )
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    manifest = out / "runs/manifest.json"
    manifest.write_bytes((data / "manifest.json").read_bytes())
    checksums = {manifest.name: sha(manifest)}
    for i in range(0, len(rows), BLOCK):
        group = rows[i : i + BLOCK]
        path = out / "runs" / f"{group[0]['seed']}-{group[-1]['seed']}.zip"
        with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=9) as z:
            for row in group:
                name = row["seed"] + ".json"
                z.write(data / name, name)
        checksums[path.name] = sha(path)
    (out / "runs/SHA256SUMS").write_text(
        "".join(f"{v}  {k}\n" for k, v in checksums.items())
    )
    return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = report(args.data, args.out)
    for k, v in result["arms"].items():
        print(k, v["wins"], v["n"], v["win_rate"])
    for k, v in result["primary"].items():
        print(k, v["delta"], v["ci95"]["win_rate"], v["holm_p"], v["stable_gain"])
