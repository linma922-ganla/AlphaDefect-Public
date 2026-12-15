"""Summarize matched A10 runs. The unit of inference is a seed, never a search."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np


ARMS = ("ppo", "v4", "paired")
PAIRS = (("paired", "ppo"), ("paired", "v4"), ("v4", "ppo"))
METRICS = ("win_rate", "mean_uses", "mean_floor")
BOOTSTRAPS = 20_000
RNG_SEED = 20261215


def decision(plan, worlds):
    choice = plan["choice"]
    if "fallback" in plan:
        if choice != "ppo" or not plan["fallback"]:
            raise ValueError("Invalid fallback")
        return "fallback"
    if plan["worlds"] != worlds:
        raise ValueError("Search budget mismatch")
    q, regret = plan["q"], plan["regret"]
    best = max(q.values())
    if ("ppo" not in q or q.get(choice) != best or q.keys() != regret.keys()
            or any(not 0 <= v <= 1 or not math.isclose(best - v, regret[k], abs_tol=1e-10)
                   for k, v in q.items())):
        raise ValueError("Invalid action score or regret")
    if choice == "ppo":
        return "ppo"
    if choice.startswith("now:") and choice[4:].isdigit():
        return "now"
    if choice and set(choice) <= {"0", "1"}:
        return "protect"
    raise ValueError(f"Unknown choice {choice}")


def validate(row, seed, worlds):
    if row["seed"] != seed or row["worlds"] != worlds:
        raise ValueError("Seed or budget mismatch")
    errors = row["errors"]
    if not isinstance(errors, dict) or set(errors) != {k for k in ARMS if row[k] is None}:
        raise ValueError("Every incomplete arm must have exactly one error record")
    for k in ARMS:
        r = row[k]
        if r is None:
            if not errors[k]:
                raise ValueError(f"Missing reason for {k}")
            continue
        if (r.get("seed", seed) != seed or r["done"] is not True or type(r["won"]) is not bool
                or r.get("stuck") or not isinstance(r["used"], list)
                or not isinstance(r["plans"], list) or (k == "ppo" and r["plans"])
                or any(type(r[m]) is not int or r[m] < 0 for m in ("steps", "act", "floor"))):
            raise ValueError(f"Invalid completed arm {k}")
        for plan in r["plans"]:
            decision(plan, worlds)


def load_rows(folder, offset, runs, worlds):
    if offset < 0 or runs < 1 or worlds < 1:
        raise ValueError("Invalid offset, run count or world count")
    expected = [f"V4E{i:06d}" for i in range(offset, offset + runs)]
    names = {p.stem for p in folder.glob("V4E*.json")}
    if names != set(expected):
        raise ValueError(f"Missing seeds {sorted(set(expected) - names)}, "
                         f"unexpected seeds {sorted(names - set(expected))}")
    rows = []
    for seed in expected:
        try:
            row = json.loads((folder / f"{seed}.json").read_text(encoding="utf-8"))
            validate(row, seed, worlds)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{seed}: {exc}") from exc
        rows.append(row)
    return rows


def describe(rows, arm):
    n = len(rows)
    wins = sum(r[arm]["won"] for r in rows)
    uses = sum(len(r[arm]["used"]) for r in rows)
    choices, reasons = Counter(), Counter()
    for r in rows:
        for plan in r[arm]["plans"]:
            choices[decision(plan, r["worlds"])] += 1
            if "fallback" in plan:
                reasons[plan["fallback"]] += 1
    return dict(n=n, wins=wins, win_rate=wins / n if n else None,
                uses=uses, mean_uses=uses / n if n else None,
                mean_floor=sum(r[arm]["floor"] for r in rows) / n if n else None,
                plans=choices.total(), decisions=dict(choices), fallback_reasons=dict(reasons))


def mcnemar(gained, lost):
    """Exact two-sided conditional binomial test on the discordant seeds."""
    n = gained + lost
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1., 2 * tail / (1 << n))


def compare(rows, left, right):
    if not rows:
        return {"n": 0}
    diffs = np.asarray([(r[left]["won"] - r[right]["won"],
                         len(r[left]["used"]) - len(r[right]["used"]),
                         r[left]["floor"] - r[right]["floor"]) for r in rows])
    n = len(rows)
    gained, lost = (int((diffs[:, 0] == sign).sum()) for sign in (1, -1))
    both_won = sum(r[left]["won"] and r[right]["won"] for r in rows)
    # Reuse each sampled seed index across arms and outcomes. Keep memory bounded.
    rng = np.random.default_rng(RNG_SEED)
    samples = np.empty((BOOTSTRAPS, len(METRICS)))
    for start in range(0, BOOTSTRAPS, 512):
        block = samples[start:start + 512]
        ids = rng.integers(n, size=(len(block), n))
        block[:] = diffs[ids].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return dict(n=n, gained=gained, lost=lost, both_won=both_won,
                both_lost=n-gained-lost-both_won, mcnemar_p=mcnemar(gained, lost),
                delta=dict(zip(METRICS, diffs.mean(axis=0).tolist())),
                ci95=dict(zip(METRICS, bounds.T.tolist())))


def summarize(rows):
    complete = [r for r in rows if not r["errors"]]
    valid = {k: [r for r in rows if r[k] is not None] for k in ARMS}
    primary, available = {}, {}
    for left, right in PAIRS:
        key = f"{left}_vs_{right}"
        primary[key] = compare(complete, left, right)
        matches = [r for r in valid[left] if r[right] is not None]
        available[key] = dict(arms={k: describe(matches, k) for k in (left, right)},
                              comparison=compare(matches, left, right))
    return dict(requested=len(rows), worlds=rows[0]["worlds"],
                seed_range=[rows[0]["seed"], rows[-1]["seed"]],
                methods=dict(delta="left minus right, win_rate in fractions",
                             ci95="paired seed percentile bootstrap, unadjusted",
                             resamples=BOOTSTRAPS, rng_seed=RNG_SEED,
                             mcnemar_p="two-sided exact, unadjusted"),
                complete=len(complete), excluded={r["seed"]: r["errors"] for r in rows if r["errors"]},
                valid={k: len(v) for k, v in valid.items()},
                invalid={k: len(rows) - len(v) for k, v in valid.items()},
                arms={k: describe(complete, k) for k in ARMS}, comparisons=primary,
                pairwise_available=available)


def flat(row):
    out = dict(seed=row["seed"], worlds=row["worlds"], complete=int(not row["errors"]))
    for k in ARMS:
        r = row[k]
        counts = Counter(decision(p, row["worlds"]) for p in r["plans"]) if r else Counter()
        out[k+"_error"] = row["errors"].get(k, "")
        for name in ("won", "floor", "act", "steps"):
            out[f"{k}_{name}"] = int(r[name]) if r else None
        for name in ("used", "plans"):
            out[f"{k}_{name}"] = len(r[name]) if r else None
        for name in ("now", "protect", "ppo", "fallback"):
            out[f"{k}_choice_{name}"] = counts[name] if r else None
    return out


def write_report(rows, out):
    report = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    summary, detail = out / "summary.json", out / "paired.csv"
    if summary.exists() or detail.exists():
        raise FileExistsError(f"Use a new report path: {out}")
    with summary.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False, ensure_ascii=False)
    with detail.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat(rows[0])))
        writer.writeheader()
        writer.writerows(map(flat, rows))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--runs", type=int, required=True)
    cli.add_argument("--offset", type=int, default=16)
    cli.add_argument("--worlds", type=int, default=2)
    args = cli.parse_args()
    data = load_rows(args.data, args.offset, args.runs, args.worlds)
    result = write_report(data, args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "pairwise_available"}, indent=2))
