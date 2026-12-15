"""Paired opening regret benchmark. All budgets use prefixes of identical rollout draws."""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from potion_eval_v3 import ValueModel, means, regrets, score_draws
from potion_collect_v3 import ROOT, FAIRY, masks
from sts2rl.potion_v3_value import utility

BUDGETS = (2, 4, 8)
SOURCE = ROOT / "experiments/potion_value_v3"
METRICS = ("regret_rmse", "regret_mae", "delta_rmse", "hold_rmse", "chosen_loss", "optimal",
           "slot_agreement", "slot_regret_rmse", "predicted_se")


def losses(pred, reference, active):
    """Single-case metrics. Compare both directions on every one-bit edge.
    Every candidate and every edge is normalized inside the original case.
    """
    q, ref = means(pred), means(reference)
    if q.keys() != ref.keys() or not active:
        raise ValueError("Mask mismatch or no active slots")
    choice = regrets(q, active, pred)
    best = max(ref.values())
    realized = {k: best - v for k, v in ref.items()}
    errors = np.array([choice["regret"][m] - realized[m] for m in ref])
    edges = [(m, m[:i] + "1" + m[i+1:]) for m in q for i in active if m[i] == "0"]
    d = np.array([q[b] - q[a] for a, b in edges])
    target = np.array([ref[b] - ref[a] for a, b in edges])
    # Avoid counting reference ties as a successful directional prediction.
    distinct = abs(target) > 1e-10
    agreement = ((d > 0) == (target > 0))[distinct]
    zero = "0" * len(choice["plan"])
    pos, neg = np.maximum(d, 0) - np.maximum(target, 0), np.minimum(d, 0) - np.minimum(target, 0)
    return dict(plan=choice["plan"], mask_count=len(q), edge_count=len(edges),
                regret_rmse=float(np.mean(errors**2)), regret_mae=float(np.mean(abs(errors))),
                delta_rmse=float(np.mean((d-target)**2)),
                slot_regret_rmse=float(np.mean(pos**2 + neg**2) / 2),
                slot_agreement=float(agreement.mean()) if len(agreement) else None,
                hold_rmse=(choice["regret"][zero]-realized[zero])**2,
                hold_regret=choice["regret"][zero], ref_hold=realized[zero],
                chosen_loss=realized[choice["plan"]], optimal=int(realized[choice["plan"]] < 1e-10),
                predicted_se=float(np.mean([r["paired_se"] for r in choice["slots"].values()])))


def evaluate(row, model):
    c = row["case"]
    active = [i for i, p in enumerate(c["potions"]) if p and p != FAIRY]
    samples = row["samples"]
    ref = row["reference"]
    if len(samples) != 8 or len(ref) != 4 or row["reference_phase"] != 1000 + int(c["seed"][2:]):
        raise ValueError("Wrong budget or random stream")
    keys = set(masks(active, c["capacity"]))
    if any(set(d) != keys for d in samples) or any(set(r["arms"]) != keys for r in ref):
        raise ValueError("Incomplete comparison")
    public = {k: c[k] for k in ("act", "room", "second", "odds", "variant", "capacity")}
    scores = score_draws(samples, public, model)
    # Only first-fight predictions are made above. No offer or reference labels enter them.
    target = [{m: utility(a["last"]) for m, a in r["arms"].items()} for r in ref]
    return {n: losses(scores[:n], target, active) for n in BUDGETS}


def reduce(values, indices, name):
    x = values[indices]
    count = np.sum(np.isfinite(x), axis=-1)
    avg = np.nansum(x, axis=-1) / np.where(count > 0, count, np.nan)
    return np.sqrt(avg) if name.endswith("_rmse") else avg


def summary(cases):
    """Resample complete paired roots within act/room. Never bootstrap individual masks."""
    groups = {}
    for i, (c, _) in enumerate(cases):
        groups.setdefault((c["act"], c["room"]), []).append(i)
    rng = np.random.default_rng(3127)
    draws = np.hstack([rng.choice(idx, (10000, len(idx)), replace=True) for idx in groups.values()])
    report = {n: {} for n in BUDGETS}
    delta = {}
    for key in METRICS:
        bootstrap = {}
        for n in BUDGETS:
            v = np.array([row[n][key] for _, row in cases], dtype=float)
            if not np.isfinite(v).any():
                raise ValueError(f"No usable values: {key}")
            report[n][key] = float(reduce(v, np.arange(len(v)), key))
            bootstrap[n] = reduce(v, draws, key)
        ci = np.nanquantile(bootstrap[8]-bootstrap[2], [.025, .975])
        delta[key] = dict(change=report[8][key]-report[2][key], ci95=ci.tolist())
    return dict(budgets=report, paired_8_minus_2=delta)


def report(path, model_path, out):
    cfg = json.loads(model_path.read_text())
    model = ValueModel(cfg)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    seen = set()
    for row in rows:
        seed = row["case"]["seed"]
        if not seed.startswith("RG") or seed in seen:
            raise ValueError("Need unique benchmark seeds outside the V3 data")
        seen.add(seed)
    cases = [(row["case"], evaluate(row, model)) for row in rows]
    stats = summary(cases)
    stats.update(n=len(cases), model_sha=sha256(model_path.read_bytes()).hexdigest(),
                 data_sha=sha256(path.read_bytes()).hexdigest(),
                 masks=sum(x[2]["mask_count"] for _, x in cases),
                 edges=sum(x[2]["edge_count"] for _, x in cases),
                 with_direction=sum(x[2]["slot_agreement"] is not None for _, x in cases),
                 changed=sum(x[2]["plan"] != x[8]["plan"] for _, x in cases),
                 better=sum(x[2]["chosen_loss"] > x[8]["chosen_loss"] for _, x in cases),
                 worse=sum(x[2]["chosen_loss"] < x[8]["chosen_loss"] for _, x in cases),
                 retries=sum(len(row["rejected"]) for row in rows),
                 ref_retries=sum(len(row["rejected_reference"]) for row in rows))
    scores = []
    for c, results in cases:
        record = {k: c[k] for k in ("seed", "act", "room", "capacity")}
        record.update(masks=results[2]["mask_count"], ref_hold=results[2]["ref_hold"])
        for n, result in results.items():
            for key in ("plan", "hold_regret", "regret_rmse", "delta_rmse", "chosen_loss", "slot_agreement"):
                v = result[key]
                record[f"{key}_{n}"] = v**.5 if key.endswith("_rmse") else v
        scores.append(record)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.json").open("x", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
    with (out / "paired.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scores[0], lineterminator="\n")
        w.writeheader()
        w.writerows(scores)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, default=SOURCE / "model/model.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(report(a.data, a.model, a.out), indent=2))
