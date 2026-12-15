"""Small frozen-policy diagnostics. No policy training, no access to hidden future features."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from replay import VERSIONS, save  # isort: skip
from sts2rl.value_probe import moments, stats  # isort: skip

MODELS = ("context", "slots", "identity")
TARGETS = ("refill3", "get3", "win")
ROOMS = ("monster", "elite", "boss", "shop")
TRAIN_VERSION = 130051


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def splits(records):
    routine = []
    for v in VERSIONS:
        rows = read(records / f"evaluations/v{v}/summary/runs.csv")
        routine.append({r["seed"] for r in rows if r["routine_eval_seed"] == "yes"})
    if len(routine[0]) != 384 or routine[0] != routine[1]:
        raise ValueError("routine lists changed")
    rest = sorted(
        ({r["seed"] for r in rows} - routine[0]),
        key=lambda s: hashlib.sha256(("p3|" + s).encode()).digest(),
    )
    return {
        s: ("test" if s in rest[:300] else "val" if s in rest[300:416] else "train")
        for s in sorted({r["seed"] for r in rows})
    }


def features(r, kind, vocab):
    # Snapshot at first legal opportunity only. Never use action, future menu, seed or outcome.
    hp = float(r["hp"]) / float(r["max_hp"])
    act = int(r["act"])
    floor = int(r["floor"])
    x = [
        1.0,
        hp,
        (hp - 0.5) ** 2,
        float(r["max_hp"]) / 100,
        float(r["gold"]) / 200,
        float(r["deck"]) / 30,
        float(r["relics"]) / 10,
        float(r["prev3"]),
        float(r["seen3"]),
    ]
    x += [float(r["room"] == room and act == i) for i in (1, 2, 3) for room in ROOMS]
    x += [float(floor == i) for i in range(1, 51)]
    if kind != "context":
        x += [float(r["held"]), float(r["full"])]
    if kind == "identity":
        ids = r["ids"].split()
        x += [ids.count(i) for i in vocab]
    return x


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def fit(x, y, lam):
    # Ridge logistic regression, leave intercept unpenalized.
    b = np.zeros(x.shape[1])
    reg = np.eye(len(b)) * lam
    reg[0, 0] = 0
    for _ in range(60):
        p = sigmoid(x @ b)
        step = np.linalg.solve(
            x.T @ ((p * (1 - p))[:, None] * x) + reg, x.T @ (p - y) + reg @ b
        )
        b -= step
        if np.max(np.abs(step)) < 1e-8:
            return b
    raise RuntimeError("fit did not converge")


def interval(seed, delta, reps=5000):
    _, j = np.unique(seed, return_inverse=True)
    count = np.bincount(j)
    totals = np.bincount(j, weights=delta)
    rng = np.random.default_rng(20261215)
    idx = rng.integers(len(count), size=(reps, len(count)))
    return np.quantile(totals[idx].sum(1) / count[idx].sum(1), [0.025, 0.975]).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    fold = splits(args.records)
    out = args.out
    rows = [
        r for v in VERSIONS for r in read(out / f"points_{v}.csv") if r["room"] in ROOMS
    ]
    v = np.array([int(r["version"]) for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    group = np.array([fold[s] for s in seeds])
    tr = (v == TRAIN_VERSION) & (group == "train")
    va = (v == TRAIN_VERSION) & (group == "val")
    vocab = sorted({i for r, m in zip(rows, tr) if m for i in r["ids"].split()})
    weights = {"train_version": TRAIN_VERSION, "vocab": vocab, "models": {}}
    result = []
    xs = {k: np.array([features(r, k, vocab) for r in rows], float) for k in MODELS}
    for target in TARGETS:
        y = np.array([int(r[target]) for r in rows])
        pred = {}
        for kind, x in xs.items():
            options = []
            for lam in (0.3, 3.0, 30.0, 300.0):
                b = fit(x[tr], y[tr], lam)
                options.append(
                    (float(np.mean((sigmoid(x[va] @ b) - y[va]) ** 2)), lam, b)
                )
            val, lam, b = min(options, key=lambda z: z[0])
            pred[kind] = sigmoid(x @ b)
            weights["models"][target + "_" + kind] = dict(ridge=lam, coef=b.tolist())
            for version in VERSIONS:
                mask = (v == version) & (group == "test")
                p, t = pred[kind][mask], y[mask]
                m = stats(moments(p, t))
                delta = (p - t) ** 2 - (pred["context"][mask] - t) ** 2
                lo, hi = interval(seeds[mask], delta)
                result.append(
                    dict(
                        version=version,
                        target=target,
                        features=kind,
                        n=m["n"],
                        seeds=len(set(seeds[mask])),
                        ridge=lam,
                        rate=m["mean_target"],
                        pred=m["mean_value"],
                        brier=m["mse"],
                        ev=m["ev"],
                        vs_context=delta.mean(),
                        lo=lo,
                        hi=hi,
                    )
                )
    summary = []
    for row in result:
        summary.append(
            {
                k: (round(float(val), 7) if isinstance(val, float) else val)
                for k, val in row.items()
            }
        )
    save(out / "scores.csv", summary)
    save(out / "splits.csv", [dict(seed=s, split=fold[s]) for s in sorted(fold)])
    (out / "probe.json").write_text(json.dumps(weights, indent=1) + "\n")
    print(
        "v130051 train / val / test",
        tr.sum(),
        va.sum(),
        ((v == TRAIN_VERSION) & (group == "test")).sum(),
    )


if __name__ == "__main__":
    main()
