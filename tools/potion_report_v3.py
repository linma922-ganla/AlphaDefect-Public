"""Audit published masks, both regret directions and test pairing. No simulator required."""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from potion_fit_v3 import read_rows, FAIRY
from sts2rl.potion_v3_value import utility


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_trace(case, arm, trace):
    seed = case["seed"]
    slots = {i: name for i, name in enumerate(case["potions"]) if name and name != FAIRY}
    capacity = case["capacity"]
    actions = arm["first"]["actions"]
    check(len(actions) == arm["first"]["used"], seed)
    check(len(set(a[0] for a in actions)) == len(actions), seed)
    for i, name, step, _ in actions:
        check(slots.get(i) == name, seed)
        plan = max((p for p in trace["plans"] if p["step"] <= step), key=lambda p: p["step"])
        check(plan["plan"][i] == "1", f"Unauthorized use in {seed}")
    for p in trace["plans"]:
        q, chosen = p["q"], p["plan"]
        remaining = slots.keys() - {i for i, _, s, _ in actions if s < p["step"]}
        check(len(q) == 2 ** len(remaining), f"Missing plans in {seed}")
        check(set(map(int, p["slots"])) == remaining, seed)
        check(chosen == min(q, key=lambda m: (-q[m], m.count("1"), m)), seed)
        for mask, value in q.items():
            check(len(mask) == capacity and set(mask) <= {"0", "1"}, seed)
            check(all(i in remaining for i, b in enumerate(mask) if b == "1"), seed)
            check(math.isclose(p["regret"][mask], q[chosen] - value), seed)
        for i in remaining:
            for action, bit in [("hold", "0"), ("use", "1")]:
                mask = chosen[:i] + bit + chosen[i + 1:]
                check(math.isclose(p["slots"][str(i)][action], q[chosen] - q[mask]), seed)
    for t in trace["timings"]:
        best = t["q"][str(t["action"])]
        check(best == max(t["q"].values()), seed)
        for j, v in t["q"].items():
            check(math.isclose(t["regret"][j], best - v), seed)
        if t["action"] != t["wait"]:
            check(best > t["q"][str(t["wait"])], seed)
            check(any(j == t["action"] and [i, slots[i], t["step"], target] in actions
                      for i, j, target in t["targets"]), seed)


def audit(folder):
    seen = set()
    model = json.loads((folder / "model/model.json").read_text())
    for split in ("train", "valid"):
        file = folder / (split + ".jsonl.gz")
        check(sha256(file.read_bytes()).hexdigest() == model[split + "_sha"], split)
        records = read_rows(file, seen)
        print(split, len(records), "arms", sum(len(r["arms"]) for r in records))
    summary = json.loads((folder / "summary.json").read_text())
    check(sha256((folder / "model/model.json").read_bytes()).hexdigest() == summary["model_sha"], "model")
    with gzip.open(folder / "test.jsonl.gz", "rt", encoding="utf-8") as f:
        test = [json.loads(line) for line in f]
    table = []
    for row in test:
        c, arms, traces = row["case"], row["arms"], row["traces"]
        seed = c["seed"]
        check(seed not in seen and seed.startswith("V3E"), seed)
        seen.add(seed)
        check(row["worlds"] == summary["worlds"] and row["replans"] == summary["replans"], seed)
        check(arms["hold"]["first"]["used"] == 0, seed)
        check(traces["dynamic"]["plans"][0] == traces["timed"]["plans"][0], seed)
        for mode, trace in traces.items():
            audit_trace(c, arms[mode], trace)
        plans = traces["dynamic"]["plans"]
        timing = traces["dynamic"]["timings"]
        zero = "0" * c["capacity"]
        out = dict(seed=seed, act=c["act"], room=c["room"], second=c["second"],
                   capacity=c["capacity"], belt=c["belt"], bottles="|".join(p or "-" for p in c["potions"]),
                   initial_mask=plans[0]["plan"], hold_regret=plans[0]["regret"][zero],
                   plans=len(plans), timing_windows=len(timing),
                   waits=sum(t["wait"] == t["action"] for t in timing),
                   resampled=sum(len(p["retries"]) for p in plans + timing))
        for name, arm in arms.items():
            first, last = arm["first"], arm["last"]
            for end in [first, last]:
                check(end["won"] == (end["hp"] > 0) and len(end["inv"]) <= c["capacity"], seed)
            out.update({name + "_used": first["used"], name + "_survived": int(last["won"]),
                        name + "_hp": last["hp"]})
        out["delta_utility"] = utility(arms["dynamic"]["last"]) - utility(arms["ppo"]["last"])
        table.append(out)
    for name, stats in summary["overall"].items():
        check(len(table) == stats["n"], name)
        for key in ("used", "survived", "hp"):
            check(sum(item[name + "_" + key] for item in table) == stats[key], name)
    print("test", len(table), "unique across all splits", len(seen))
    print({key: sum(item[key] for item in table) for key in
           ("plans", "timing_windows", "waits", "resampled", "belt")})
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--csv", type=Path)
    args = cli.parse_args()
    table = audit(args.run)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
