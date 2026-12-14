"""Score independent probe arms, then settle rewards and play a second combat with frozen PPO."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import asdict
from pathlib import Path

from potion_collect_v2 import BASE
from potion_dataset import PATHS, SimClient, read_rows, write_rows
from potion_fit import sha
from potion_fit_v2 import validate
from potion_scenes import Agent, Case, start
from sts2rl.potion_dynamic import FAIRY, MODES, InventoryModel, entry_hp, next_room


def continue_case(c, first, offer, model):
    """Actual offer is revealed only after the first decision. No carry credit at terminal."""
    nxt = next_room(c["act"], c["room"], c["second"])
    if not first["won"] or nxt is None:
        return None, "none"
    hp = entry_hp(c["act"], c["room"], first["hp"])
    inv, event = model.refill(nxt, hp, first["inv"], offer["offer"], FAIRY in first["inv"])
    # Preserve the A10 boss pair. Other continuation fixtures use independent encounters.
    seed = c["seed"] if nxt[2] else "N" + c["seed"]
    return Case(seed, *nxt, hp, tuple(inv), offer["odds"], c["index"], c["variant"]), event


def policy_rows(row, model):
    c = row["case"]
    chosen = {mode: model.decide(c, row["point"], row["probes"], mode) for mode in MODES}
    # Only after choosing all actions are actual trajectories indexed.
    decisions = {}
    for mode, (arm, scores) in chosen.items():
        first = row["actual"][arm]
        follow, event = continue_case(c, first, row["reward"], model)
        decisions[mode] = {
            "arm": arm,
            "scores": scores,
            "event": event,
            "follow": asdict(follow) if follow else None,
        }
    return decisions


def evaluate(agent, model, row):
    c = row["case"]
    chosen = policy_rows(row, model)
    endings = {}
    for d in chosen.values():
        first = row["actual"][d["arm"]]
        if not d["follow"]:
            d["last"] = first
        else:
            follow = Case(**d["follow"])
            if follow not in endings:
                o = start(agent.sim, follow)
                if agent.inventory(o) != list(follow.potions):
                    raise ValueError("carryover inventory mismatch")
                endings[follow] = agent.finish(o)
            d["last"] = endings[follow]
    return {"seed": c["seed"], "price": model.price(c), "decisions": chosen}


def worker(job):
    ckpt, config, rows, folder, idx = job
    model = InventoryModel(config)
    start_time = time.monotonic()
    with SimClient(**PATHS) as sim:
        agent = Agent(sim, ckpt)
        for n, r in enumerate(rows, 1):
            path = folder / (r["case"]["seed"] + ".json")
            if path.exists():
                continue
            try:
                result = evaluate(agent, model, r)
            except Exception:
                print("error during", r["case"], flush=True)
                raise
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(path)
            if n % 12 == 0 or n == len(rows):
                print(
                    "continue",
                    idx,
                    n,
                    len(rows),
                    agent.ev.n_rows,
                    round(time.monotonic() - start_time, 1),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    file = args.run / "model/model.json"
    config = json.loads(file.read_text())
    if not sha(args.ckpt) == config["base"] == BASE:
        raise ValueError("wrong checkpoint")
    for s in ("train", "valid"):
        if sha(args.run / (s + ".jsonl.gz")) != config[s + "_sha"]:
            raise ValueError("training manifest mismatch")
    f = args.run / "test.jsonl.gz"
    rows = read_rows(f)
    validate(rows, "test", 2)
    folder = args.run / "raw" / ("continue-" + sha(file)[:12] + "-" + sha(f)[:12])
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(args.ckpt, config, rows[i :: args.workers], folder, i) for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(worker, jobs)
    out = [json.loads((folder / (r["case"]["seed"] + ".json")).read_text()) for r in rows]
    write_rows(args.run / "outcomes.jsonl.gz", out)
    print("continued", len(out))


if __name__ == "__main__":
    main()
