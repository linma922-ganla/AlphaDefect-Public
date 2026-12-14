"""Collect controlled U/D/B pairs. Test uses separate draws for the gate and actual outcomes."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import asdict
from pathlib import Path

from potion_dataset import PATHS, SimClient, write_rows
from potion_fit import sha
from potion_scenes import Agent, cases

BASE = "f51545673c578e0d2970a3cf1fd5cb47fd894bc4bbbdcfe962c2b472828ac44e"


def collect(agent, c, worlds):
    o, point = agent.point(c)
    if o.done:
        end = agent.finish(o)
        actual = dict.fromkeys("UDB", end)
        probes = []
    else:
        probes = [agent.arms(o, point, w) for w in range(worlds)]
        actual = agent.arms(o, point)
    offer = c.reward(agent.sim)
    offer.pop("pool")
    return {"case": asdict(c), "point": point, "actual": actual, "probes": probes, "reward": offer}


def worker(job):
    ckpt, folder, items, idx, worlds = job
    with SimClient(**PATHS) as sim:
        agent = Agent(sim, ckpt)
        if idx == 0:
            pool = items[0].reward(sim, True)["pool"]
            (folder / "pool.json").write_text(json.dumps(pool, indent=2) + "\n")
        start = time.monotonic()
        for i, c in enumerate(items, 1):
            path = folder / (c.seed + ".json")
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["case"] != json.loads(json.dumps(asdict(c))):
                    raise ValueError(f"Stale case {c.seed}, use a new output directory")
                if len(saved["probes"]) == worlds or "use" not in saved["point"]:
                    continue
            try:
                row = collect(agent, c, worlds)
            except Exception:
                print("error during", c, flush=True)
                raise
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False))
            tmp.replace(path)
            if i % 12 == 0 or i == len(items):
                print(
                    folder.name,
                    idx,
                    i,
                    len(items),
                    agent.ev.n_rows,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--split", choices=["train", "valid", "test", "pilot"], required=True)
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--worlds", type=int, default=0)
    a = p.parse_args()
    if (
        sha(a.ckpt) != BASE
        or a.repeats <= 0
        or a.workers < 1
        or a.worlds < 0
        or (a.split in ("train", "valid") and a.worlds != 0)
        or (a.split == "test" and a.worlds != 2)
    ):
        raise ValueError("verify checkpoint, repeats and worlds")
    folder = a.out / "raw" / a.split
    folder.mkdir(exist_ok=True, parents=True)
    items = list(cases(a.split, a.repeats))
    jobs = [(a.ckpt, folder, items[i :: a.workers], i, a.worlds) for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        pool.map(worker, jobs)
    rows = [json.loads((folder / (c.seed + ".json")).read_text()) for c in items]
    pool = (folder / "pool.json").read_bytes()
    shared_pool = a.out / "pool.json"
    if shared_pool.exists() and shared_pool.read_bytes() != pool:
        raise ValueError("Different potion pools across splits")
    shared_pool.write_bytes(pool)
    write_rows(a.out / (a.split + ".jsonl.gz"), rows)
    print(a.split, len(rows), "eligible", sum("use" in r["point"] for r in rows))


if __name__ == "__main__":
    main()
