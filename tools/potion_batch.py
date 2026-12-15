"""Run all three frozen A10 policies per seed, sharing only PPO inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from pathlib import Path

from potion_run_v4 import Agent, BASE, RunEnv, RunValue, Search, UnresolvedRun, play, sha
from sts2env.env import EngineError, RUST_BIN


class CachedAgent(Agent):
    def raw(self, o):
        # Counters 12..14 (process wins, steps, unknown keys) are not network
        # inputs. Normalize a copy for cache reuse across replay and live frames.
        frame = copy(o)
        frame.header = o.header.copy()
        frame.header[12:15] = 0
        return super().raw(frame)


def init(args):
    global config, models, agent
    config = args
    models = {"ppo": None, "v4": RunValue.load(args.v4), "paired": RunValue.load(args.paired)}
    agent = CachedAgent(None, args.ckpt)


def run(seed):
    agent.cache.clear()
    row = dict(seed=seed, worlds=config.worlds, errors={})
    for key, model in models.items():
        # Separate processes also isolate any engine failure to a single arm.
        try:
            with RunEnv(engine="rust") as env, RunEnv(engine="rust") as sim:
                agent.sim = env
                search = None if model is None else Search(agent, sim, model, config.worlds)
                row[key] = play(agent, env, seed, search)
        except (UnresolvedRun, EngineError) as exc:
            row[key] = None
            row["errors"][key] = str(exc)
    with (config.out / f"{seed}.json").open("x", encoding="utf-8") as f:
        json.dump(row, f, allow_nan=False, separators=(",", ":"))
    print(seed, *(int(row[k]["won"]) if row[k] else "-" for k in models), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ckpt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--runs", type=int, default=128)
    cli.add_argument("--offset", type=int, default=16)
    cli.add_argument("--worlds", type=int, default=2)
    cli.add_argument("--v4", type=Path, default=Path("experiments/potion_v4/fit/model.json"))
    cli.add_argument("--paired", type=Path, default=Path("experiments/potion_cf/fit/model.json"))
    args = cli.parse_args()
    if min(args.runs, args.worlds, args.workers) < 1 or args.offset < 0 or sha(args.ckpt) != BASE:
        cli.error("Check seed range, compute budget and PPO hash")
    seeds = [f"V4E{i:06d}" for i in range(args.offset, args.offset + args.runs)]
    for path in (args.v4, args.paired):
        if set(seeds).intersection(json.loads(path.read_text())["train_seeds"]):
            cli.error(f"Overlap with training data for {path}")
    with RunEnv(engine="rust") as engine:
        from potion_scenes import Catalog
        if "\n".join(engine.vocab()).rstrip("\n") != "\n".join(Catalog("v0.111.0").vocab).rstrip("\n"):
            cli.error("Engine / PPO vocabulary mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(offset=args.offset, runs=args.runs, worlds=args.worlds, workers=args.workers,
                    hashes=dict(ppo=BASE, v4=sha(args.v4), paired=sha(args.paired), engine=sha(RUST_BIN)))
    with (args.out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        list(pool.map(run, seeds))
