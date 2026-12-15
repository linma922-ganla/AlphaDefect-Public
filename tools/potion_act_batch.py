"""Selected policies, identical seeds, original V4 paired rollouts and frozen PPO."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from potion_act_fit import ARMS, MODELS, OLD, ROOT, ActValue
from potion_batch import CachedAgent
from potion_run_v4 import BASE, RunEnv, RunValue, Search, UnresolvedRun, play, sha
from potion_scenes import Catalog
from potion_search_v4 import select
from sts2env.env import RUST_BIN, EngineError


class Recorder:
    """Keep the post-combat frames in (world, arm) order for identical tapes."""

    def __init__(self):
        self.frames = []

    def score(self, after):
        self.frames.append(after)
        return 0.0


class SharedSearch(Search):
    def __init__(self, agent, sim, model, worlds, cache):
        super().__init__(agent, sim, Recorder(), worlds)
        self.value, self.cache = model, cache

    def probe(self, root, seed, tape, arms):
        # The policy only participates after the probe has reached the combat
        # boundary. Never reuse a result after the action history diverges.
        key = (seed, tuple(tape), tuple(arms), self.worlds)
        if key not in self.cache:
            self.model.frames = []
            result = super().probe(root, seed, tape, arms)
            if "fallback" in result:
                return result
            if len(self.model.frames) != self.worlds * len(arms):
                raise RuntimeError("Incomplete search")
            self.cache[key] = self.model.frames
        frames = iter(self.cache[key])
        draws = [
            {a: self.value.score(next(frames)) for a in arms}
            for _ in range(self.worlds)
        ]
        return dict(worlds=self.worlds, **select(draws))


def init(args):
    global config, models, agent
    config = args
    models = {"ppo": None, "v4": RunValue.load(OLD)}
    for arm, key in MODELS.items():
        models[arm] = ActValue(arm, json.loads((args.fit / f"{key}.json").read_text()))
    agent = CachedAgent(None, args.ckpt)


def run(seed):
    start = time.monotonic()
    agent.cache.clear()
    cache = {}
    row = {"seed": seed, "worlds": config.worlds, "errors": {}}
    for key in config.arms:
        try:
            with RunEnv(engine="rust") as env, RunEnv(engine="rust") as sim:
                agent.sim = env
                search = (
                    None
                    if key == "ppo"
                    else SharedSearch(agent, sim, models[key], config.worlds, cache)
                )
                row[key] = play(agent, env, seed, search)
        except (UnresolvedRun, EngineError) as exc:
            row[key] = None
            row["errors"][key] = str(exc)
    path = config.out / f"{seed}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)
    print(
        seed,
        round(time.monotonic() - start, 1),
        len(cache),
        len(agent.cache),
        list(row["errors"]),
        flush=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ckpt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--runs", type=int, default=64)
    cli.add_argument("--offset", type=int, default=144)
    cli.add_argument("--worlds", type=int, default=2)
    cli.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    cli.add_argument("--fit", type=Path, default=ROOT / "experiments/potion_v42/fit")
    args = cli.parse_args()
    if len(set(args.arms)) != len(args.arms) or not {"ppo", "v4"}.issubset(args.arms):
        cli.error("Select both controls and do not repeat an arm")
    if (
        min(args.runs, args.worlds, args.workers) < 1
        or args.offset < 0
        or sha(args.ckpt) != BASE
    ):
        cli.error("Check seed range, compute budget and PPO hash")
    seeds = [f"V4E{i:06d}" for i in range(args.offset, args.offset + args.runs)]
    paths = {
        "v4": OLD,
        **{k: args.fit / f"{k}.json" for k in sorted(set(MODELS.values()))},
    }
    for path in paths.values():
        if set(seeds).intersection(json.loads(path.read_text())["train_seeds"]):
            cli.error(f"Overlap with training data for {path}")
    with RunEnv(engine="rust") as engine:
        if "\n".join(engine.vocab()).rstrip("\n") != "\n".join(
            Catalog("v0.111.0").vocab
        ).rstrip("\n"):
            cli.error("Engine / PPO vocabulary mismatch")
    manifest = {
        "offset": args.offset,
        "runs": args.runs,
        "worlds": args.worlds,
        "arms": args.arms,
        "hashes": dict(
            ppo=BASE, engine=sha(RUST_BIN), **{k: sha(v) for k, v in paths.items()}
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "manifest.json"
    if path.exists():
        if manifest != json.loads(path.read_text()):
            cli.error("Changed experiment settings, choose a new output directory")
    else:
        if any(args.out.iterdir()):
            cli.error("Missing manifest in nonempty directory")
        path.write_text(json.dumps(manifest, indent=2))
    remaining = [s for s in seeds if not (args.out / (s + ".json")).exists()]
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        list(pool.map(run, remaining))


if __name__ == "__main__":
    main()
