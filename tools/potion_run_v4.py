"""Collect complete A10 runs or compare the same seeds with potion search."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from potion_collect_v3 import Agent, BASE, sha
from sts2env.env import Sts2Env
from potion_search_v4 import Search, boundary
from sts2env.protocol import ActionKind as A, parse
from sts2rl.potion_v4_value import features, RunValue


def decode(frame):
    # The bundled Rust server writes v10 with the v12 binary widths. Preserve
    # its true version and leave unavailable newer features zero padded.
    if struct.unpack_from("<i", frame)[0] != 10:
        return parse(frame)
    o = parse(struct.pack("<i", 12) + frame[4:])
    o.header[0] = 10
    return o


class UnresolvedRun(RuntimeError):
    """No outcome, so this seed cannot be used as a supervised label."""


class RunEnv(Sts2Env):
    def request(self, req):
        self._proc.send(req)
        return decode(self._proc.recv())

    def start(self, seed, tape=(), sample=None):
        req = dict(op="reset", mode="run", character="DEFECT", ascension=10,
                   seed=seed, route_summary=True)
        if sample is not None:
            req.update(replay=list(tape), reseed=sample, sample_rewards=True)
        return self.request(req)

    def step(self, action):
        return self.request(dict(op="step", action=int(action)))


def check(o):
    if o.stuck or (not o.done and not o.num_actions):
        raise UnresolvedRun(f"Unresolved run at floor {o.floor}")


def choose(agent, o):
    return 0 if o.num_actions == 1 else int(agent.raw(o).argmax())


def play(agent, env, seed, search=None, collect=False):
    o = env.start(seed)
    check(o)
    tape, states, used, plans = [], [], [], []
    while not o.done:
        if len(tape) >= 6000:
            raise UnresolvedRun(f"6000 actions at floor {o.floor}, decision {o.decision.name}")
        j = choose(agent, o)
        if search is not None:
            j = search.action(o, seed, tape, j, plans)
        if o.cand_ints[j, 0] == A.USE_POTION:
            tok = o.cand_ints[j, 1]
            used.append([o.floor, len(tape), agent.vocab[o.tok_ints[tok, 1]]])
        tape.append(j)
        after = env.step(j)
        check(after)
        if boundary(o, after):
            if collect and not after.done:
                states.append(features(after))
            if search is not None:
                search.reset()
        o = after
    return dict(seed=seed, won=o.victory, done=True, floor=o.floor, act=o.act+1,
                steps=len(tape), used=used, states=states, plans=plans)


def worker(job):
    args, seeds = job
    model = RunValue.load(args.model) if args.model else None
    with RunEnv(engine=args.engine) as env, RunEnv(engine=args.engine) as sim:
        agent = Agent(env, args.ckpt)
        if "\n".join(env.vocab()).rstrip("\n") != "\n".join(agent.vocab).rstrip("\n"):
            raise ValueError("Engine / PPO vocabulary mismatch")
        for seed in seeds:
            agent.cache.clear()
            try:
                base = play(agent, env, seed, collect=model is None)
                if model is None:
                    row = base
                else:
                    policy = Search(agent, sim, model, args.worlds)
                    run = play(agent, env, seed, policy)
                    row = dict(seed=seed, ppo=base, v4=run, worlds=args.worlds)
                with (args.out / (seed + ".json")).open("x", encoding="utf-8") as f:
                    json.dump(row, f, allow_nan=False)
                print(seed, base["won"], base["floor"], len(base["states"]) if model is None
                      else (run["won"], run["floor"], len(run["plans"])), flush=True)
            except UnresolvedRun as exc:
                with (args.out / (seed + ".invalid")).open("x", encoding="utf-8") as f:
                    f.write(str(exc))
                print(seed, "excluded", str(exc), flush=True)
            except Exception as exc:
                exc.add_note(seed)
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Without this option collect PPO training runs")
    parser.add_argument("--engine", choices=("rust", "csharp"), default="rust")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.runs, args.worlds) < 1 or args.offset < 0 or sha(args.ckpt) != BASE:
        parser.error("Check PPO checkpoint and run budget")
    prefix = "V4E" if args.model else "V4T"
    seeds = [f"{prefix}{i:06d}" for i in range(args.offset, args.offset + args.runs)]
    if args.model and set(seeds).intersection(json.loads(args.model.read_text())["train_seeds"]):
        parser.error("Evaluation and training seeds overlap")
    args.out.mkdir(parents=True, exist_ok=False)
    n = min(args.workers, args.runs)
    jobs = [(args, seeds[i::n]) for i in range(n)]
    if n == 1:
        worker(jobs[0])
    else:
        with ProcessPoolExecutor(n) as pool:
            list(pool.map(worker, jobs))


if __name__ == "__main__":
    main()
