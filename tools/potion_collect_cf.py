"""Collect same-prefix A10 potion interventions with complete run outcomes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from potion_run_v4 import Agent, BASE, RunEnv, UnresolvedRun, check, choose, features, sha
from potion_collect_v3 import options
from potion_search_v4 import boundary, restricted, same_root
from sts2env.protocol import ActionKind as A, DecisionKind as D

LIMIT = 6000


@dataclass
class Point:
    root: object
    step: int
    slot: int
    token: int
    action: int
    native: int
    touched: bool = False
    used: bool = False
    state: list | None = None


def pick(o, agent, step, roll):
    raw = agent.raw(o)
    uses, _ = options(o, raw)
    # Choose a physical slot without depending on the eventual PPO trajectory.
    slot = sorted(uses)[roll % len(uses)]
    j = max(uses[slot], key=raw.__getitem__)
    return Point(o, step, slot, int(o.tok_ints[o.cand_ints[j, 1], 1]), j, int(raw.argmax()))


def touches(p, o, j):
    kind, tok = o.cand_ints[j, :2]
    return (kind in (A.USE_POTION, A.DISCARD_POTION) and
            int(o.tok_feats[tok, 0]) == p.slot and int(o.tok_ints[tok, 1]) == p.token)


def baseline(env, agent, seed):
    # Vary the first eligible floor across seeds. Never sample by eventual outcome.
    draw = hashlib.sha256(seed.encode()).digest()
    thresholds = (2 + draw[0] % 14, 18 + draw[1] % 14, 33 + draw[2] % 13)
    o = env.start(seed)
    check(o)
    points, tape, selected = [], [], set()
    current = None
    while not o.done:
        if len(tape) >= LIMIT:
            raise UnresolvedRun(f"PPO limit on floor {o.floor}")
        j = choose(agent, o)
        if (current is None and o.in_combat and o.decision == D.COMBAT and
                o.act not in selected and o.floor >= thresholds[o.act] and
                (o.cand_ints[:, 0] == A.USE_POTION).any()):
            current = pick(o, agent, len(tape), draw[3+o.act])
            selected.add(o.act)
            points.append(current)
        if current and touches(current, o, j):
            current.touched = True
            current.used |= bool(o.cand_ints[j, 0] == A.USE_POTION)
        tape.append(j)
        after = env.step(j)
        check(after)
        if current and boundary(o, after):
            current.state = None if after.done else features(after)
            current = None
        o = after
    return points, tape, dict(done=True, won=o.victory, floor=o.floor, steps=len(tape))


def branch(env, agent, seed, tape, point, use):
    # Restore the exact same seed AND action prefix. No reseed here: these are
    # supervised rollouts, not online probes. Random streams evolve with play.
    o = env.request(dict(op="reset", mode="run", character="DEFECT", ascension=10,
                         seed=seed, replay=tape[:point.step], route_summary=True))
    if not same_root(point.root, o):
        raise UnresolvedRun("prefix mismatch")
    in_fight, used, state = True, False, None
    held = {point.slot: point.token}
    step = point.step
    while not o.done:
        if step >= LIMIT:
            raise UnresolvedRun(f"branch limit on floor {o.floor}")
        if use and step == point.step:
            j = point.action
        elif not use and in_fight and o.decision == D.COMBAT:
            j = restricted(o, agent.raw(o), held)
        else:
            j = choose(agent, o)
        if in_fight and touches(point, o, j):
            if not use:
                raise RuntimeError("Protected bottle consumed or discarded")
            used |= bool(o.cand_ints[j, 0] == A.USE_POTION)
        after = env.step(j)
        check(after)
        step += 1
        if in_fight and boundary(o, after):
            in_fight = False
            state = None if after.done else features(after)
        o = after
    if used != use or in_fight:
        raise RuntimeError("Intervention or post-combat boundary missing")
    return dict(done=True, won=o.victory, floor=o.floor, steps=step, state=state, used=used)


def collect(env, agent, seed):
    points, tape, end = baseline(env, agent, seed)
    row = dict(seed=seed, cases=[], excluded=[], baseline=end)
    for p in points:
        ppo = dict(**end, state=p.state, used=p.used)
        # If the intervention cannot change a single action, the original
        # completed transcript already gives that branch's exact label.
        same = "use" if p.native == p.action else "hold" if not p.touched else None
        arms = {"ppo": ppo}
        try:
            for mode in ("use", "hold"):
                arms[mode] = ppo if mode == same else branch(env, agent, seed, tape, p, mode == "use")
        except UnresolvedRun as exc:
            row["excluded"].append(dict(step=p.step, reason=str(exc)))
            continue
        row["cases"].append(dict(step=p.step, floor=p.root.floor, slot=p.slot,
                                 potion=agent.vocab[p.token], target=int(p.root.cand_ints[p.action, 2]),
                                 prefix=tape[:p.step], use_action=p.action, native=p.native,
                                 same_as_ppo=same, arms=arms))
    return row


def worker(job):
    args, seeds = job
    with RunEnv(engine=args.engine) as env:
        agent = Agent(env, args.ckpt)
        if "\n".join(env.vocab()).rstrip("\n") != "\n".join(agent.vocab).rstrip("\n"):
            raise ValueError("Engine / PPO vocabulary mismatch")
        for seed in seeds:
            agent.cache.clear()
            try:
                row = collect(env, agent, seed)
            except UnresolvedRun as exc:
                row = dict(seed=seed, cases=[], excluded=[dict(reason=str(exc))])
            with (args.out / f"{seed}.json").open("x", encoding="utf-8") as f:
                json.dump(row, f, allow_nan=False, separators=(",", ":"))
            print(seed, len(row["cases"]), row["excluded"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ckpt", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--engine", choices=("rust", "csharp"), default="rust")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--runs", type=int, required=True)
    cli.add_argument("--offset", type=int, default=0)
    cli.add_argument("--split", choices=("train", "test"), required=True)
    args = cli.parse_args()
    if min(args.workers, args.runs) < 1 or args.offset < 0 or sha(args.ckpt) != BASE:
        cli.error("Check PPO checkpoint, workers and seed range")
    prefix = "CFT" if args.split == "train" else "CFX"
    seeds = [f"{prefix}{i:06d}" for i in range(args.offset, args.offset + args.runs)]
    args.out.mkdir(parents=True, exist_ok=False)
    n = min(args.runs, args.workers)
    jobs = [(args, seeds[i::n]) for i in range(n)]
    if n == 1:
        worker(jobs[0])
    else:
        with ProcessPoolExecutor(n) as pool:
            list(pool.map(worker, jobs))


if __name__ == "__main__":
    main()
