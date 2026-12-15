"""Collect paired per-bottle plans from controlled A10 fights. The PPO stays frozen."""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from potion_collect_v2 import BASE
from potion_dataset import PATHS, SimClient, write_rows
from potion_fit import sha
from potion_scenes import Agent, Case, CELLS, HP, ODDS, POTIONS, same_visible
from sts2env.protocol import ActionKind as A, TokenKind as T, Zone, parse
from sts2rl.potion_dynamic import FAIRY, InventoryModel, entry_hp, next_room

ROOT = Path(__file__).resolve().parents[1]
TIMED = frozenset({"BLOCK_POTION", "FIRE_POTION", "EXPLOSIVE_AMPOULE",
                   "ENERGY_POTION", "SWIFT_POTION"})
LIMIT = 360


class CombatLimit(RuntimeError):
    """Unfinished combat. Only independent search probes may be resampled."""


@dataclass(frozen=True)
class Scenario(Case):
    capacity: int
    belt: bool


def bottles(agent, o):
    return {int(o.tok_feats[k, 0]): agent.vocab[t[1]].split(".", 1)[1]
            for k, t in enumerate(o.tok_ints) if t[0] == T.POTION and t[2] == Zone.ALLY}


def start(agent, c):
    o = parse(agent.sim.call_raw(c.request()))
    if (o.act + 1, o.hp, int(o.tok_feats[0, 11])) != (c.act, c.hp, c.capacity):
        raise ValueError("Scene HP, act or observed capacity mismatch")
    if bottles(agent, o) != {i: p for i, p in enumerate(c.potions) if p}:
        raise ValueError("Inventory did not match requested slots")
    return o


def scenarios(split, rounds):
    """One round visits every act/room. Rotate potion pairs, HP, deck and drop odds."""
    tag = {"train": "T", "valid": "V", "test": "E", "pilot": "P"}[split]
    for k in range(rounds):
        for i, (act, room) in enumerate(CELLS):
            seed = f"V3{tag}{k:04d}{i}"
            draw = hashlib.sha256(seed.encode()).digest()
            j = (k + i) % len(POTIONS)
            other = (j + (k // 2 + 2 * i) % 7 + 1) % len(POTIONS)
            pots = (POTIONS[j], POTIONS[other])
            kind = (k + 3 * i) % 8
            capacity = 2
            if kind == 0:
                pots = pots[:1]
            elif kind == 1:
                pots = (FAIRY, pots[0])
            elif kind == 2:
                pots = (pots[0], pots[0])
            elif kind == 3:
                capacity, pots = 3, (pots[0], None, pots[1])
            elif kind == 4:
                capacity, pots = 4, (None, pots[0], FAIRY, pots[1])
            elif kind == 5:
                capacity, pots = 4, (*pots, FAIRY, POTIONS[(j + 3) % 8])
            elif kind == 6:
                capacity, pots = 4, (pots[0], None, None, pots[0])
            elif kind == 7 and i == 2:
                capacity, pots = 4, (*pots, POTIONS[(j + 2) % 8], POTIONS[(j + 5) % 8])
            yield Scenario(seed, act, room, i == 8 and k % 2 == 1,
                           HP[draw[0] % 4], pots, ODDS[draw[1] % 4],
                           draw[2] % 32, draw[3] % 2, capacity, capacity == 4)


def masks(slots, capacity):
    """Slot 0 is the left bit. Only active bottles can be enabled."""
    if not all(0 <= i < capacity for i in slots):
        raise ValueError("Slot outside observed capacity")
    return ["".join(bits) for bits in product(*("01" if i in slots else "0" for i in range(capacity)))]


def options(o, raw):
    """Keep every legal target, identify each bottle by physical slot, never by name."""
    uses, plain = {}, []
    for j, (kind, tok, *_) in enumerate(o.cand_ints):
        if kind == A.USE_POTION:
            slot = int(o.tok_feats[tok, 0])
            if not 0 <= slot < int(o.tok_feats[0, 11]):
                raise ValueError("Invalid physical slot")
            uses.setdefault(slot, []).append(j)
        elif kind != A.DISCARD_POTION:
            plain.append(j)
    return uses, max(plain, key=raw.__getitem__)


def ready(pot, o, defer):
    # Cheap rollout policy for plan comparison and for the tail of timing searches.
    end = o.cand_ints[defer, 0] == A.END_TURN
    if pot == "BLOCK_POTION":
        return end and o.cand_feats[defer, 10] > 0
    if pot == "ENERGY_POTION":
        return end or o.tok_feats[0, 6] <= 1
    if pot == "SWIFT_POTION":
        return o.tok_feats[0, 6] >= 1
    return True


def policy(o, raw, slots, mask):
    uses, defer = options(o, raw)
    allowed = [j for i, ids in uses.items() if i in slots and mask[i] == "1"
               and ready(slots[i], o, defer) for j in ids]
    return max(allowed, key=raw.__getitem__, default=defer)


def step(agent, o, action, slots, log):
    if o.steps >= LIMIT:
        raise CombatLimit("A10 combat step limit")
    kind, token, target = o.cand_ints[action, :3]
    if kind == A.USE_POTION:
        i = int(o.tok_feats[token, 0])
        name = slots.pop(i)
        log.append([i, name, int(o.steps), int(target)])
    return agent.sim.step(action)


def result(agent, o, log):
    return dict(won=bool(o.victory), hp=max(0, int(o.hp)), used=len(log),
                inv=agent.inventory(o), actions=log, steps=int(o.steps))


def rollout(agent, o, slots, mask, first=None):
    slots, log = slots.copy(), []
    while not o.done:
        if first is not None:
            j, first = first, None
        elif o.num_actions == 1:
            j = 0
        else:
            j = policy(o, agent.raw(o), slots, mask)
        o = step(agent, o, j, slots, log)
    return result(agent, o, log)


def active(agent, o):
    inv = bottles(agent, o)
    if any(p not in (*POTIONS, FAIRY) for p in inv.values()):
        raise ValueError("Only the eight supported active types and fairy are allowed")
    return {i: p for i, p in inv.items() if p != FAIRY}


def settle(agent, inventory, c, firsts):
    """Reveal one common reward after decisions, then carry each result to its next fight."""
    from sts2rl.potion_v3_value import refill
    offer = c.reward(agent.sim)
    nxt = next_room(c.act, c.room, c.second)
    cache, arms = {}, {}
    for key, first in firsts.items():
        last, event = first, "none"
        if first["won"] and nxt is not None:
            hp = entry_hp(c.act, c.room, first["hp"])
            inv = first["inv"]
            carry, event = refill(inventory, nxt, hp, inv, offer["offer"], c.capacity)
            follow = Scenario(c.seed if nxt[2] else "N" + c.seed, *nxt, hp, tuple(carry),
                              offer["odds"], c.index, c.variant, c.capacity, c.belt)
            if follow not in cache:
                cache[follow] = agent.finish(start(agent, follow))
            last = cache[follow]
        arms[key] = dict(first=first, event=event, last=last)
    return dict(case=asdict(c), arms=arms, offer=offer["offer"])


def collect(agent, inventory, c):
    root = start(agent, c)
    slots = active(agent, root)
    agent.sim.save(0)
    firsts = {}
    for mask in masks(slots, int(root.tok_feats[0, 11])):
        o = agent.sim.load(0)
        same_visible(root, o)
        firsts[mask] = rollout(agent, o, slots, mask)
    return settle(agent, inventory, c, firsts)


def worker(job):
    ckpt, folder, cases, evaluate = job
    inventory = InventoryModel(json.loads((ROOT / "experiments/potion_value_v2/model/model.json").read_text()))
    with SimClient(**PATHS) as sim:
        agent = Agent(sim, ckpt)
        for c in cases:
            try:
                row = evaluate(agent, inventory, c)
            except Exception as exc:
                exc.add_note(f"Scenario: {c}")
                raise
            path = folder / (c.seed + ".json")
            with path.open("x", encoding="utf-8") as f:
                json.dump(row, f, allow_nan=False)
            if agent.ev.n_rows > 0:
                print(c.seed, agent.ev.n_rows, flush=True)


def run(args, evaluate, *, cases=None):
    if args.workers < 1 or args.rounds < 1 or sha(args.ckpt) != BASE:
        raise ValueError("Check frozen PPO hash, worker count and rounds")
    folder = args.out / "raw" / args.split
    folder.mkdir(parents=True, exist_ok=False)
    items = list(scenarios(args.split, args.rounds) if cases is None else cases)
    jobs = [(args.ckpt, folder, items[i::args.workers], evaluate) for i in range(args.workers)]
    if len(jobs) == 1:
        worker(jobs[0])
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(worker, jobs))
    rows = [json.loads((folder / (c.seed + ".json")).read_text()) for c in items]
    write_rows(args.out / (args.split + ".jsonl.gz"), rows)
    return rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rounds", type=int, required=True)
    return p


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--split", choices=["train", "valid", "pilot"], required=True)
    run(cli.parse_args(), collect)
