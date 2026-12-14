"""Nine controlled A10 combat strata. Native potion actions only, no alternate card encoding."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from potion_dataset import (
    POTIONS,
    frozen,
    same_visible,
    without_bottle,
)
from sim_pimc import MODE_RUN
from sts2env.protocol import ActionKind as A
from sts2env.protocol import TokenKind as T
from sts2env.protocol import Zone, parse
from sts2rl.catalog import Catalog
from sts2rl.potion_dynamic import CELLS, FAIRY, ROOMS

HP = (30, 45, 60, 75)
ODDS = (0.2, 0.4, 0.6, 0.8)


def deck(act, room, variant):
    # Controlled snapshots at different stages of a frost/lightning deck.
    stage = 2 * (act - 1) + (room != "monster") + (room == "boss")
    add = ["BALL_LIGHTNING", "COLD_SNAP" if variant else "LEAP"]
    if stage >= 1:
        add += ["GLACIER", "DEFRAGMENT+", "SUNDER" if variant else "BALL_LIGHTNING+"]
    if stage >= 2:
        add += ["COOLHEADED+", "COLD_SNAP+", "DARKNESS+" if variant else "LOOP+"]
    if stage >= 3:
        add += ["DEFRAGMENT+", "GLACIER+", "BALL_LIGHTNING+"]
    if stage >= 4:
        add += ["ECHO_FORM", "COOLHEADED+", "LOOP+"]
    if stage >= 5:
        add += ["BUFFER+", "DEFRAGMENT+", "COLD_SNAP+"]
    if stage >= 6:
        add += ["GLACIER+", "DARKNESS+"]
    remove = ["STRIKE_DEFECT"] * min(stage, 3) + ["DEFEND_DEFECT"] * max(0, min(stage - 2, 2))
    return {"add": add, "remove": remove}


@dataclass(frozen=True)
class Case:
    seed: str
    act: int
    room: str
    second: bool
    hp: int
    potions: tuple
    odds: float
    index: int
    variant: int

    def request(self):
        return dict(op="potion_scene", **asdict(self), **deck(self.act, self.room, self.variant))

    def reward(self, sim, pool=False):
        # Independent reward stream. Never passed to the action selector.
        return json.loads(
            sim.call_raw(
                {
                    "op": "potion_offer",
                    "act": self.act,
                    "room": self.room,
                    "seed": "R" + self.seed,
                    "odds": self.odds,
                    "pool": pool,
                }
            )
        )


def cases(split, repeats):
    tag = {"train": "T", "valid": "V", "test": "E", "pilot": "P"}[split]
    for k in range(repeats):
        for i, (act, room) in enumerate(CELLS):
            for j, pot in enumerate(POTIONS):
                seed = f"PV{tag}{k:03d}{i}{j}"
                u = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big")
                full = (k + i + j) % 2
                second = act == 3 and room == "boss" and (k // 2 + j // 2) % 2 == 1
                yield Case(
                    seed,
                    act,
                    room,
                    second,
                    HP[(k + i + 2 * j) % 4],
                    (pot, FAIRY) if full else (pot,),
                    ODDS[(k // 2 + i + j) % 4],
                    u % 32,
                    u // 32 % 2,
                )


def start(sim, c):
    o = parse(sim.call_raw(c.request()))
    if (o.act + 1, o.hp, round(float(o.tok_feats[0, 14]))) != (c.act, c.hp, ROOMS.index(c.room) + 1):
        raise ValueError((c, o.header, o.tok_feats[0]))
    if abs(o.tok_feats[0, 19] - c.odds) > 1e-5 or o.tok_feats[0, 11] != 2:
        raise ValueError("odds/slots")
    return o


class Agent:
    def __init__(self, sim, ckpt):
        self.sim, self.ev = sim, frozen(ckpt)
        self.vocab = Catalog("v0.111.0").vocab
        self.cache = {}

    def raw(self, o):
        h = hashlib.blake2b(digest_size=16)
        for arr in (o.header, o.tok_ints, o.tok_feats, o.cand_ints, o.cand_feats):
            h.update(arr.tobytes())
        key = h.digest()
        if key not in self.cache:
            if len(self.cache) >= 24000:
                self.cache.clear()
            self.cache[key] = self.ev.forward([o], [MODE_RUN])[0][0, : o.num_actions].numpy().copy()
        return self.cache[key]

    def inventory(self, o):
        return [
            self.vocab[t[1]].split(".", 1)[1]
            for t in o.tok_ints
            if t[0] == T.POTION and t[2] == Zone.ALLY
        ]

    def finish(self, o, first=None, block=False):
        used = 0
        while not o.done:
            if o.steps >= 360:
                raise RuntimeError("combat exceeded 360 actions")
            if first is not None:
                j, first = first, None
            elif o.num_actions == 1:
                j = 0
            else:
                raw = self.raw(o)
                j = without_bottle(o, raw, 0) if block else int(raw.argmax())
            used += int(o.cand_ints[j, 0] == A.USE_POTION)
            o = self.sim.step(j)
        return {
            "won": o.victory,
            "hp": max(0, o.hp),
            "used": used,
            "inv": self.inventory(o),
            "steps": o.steps,
        }

    def point(self, c):
        """First tactical window per bottle. All policies share the native prefix until then."""
        sim = self.sim
        o = start(sim, c)
        if self.inventory(o) != list(c.potions):
            raise ValueError((c, self.inventory(o)))
        foes = [self.vocab[t[1]] for t in o.tok_ints if t[0] == T.CREATURE and t[2] == Zone.ENEMY]
        pot = c.potions[0]
        prefix = []
        while not o.done:
            raw = self.raw(o)
            base = int(raw.argmax())
            ids = np.flatnonzero(o.cand_ints[:, 0] == A.USE_POTION)
            if ids.size:
                use = int(ids[raw[ids].argmax()])
                defer = without_bottle(o, raw, 0)
                end = o.cand_ints[defer, 0] == A.END_TURN
                turn = int(o.tok_feats[0, 9])
                # Avoid spending block before normal defensive plays, or energy before
                # observing how much of the hand can be paid for. Other potions at opening.
                ready = (
                    end
                    if pot == "BLOCK_POTION"
                    else (end or o.tok_feats[0, 6] <= 1)
                    if pot == "ENERGY_POTION"
                    else True
                )
                if base == use or ready or turn >= 2:
                    sim.save(0)
                    return o, {
                        "foes": foes,
                        "prefix": prefix,
                        "base": base,
                        "use": use,
                        "defer": defer,
                        "turn": turn,
                        "hp": o.hp,
                        "floor": o.floor,
                        "target": int(o.cand_ints[use, 2]),
                        "margin": round(float(raw[use] - raw[defer]), 5),
                        "loss": float(o.cand_feats[defer, 10]),
                        "block": float(o.cand_feats[use, 8]),
                    }
            prefix.append(base)
            o = sim.step(base)
        return o, {"foes": foes, "prefix": prefix}

    def arms(self, original, info, world=None):
        """Real outcome if world is None. Reseeded branches never read the real outcome."""
        sim = self.sim
        root = sim.load(0)
        same_visible(original, root)
        if world is not None:
            root = sim.reseed(1000003 * (original.steps + 1) + world)
            same_visible(original, root)
        sim.save(1)
        u = self.finish(root, info["use"])
        restored = sim.load(1)
        same_visible(original, restored)
        d = self.finish(restored, info["defer"])
        b = d if d["used"] == 0 else self.finish(sim.load(1), info["defer"], block=True)
        if u["used"] != 1 or b["used"] or d["used"] > 1:
            raise ValueError("incorrect intervention")
        return {"U": u, "D": d, "B": b}
