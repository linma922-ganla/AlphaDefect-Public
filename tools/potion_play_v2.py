"""One online episode. Gate before executing, no recorded test trajectories required."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from potion_dataset import PATHS, SimClient
from potion_eval_v2 import continue_case
from potion_fit import sha
from potion_scenes import FAIRY, POTIONS, ROOMS, Agent, Case, start
from sts2rl.potion_dynamic import MODES, InventoryModel


def play(agent, model, case, mode="dynamic", worlds=2):
    sim = agent.sim
    root, point = agent.point(case)
    public = asdict(case)
    probes = []
    if not root.done and mode != "baseline":
        probes = [agent.arms(root, point, i) for i in range(worlds)]
    arm, scores = model.decide(public, point, probes, mode)
    if root.done:
        first = agent.finish(root)
    else:
        action = point["use" if arm == "U" else "defer"]
        first = agent.finish(sim.load(0), action)
    offer = case.reward(sim) if first["won"] else {"offer": None}
    offer.pop("pool", None)
    follow, event = continue_case(public, first, offer, model)
    last = agent.finish(start(sim, follow)) if follow else first
    return {
        "case": public,
        "mode": mode,
        "price": model.price(public),
        "point": point,
        "probes": probes,
        "scores": scores,
        "arm": arm,
        "first": first,
        "offer": offer,
        "event": event,
        "follow": asdict(follow) if follow else None,
        "last": last,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("experiments/potion_value_v2/model/model.json"))
    p.add_argument("--seed", default="POTIONDEMO01")
    p.add_argument("--potion", choices=POTIONS, default="BLOCK_POTION")
    p.add_argument("--act", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--room", choices=ROOMS, default="elite")
    p.add_argument("--second", action="store_true")
    p.add_argument("--hp", type=int, default=45)
    p.add_argument("--odds", type=float, default=0.4)
    p.add_argument("--full", action="store_true", help="second slot occupied by a passive fairy")
    p.add_argument("--mode", choices=MODES, default="dynamic")
    p.add_argument("--worlds", type=int, default=2)
    a = p.parse_args()
    if a.second and (a.act, a.room) != (3, "boss"):
        p.error("--second needs --act 3 --room boss")
    if not 1 <= a.hp <= 75 or not 0 <= a.odds <= 1 or a.worlds < 1:
        p.error("invalid hp, odds or worlds")
    config = json.loads(a.model.read_text())
    if sha(a.ckpt) != config["base"]:
        p.error("wrong frozen PPO checkpoint")
    c = Case(
        a.seed, a.act, a.room, a.second, a.hp, (a.potion, FAIRY) if a.full else (a.potion,), a.odds, 0, 0
    )
    with SimClient(**PATHS) as mirror:
        result = play(Agent(mirror, a.ckpt), InventoryModel(config), c, a.mode, a.worlds)
    print(json.dumps(result, indent=2, allow_nan=False))
