"""Play one V3 scenario. '-' in --potions is an empty physical slot."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from potion_collect_v3 import (
    Agent, BASE, FAIRY, PATHS, POTIONS, ROOT, Scenario, SimClient, active, settle, start,
)
from potion_eval_v3 import DEFAULT_WORLDS, ValueModel, plan_at, timed_fight
from potion_fit import sha


def play(agent, model, case, worlds=DEFAULT_WORLDS, replans=2):
    if worlds < 1 or replans < 0:
        raise ValueError("Invalid search budget")
    root = start(agent, case)
    context = {k: v for k, v in asdict(case).items() if k in
               ("act", "room", "second", "odds", "variant", "capacity")}
    initial = plan_at(agent, root, active(agent, root), context, model, worlds)
    end, trace = timed_fight(agent, root, context, model, initial, worlds, replans)
    row = settle(agent, model.inventory, case, {"dynamic": end})
    return dict(**row, trace=trace, worlds=worlds, replans=replans)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--model", type=Path, default=ROOT / "experiments/potion_value_v3/model/model.json")
    p.add_argument("--seed", default="V3EXAMPLE")
    p.add_argument("--act", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--room", choices=("monster", "elite", "boss"), default="elite")
    p.add_argument("--second", action="store_true")
    p.add_argument("--hp", type=int, default=45)
    p.add_argument("--odds", type=float, default=.4)
    p.add_argument("--belt", action="store_true", help="Obtain Potion Belt before combat")
    p.add_argument("--capacity", type=int, choices=range(1, 10), help="Override fixture capacity")
    p.add_argument("--potions", nargs="*", choices=(*POTIONS, FAIRY, "-"),
                   default=["BLOCK_POTION", "FOCUS_POTION"])
    p.add_argument("--worlds", type=int, default=DEFAULT_WORLDS)
    p.add_argument("--replans", type=int, default=2)
    args = p.parse_args()
    capacity = args.capacity or (4 if args.belt else 2)
    if len(args.potions) > capacity or (args.belt and capacity != 4):
        p.error("Inventory and capacity must agree with the selected fixture")
    if not 1 <= args.hp <= 75 or not 0 <= args.odds <= 1:
        p.error("Invalid HP or drop odds")
    if args.second and (args.act, args.room) != (3, "boss"):
        p.error("Second boss is only available in Act 3")
    config = json.loads(args.model.read_text(encoding="utf-8"))
    if sha(args.ckpt) != BASE or config["base"] != BASE:
        p.error("Wrong PPO checkpoint")
    pots = tuple(None if item == "-" else item for item in args.potions)
    c = Scenario(args.seed, args.act, args.room, args.second, args.hp, pots, args.odds,
                 0, 0, capacity, args.belt)
    with SimClient(**PATHS) as sim:
        print(json.dumps(play(Agent(sim, args.ckpt), ValueModel(config), c,
                              args.worlds, args.replans), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
