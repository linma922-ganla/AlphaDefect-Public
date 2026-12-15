"""Search on resampled worlds only. Settle each policy on the unmodified encounter."""
from __future__ import annotations

from dataclasses import asdict
from functools import partial
from itertools import product
import json
import math
from pathlib import Path

from potion_collect_v3 import (
    BASE, TIMED, POTIONS, Scenario, CombatLimit, active, masks, options, parser, ready, result, rollout, run,
    same_visible, settle, start, step,
)
from potion_fit import sha
from sts2env.protocol import DecisionKind
from sts2rl.potion_v3_value import ValueModel

DEFAULT_WORLDS = 8


def bottle_matrix(rounds):
    """Each round covers all eight singles and all 64 ordered pairs."""
    for r in range(rounds):
        for size in (1, 2):
            for i, pots in enumerate(product(POTIONS, repeat=size)):
                yield Scenario(f"PM{r:04d}{size}{i:02d}", 1, "monster", False,
                               30, pots, .4, 0, 0, 2, False)


def paired_error(draws, left, right):
    """Sampling SE of a fixed contrast, conditional on the fitted continuation model."""
    n = len(draws)
    if n < 2:
        return None
    gaps = [d[left] - d[right] for d in draws]
    mean = sum(gaps) / n
    return math.sqrt(sum((d - mean) ** 2 for d in gaps) / (n * (n - 1)))


def means(draws):
    if not draws or not draws[0] or any(d.keys() != draws[0].keys() for d in draws):
        raise ValueError("Incomplete paired comparison")
    return {k: sum(d[k] for d in draws) / len(draws) for k in draws[0]}


def regrets(q, active_slots, draws=None):
    """Conditional regrets hold every other bit fixed at the selected plan."""
    chosen = min(q, key=lambda m: (-q[m], m.count("1"), m))
    loss = {m: q[chosen] - v for m, v in q.items()}
    by_slot = {}
    for i in active_slots:
        hold, use = [chosen[:i] + b + chosen[i + 1:] for b in "01"]
        diff = q[use] - q[hold]
        by_slot[i] = {"hold": max(0.0, diff), "use": max(0.0, -diff)}
        if draws is not None:
            by_slot[i].update(delta=diff, paired_se=paired_error(draws, use, hold))
    out = dict(plan=chosen, q=q, regret=loss, slots=by_slot)
    if draws is not None:
        out.update(worlds=len(draws), paired_se={m: paired_error(draws, chosen, m) for m in q})
    return out


def sample_arms(agent, root, slots, candidates, worlds, phase, retries=None):
    """Return complete draws. Each candidate maps to (mask, optional first action)."""
    if worlds < 1:
        raise ValueError("At least one independent world required")
    sim = agent.sim
    draws = []
    sim.save(0)
    try:
        for w in range(worlds + 3):
            sim.load(0)
            # No run seed or oracle outcome. Matching draws within each comparison.
            trial = sim.reseed((int(root.steps) + 1) * 1000003 + phase * 65537 + w)
            same_visible(root, trial)
            sim.save(1)
            values = {}
            try:
                for k, (plan, first) in candidates.items():
                    values[k] = rollout(agent, sim.load(1), slots, plan, first)
            except CombatLimit:
                # Discard the entire paired draw. Do not assign a loss or retry real fights.
                if retries is not None:
                    retries.append(w)
                continue
            draws.append(values)
            if len(draws) == worlds:
                break
        if len(draws) < worlds:
            raise CombatLimit("Too few complete paired simulation worlds")
    finally:
        same_visible(root, sim.load(0))
    return draws


def score_draws(draws, context, model):
    return [{k: model.score(context, arm) for k, arm in draw.items()} for draw in draws]


def probe(agent, root, slots, candidates, context, model, worlds, phase, retries=None, *, scores=None):
    draws = sample_arms(agent, root, slots, candidates, worlds, phase, retries)
    values = score_draws(draws, context, model)
    if scores is not None:
        scores.extend(values)
    return means(values)


def plan_at(agent, o, slots, context, model, worlds):
    plans = masks(slots, int(o.tok_feats[0, 11]))
    retries, scores = [], []
    q = probe(agent, o, slots, {m: (m, None) for m in plans}, context, model, worlds, 0,
              retries, scores=scores)
    return dict(step=int(o.steps), retries=retries, **regrets(q, slots, scores))


def timed_fight(agent, root, context, model, initial, worlds, replans, *, cards=None, masked_ppo=False):
    """Use the selected mask as authorization. A wait never forces a later drink."""
    o = root
    plan = initial["plan"]
    log, plans, timings = [], [initial], []
    slots = active(agent, root)
    previous = None
    examined = set()
    while not o.done:
        if o.decision != DecisionKind.COMBAT or not slots:
            j = 0 if o.num_actions == 1 else int(agent.raw(o).argmax())
        else:
            turn = int(o.tok_feats[0, 9])
            key = (turn, len(log))
            if key != previous:
                if previous is not None and len(plans) <= replans:
                    choice = plan_at(agent, o, slots, context, model, worlds)
                    plan = choice["plan"]
                    plans.append(choice)
                previous = key
                examined.clear()

            raw = agent.raw(o)
            uses, wait = options(o, raw)
            allowed = [i for i in slots if plan[i] == "1" and i in uses]
            immediate = [a for i in allowed if slots[i] not in TIMED for a in uses[i]]
            if masked_ppo:
                # Keep the PPO ranking, including candidate order on ties.
                actions = sorted([wait] + [a for i in allowed for a in uses[i]])
                j = max(actions, key=raw.__getitem__)
                top = int(raw.argmax())
                if j != top:
                    timings.append(dict(step=int(o.steps), turn=turn, original=top,
                                        action=j, plan=plan, blocked_slot=next(
                                            (i for i, ids in uses.items() if top in ids), None)))
            elif immediate:
                j = max(immediate, key=raw.__getitem__)
            elif cards is not None and allowed:
                # Only authorized targets compete with the best ordinary action.
                mixed = cards.rerank(o, raw, agent.raw)
                actions = sorted([wait] + [a for i in allowed for a in uses[i]])
                j = max(actions, key=mixed.__getitem__)
                timings.append(dict(step=int(o.steps), turn=turn, wait=wait, action=j,
                                    slots=allowed, changed=any(mixed[a] != raw[a] for a in actions)))
            elif windows := [i for i in allowed if i not in examined and ready(slots[i], o, wait)]:
                actions = [wait] + [a for i in windows for a in uses[i]]
                retries, scores = [], []
                q = probe(agent, o, slots, {a: (plan, a) for a in actions},
                          context, model, worlds, 1, retries, scores=scores)
                j = max(actions, key=q.get)  # wait on ties
                timings.append(dict(step=int(o.steps), turn=turn, wait=wait, action=j,
                                    worlds=len(scores), paired_se={a: paired_error(scores, j, a) for a in actions},
                                    targets=[[i, a, int(o.cand_ints[a, 2])] for i in windows for a in uses[i]],
                                    retries=retries, q=q, regret={a: q[j] - q[a] for a in actions}))
                examined.update(windows)
            else:
                j = wait
        o = step(agent, o, j, slots, log)
    return result(agent, o, log), dict(plans=plans, timings=timings)


def evaluate(agent, inventory, c, config, worlds, replans, three_way=False, masked_ppo=False):
    # Build the cached inventory estimator in the worker, never pickle its LRU.
    model = ValueModel(config)
    root = start(agent, c)
    slots = active(agent, root)
    context = {k: v for k, v in asdict(c).items() if k in
               ("act", "room", "second", "odds", "variant", "capacity")}
    initial = plan_at(agent, root, slots, context, model, worlds)
    # Clone of the same encounter for each policy. No real results enter search.
    agent.sim.save(2)
    firsts, traces = {}, {}
    modes = [("dynamic", replans, None)]
    if masked_ppo:
        modes = [("masked_ppo", replans, None)]
    elif three_way:
        from potion_dataset import WEIGHT
        from potion_trial import Catalog, PotionCards, VERSION
        modes.append(("cards", replans, PotionCards(Catalog(VERSION), WEIGHT)))
    else:
        modes.append(("timed", 0, None))
    for name, budget, cards in modes:
        o = agent.sim.load(2)
        same_visible(root, o)
        firsts[name], traces[name] = timed_fight(agent, o, context, model, initial, worlds, budget,
                                               cards=cards, masked_ppo=masked_ppo)
    if not (three_way or masked_ppo):
        firsts["plan"] = rollout(agent, agent.sim.load(2), slots, initial["plan"])
        firsts["hold"] = rollout(agent, agent.sim.load(2), slots, "0" * c.capacity)
    firsts["ppo"] = agent.finish(agent.sim.load(2))
    row = settle(agent, model.inventory, c, firsts)
    row.update(traces=traces, worlds=worlds, replans=replans)
    return row


def summarize(rows):
    summary = {}
    for name in rows[0]["arms"]:
        arms = [r["arms"][name] for r in rows]
        hp = sum(a["last"]["hp"] for a in arms)
        win = sum(a["last"]["won"] for a in arms)
        base = [r["arms"]["ppo"]["last"]["won"] for r in rows]
        summary[name] = dict(n=len(rows), first=sum(a["first"]["won"] for a in arms),
                             used=sum(a["first"]["used"] for a in arms),
                             survived=win, hp=hp, mean_hp=hp / len(rows),
                             gained=sum(a["last"]["won"] and not b for a, b in zip(arms, base)),
                             lost=sum(not a["last"]["won"] and b for a, b in zip(arms, base)))
    return summary


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--worlds", type=int, default=DEFAULT_WORLDS, help="Paired draws per decision (V3 used 2)")
    cli.add_argument("--replans", type=int, default=2)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--three-way", action="store_true", help="Compare PPO, dynamic greedy and authorized PotionCards")
    mode.add_argument("--masked-ppo", action="store_true", help="Compare PPO against PPO with slot authorization only")
    cli.add_argument("--matrix", action="store_true", help="Act 1 singles and ordered pairs, 72 cases per round")
    cli.add_argument("--split", choices=["test", "pilot"], default="test")
    args = cli.parse_args()
    config = json.loads(args.model.read_text(encoding="utf-8"))
    if config["base"] != BASE or args.worlds <= 0 or args.replans < 0:
        cli.error("Check checkpoint, worlds and replans")
    fn = partial(evaluate, config=config, worlds=args.worlds, replans=args.replans,
                 three_way=args.three_way, masked_ppo=args.masked_ppo)
    if args.matrix:
        args.split = "matrix"
    rows = run(args, fn, cases=bottle_matrix(args.rounds) if args.matrix else None)
    report = dict(model_sha=sha(args.model), worlds=args.worlds, replans=args.replans,
                  overall=summarize(rows), by_capacity={
                      cap: summarize([r for r in rows if r["case"]["capacity"] == cap])
                      for cap in sorted({r["case"]["capacity"] for r in rows})})
    with (args.out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report["overall"]))
