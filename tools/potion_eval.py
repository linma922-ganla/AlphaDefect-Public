"""按真实战斗顺序运行原策略、卡牌化、旧筛选和学习后的筛选。测试时只传种子和药水。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from potion_dataset import (A, COST, FEATURES, PATHS, POTIONS, VERSION, WEIGHT, Collector, Outcome,
                            SimClient, cases, frozen, same_visible, write_rows)
from potion_fit import sha
from sts2rl.potion_value import load_potion_value


FLOORS = (0, 1, 2, 3, 4)
MODES = ("baseline", "cards", "old_gate", "value_only", "trained")


def want_probe(disagreement, gain, floor):
    # 分歧点先筛掉预测收益低的建议。额外探索点需先超过留药成本。
    return gain >= floor and (disagreement or gain > COST)


def choose_floor(results):
    """验证集总胜场优先，再比较扣除留药成本后的 HP，平手时选推演少的策略。"""
    def key(floor):
        name = f"learn_{floor}"
        chosen = [r[name] for r in results]
        return (sum(c["won"] for c in chosen),
                sum(c["hp"] - COST * c["used"] for c in chosen if c["won"]),
                -sum(c["probes"] for c in chosen))
    return max(FLOORS, key=key)


def evaluate_one(agent, model, seed, potion, thresholds, *, compare=True):
    """单瓶策略只有两个方向。未喝时共享暂缓轨迹，喝掉后由相同冻结策略打完。"""
    sim = agent.mirror
    o = sim.potion_trial(seed, potion)
    modes = (*MODES[:-1], *thresholds) if compare else tuple(thresholds)
    active = set(modes)
    probes = dict.fromkeys(modes, 0)
    row = dict(seed=seed, potion=potion, trace=[])
    while not o.done and active:
        if o.steps >= 200:
            raise RuntimeError(f"{seed} 超出 200 步")
        base, info = agent.decision(o, potion)
        if info is None:
            if o.cand_ints[base, 0] == A.USE_POTION:
                raise RuntimeError(f"{seed} 有未映射的用药动作")
            o = sim.step(base)
            continue
        use, defer, proposal = info["use"], info["defer"], info["proposal"]
        disagreement = base != proposal
        explore = (o.steps == 0 or (o.tok_feats[0, 9] == 1 and o.cand_ints[defer, 0] == A.END_TURN))
        if not (disagreement or base != defer or explore):
            o = sim.step(defer)
            continue

        gain = model.predict(info["x"])
        if not np.isfinite(gain):
            raise RuntimeError("模型输出非有限数")
        actions = {"baseline": base, "cards": proposal, "old_gate": base,
                   "value_only": use if gain > COST else defer}
        actions.update(dict.fromkeys(thresholds, defer))
        request = {m for m, floor in thresholds.items() if m in active and want_probe(disagreement, gain, floor)}
        if "old_gate" in active and disagreement:
            request.add("old_gate")
        entry = dict(step=o.steps, gain=gain, use=use, target=info["target"], base=base, proposal=proposal,
                     defer=defer, request=sorted(request))
        row["trace"].append(entry)
        if request:
            sim.save(0)
            probe = agent.probe_saved(o, use, defer)
            entry["probe"] = probe
            same_visible(o, sim.load(0))
            for m in request:
                probes[m] += 1
                actions[m] = use if probe["accepted"] else defer

        # 所有策略先完成决策，再执行各自选中的真实动作。分支间不读取对方的结果。
        taking = {m: actions[m] for m in active if actions[m] != defer}
        if taking:
            if not request:
                sim.save(0)
            for j in sorted(set(taking.values())):
                if o.cand_ints[j, 0] != A.USE_POTION:
                    raise RuntimeError("单瓶实验出现非用药分叉")
                same_visible(o, sim.load(0))
                outcome = agent.rollout(o, j)
                if outcome.used != 1:
                    raise RuntimeError("真实战斗的用药次数有误")
                for m in modes:
                    if taking.get(m) == j:
                        row[m] = dict(**asdict(outcome), step=o.steps, action=j, probes=probes[m])
                        active.remove(m)
            if active:
                same_visible(o, sim.load(0))
        if active:
            o = sim.step(defer)
    for m in modes:
        if m in active:
            row[m] = dict(**asdict(Outcome(o.victory, o.hp, 0, o.steps)), step=-1, action=-1, probes=probes[m])
    return row


def totals(rows, mode):
    results = [r[mode] for r in rows]
    return dict(wins=sum(r["won"] for r in results), hp=sum(r["hp"] for r in results),
                used=sum(r["used"] for r in results), probes=sum(r["probes"] for r in results),
                utility=sum(r["hp"] - COST*r["used"] for r in results if r["won"]))


def load_agent(ckpt, model_path, sim):
    model, cfg = load_potion_value(model_path, FEATURES)
    agent = Collector(frozen(ckpt), sim)
    if (cfg["worlds"], cfg["cost"], cfg["weight"], cfg["version"]) != (agent.worlds, COST, WEIGHT, VERSION):
        raise ValueError("模型与推演配置不一致")
    return agent, model


def worker(job):
    ckpt, model_path, thresholds, items, path = job
    start = time.monotonic()
    with SimClient(**PATHS) as sim, path.open("w", encoding="utf-8") as out:
        agent, model = load_agent(ckpt, model_path, sim)
        for i, (seed, potion) in enumerate(items, 1):
            result = evaluate_one(agent, model, seed, potion, thresholds)
            print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=out, flush=True)
            if i % 16 == 0 or i == len(items):
                print(path.name, i, "frames", agent.ev.n_rows, "seconds", round(time.monotonic()-start, 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["valid", "test", "play"], required=True)
    p.add_argument("--seed", default="POT0000", help="play 模式的单场种子")
    p.add_argument("--potion", choices=POTIONS, default="BLOCK_POTION")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    policy_file = args.out / "policy.json"
    hashes = {"model": sha(args.model), "baseline": sha(args.ckpt)}
    if args.split == "valid":
        thresholds = {f"learn_{t}": t for t in FLOORS}
    else:
        policy = json.loads(policy_file.read_text())
        if policy["sha256"] != hashes or policy["floor"] not in FLOORS:
            raise ValueError("模型与验证时不一致")
        thresholds = {"trained": policy["floor"]}
    if args.split == "play":
        with SimClient(**PATHS) as sim:
            agent, model = load_agent(args.ckpt, args.model, sim)
            result = evaluate_one(agent, model, args.seed, args.potion, thresholds, compare=False)
        print(json.dumps(result, indent=2))
        return
    items = cases(args.split)
    # 药水按 8 种轮转。连续分片使每个进程都处理快、慢两类药水。
    edges = [len(items) * i // args.workers for i in range(args.workers + 1)]
    jobs = [(args.ckpt, args.model, thresholds, items[edges[i]:edges[i+1]],
             args.out / f"eval-{args.split}-{i}.jsonl") for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(worker, jobs)
    rows = [json.loads(line) for *_, path in jobs for line in path.read_text().splitlines()]
    rows.sort(key=lambda r: r["seed"])
    if [(r["seed"], r["potion"]) for r in rows] != items:
        raise RuntimeError("评测集与计划不符")
    write_rows(args.out / f"eval-{args.split}.jsonl.gz", rows)
    summary = {m: totals(rows, m) for m in (*MODES[:-1], *thresholds)}
    if args.split == "valid":
        policy = dict(sha256=hashes, floor=choose_floor(rows), valid=summary)
        policy_file.write_text(json.dumps(policy, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
