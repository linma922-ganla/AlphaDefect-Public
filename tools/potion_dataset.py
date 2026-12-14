"""冻结 AlphaDefect，在单瓶首战中收集可见特征和同一真实未来下的 U/D/B 标签。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch

from potion_trial import (POTIONS, REPO, VERSION, Catalog, ModelConfig, ModelEvaluator,
                          Outcome, PolicyValueNet, PotionCards, SimClient, Trial, load_state,
                          same_visible, without_bottle)
from sts2env.protocol import ActionKind as A, DecisionKind, TokenKind as T, Zone

WEIGHT, COST = 0.85, 3.0
SPLITS = {"train": ("T", 2048), "valid": ("V", 256), "test": ("E", 512)}
PATHS = dict(vocab=REPO / "engine/catalog/vocab.txt", tables=REPO / "engine/Sts2SimServe/ObsPort/sim_tables.json")
FEATURES = (*POTIONS, "hp", "turn", "energy", "block", "hand", "attacks", "defenses",
            "hand_dmg", "hand_block", "draw_size", "foes", "total_hp", "min_hp", "foe_block",
            "incoming", "next_attack", "end_loss", "best_loss", "defer_loss", "use_loss",
            "use_block", "damage", "kill", "target_hp", "target_attack", "end_turn",
            "raw_margin", "card_margin", "mix_margin", "proposal")


def cases(split, count=None):
    """独立种子按药水轮转，和旧版 POT0000…POT0015 不重合。"""
    key, total = SPLITS[split]
    count = total if count is None else count
    if not 0 < count <= total:
        raise ValueError("样本数超出分组范围")
    return [(f"PCF{key}{i:06d}", POTIONS[i % len(POTIONS)]) for i in range(count)]


def frozen(ckpt):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    blob = torch.load(ckpt, weights_only=True, map_location="cpu")
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"]), catalog_version=VERSION).eval()
    load_state(net, blob["state"], blob.get("content_names"))
    return ModelEvaluator(net, strip_priv=True, infer={"threads": 1})


def visible_features(o, potion, raw, shadow, mixed, use, defer, proposal):
    """只抽取决策前的公开字段，排除种子、牌序、特权特征、推演及战后结果。"""
    ti, f, ci, cf = o.tok_ints, o.tok_feats, o.cand_ints, o.cand_feats
    k, z = ti[:, 0], ti[:, 2]
    me = f[(k == T.CREATURE) & (z == Zone.ALLY)][0]
    enemies = f[(k == T.CREATURE) & (z == Zone.ENEMY) & (f[:, 3] > 0)]
    hand = f[(k == T.CARD) & (z == Zone.HAND)]
    moves = f[(k == T.MOVE) & (z == Zone.ENEMY) & (f[:, 0] == 1)]
    end = np.flatnonzero(ci[:, 0] == A.END_TURN)[0]
    other = np.isin(ci[:, 0], [A.PLAY_CARD, A.END_TURN])
    target = ci[use, 2]
    enemy = target >= 0 and z[target] == Zone.ENEMY
    x = [p == potion for p in POTIONS] + [
        o.hp, f[0, 9], f[0, 6], me[2], len(hand), sum(hand[:, 16] > 0), sum(hand[:, 17] > 0),
        hand[:, 16].sum(), hand[:, 17].sum(), sum(z == Zone.DRAW), len(enemies), enemies[:, 0].sum(),
        enemies[:, 0].min(), enemies[:, 2].sum(), enemies[:, 8].sum(), moves[:, 1] @ moves[:, 6],
        cf[end, 10], cf[other, 10].min(), cf[defer, 10], cf[use, 10], cf[use, 8],
        shadow.tok_feats[ci[use, 1], 16], shadow.cand_feats[use, 7],
        f[target, 0] if enemy else 0, f[target, 8] if enemy else 0, defer == end,
        raw[use] - raw[defer], (mixed[use] - raw[defer] - (1 - WEIGHT) * (raw[use] - raw[defer])) / WEIGHT,
        mixed[use] - raw[defer], proposal]
    if len(x) != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("特征不完整")
    return [round(float(v), 5) for v in x]


class Collector(Trial):
    def __init__(self, evaluator, sim):
        self.catalog = Catalog(VERSION)
        super().__init__(evaluator, PotionCards(self.catalog, WEIGHT), sim, 4, COST)
        self.cache = {}

    def score(self, o):
        # 多条分支可能回到同一公开状态。只缓存策略输出，不缓存环境转移。
        key = hashlib.blake2b(digest_size=16)
        for data in (o.header, o.tok_ints, o.tok_feats, o.cand_ints, o.cand_feats):
            key.update(data.tobytes())
        key = key.digest()
        if key not in self.cache:
            if len(self.cache) >= 30000:
                self.cache.clear()
            self.cache[key] = super().score(o).copy()
        return self.cache[key]

    def decision(self, o, potion):
        raw = self.score(o)
        base = int(raw.argmax())
        if o.decision != DecisionKind.COMBAT:
            return base, None
        view = next(self.cards.views(o), None)
        if view is None:
            return base, None
        ids, shadow = view
        mixed = self.cards.rerank(o, raw, self.score)
        proposed = int(mixed.argmax())
        use = int(ids[mixed[ids].argmax()])
        if proposed not in ids and base in ids:
            use = base
        defer = without_bottle(o, raw, int(o.tok_feats[o.cand_ints[use, 1], 0]))
        x = visible_features(o, potion, raw, shadow, mixed, use, defer, proposed != base)
        return base, dict(step=o.steps, use=use, target=int(o.cand_ints[use, 2]), defer=defer,
                          base=base, proposal=proposed, x=x)

    def collect(self, seed, potion):
        sim = self.mirror
        o = sim.potion_trial(seed, potion)
        enemies = [self.catalog.vocab[t[1]] for t in o.tok_ints if t[0] == T.CREATURE and t[2] == Zone.ENEMY]
        selected, actions = [], []
        while not o.done:
            if o.steps >= 200:
                raise RuntimeError(f"{seed} 超过步数限制")
            base, info = self.decision(o, potion)
            j = base
            if info is not None:
                j = info["defer"]
                # 行为策略始终持有。收集所有分歧、原版喝药、首步，以及第一回合结束前的探索样本。
                if (info["proposal"] != base or base != j or o.steps == 0
                        or (o.tok_feats[0, 9] == 1 and o.cand_ints[j, 0] == A.END_TURN)):
                    sim.save(o.steps)
                    selected.append((o, info))
            if o.cand_ints[j, 0] == A.USE_POTION:
                raise RuntimeError(f"{seed} 禁用失败")
            actions.append(j)
            o = sim.step(j)
        if not selected or selected[0][0].steps != 0:
            raise RuntimeError(f"{seed} 首步不可用")
        hold = asdict(Outcome(o.victory, o.hp, 0, o.steps))
        # 单瓶且后续策略确定。D 的结果等于下一次原策略喝药的结果，没有该步时等于 B。
        later = hold
        for original, info in reversed(selected):
            def take(j):
                root = sim.load(original.steps)
                same_visible(original, root)
                result = self.rollout(root, j)
                if result.used != 1:
                    raise RuntimeError("立即使用分支库存异常")
                return asdict(result)
            info["U"] = take(info["use"])
            info["D"] = later
            if info["base"] != info["defer"]:
                later = info["U"] if info["base"] == info["use"] else take(info["base"])
        return dict(seed=seed, potion=potion, enemies=enemies, B=hold, baseline=later,
                    actions=actions, samples=[info for _, info in selected])


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(filename=str(path) + ".tmp", mode="wb", mtime=0) as dst:
        for row in rows:
            dst.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
    Path(str(path) + ".tmp").replace(path)


def worker(job):
    ckpt, items, path = job
    ev = frozen(ckpt)
    start = time.monotonic()
    with SimClient(**PATHS) as sim, path.open("w", encoding="utf-8") as out:
        collector = Collector(ev, sim)
        for i, (seed, potion) in enumerate(items, 1):
            row = collector.collect(seed, potion)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=out, flush=True)
            if i % 32 == 0 or i == len(items):
                print(path.name, i, "frames", ev.n_rows, "seconds", round(time.monotonic()-start, 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--count", type=int)
    args = p.parse_args()
    items = cases(args.split, args.count)
    args.out.mkdir(exist_ok=True, parents=True)
    edges = [len(items) * i // args.workers for i in range(args.workers + 1)]
    jobs = [(args.ckpt, items[edges[i]:edges[i+1]], args.out / f"{args.split}-{i}.jsonl")
            for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(worker, jobs)
    rows = [json.loads(line) for _, _, path in jobs for line in path.read_text().splitlines()]
    rows.sort(key=lambda r: r["seed"])
    if [(r["seed"], r["potion"]) for r in rows] != items:
        raise RuntimeError("样本与计划不符")
    write_rows(args.out / f"{args.split}.jsonl.gz", rows)
    print(args.split, len(rows), "fights", sum(len(r["samples"]) for r in rows), "decisions")


if __name__ == "__main__":
    main()
