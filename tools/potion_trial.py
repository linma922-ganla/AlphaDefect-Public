"""首战配对测试。详见 zh/药水卡牌化小批次.md。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from sim_pimc import MODE_RUN, REPO, ModelEvaluator
from sts2env.protocol import ActionKind, Obs, TokenKind, Zone
from sts2env.sim_client import SimClient
from sts2rl.catalog import Catalog
from sts2rl.model import ModelConfig, PolicyValueNet, load_state
from sts2rl.potion_cards import PotionCards

VERSION = "v0.111.0"  # 公开 Defect 权重、ObsPort 的配套模拟器与内容目录
POTIONS = ("BLOCK_POTION", "FIRE_POTION", "EXPLOSIVE_AMPOULE", "ENERGY_POTION",
           "SWIFT_POTION", "STRENGTH_POTION", "FOCUS_POTION", "DEXTERITY_POTION")


@dataclass(frozen=True)
class Outcome:
    won: bool
    hp: int
    used: int
    steps: int


def same_visible(a: Obs, b: Obs):
    # 步数、公开状态、动作顺序及预览都要一致。抽牌堆位置等特权特征不参与。
    for key in ("header", "tok_ints", "tok_feats", "cand_ints", "cand_feats"):
        if not np.array_equal(getattr(a, key), getattr(b, key)):
            raise RuntimeError(f"step {a.steps}: 配对不一致 {key}")


def without_bottle(o: Obs, logits: np.ndarray, slot: int) -> int:
    """只屏蔽同一栏位，保留该瓶的占位和其他药水。"""
    kinds = o.cand_ints[:, 0]
    mask = np.isin(kinds, [ActionKind.USE_POTION, ActionKind.DISCARD_POTION])
    ids = np.flatnonzero(mask)
    mask[ids] = o.tok_feats[o.cand_ints[ids, 1], 0] == slot
    if mask.all():
        raise RuntimeError("没有可供暂缓的动作")
    return int(np.where(mask, -np.inf, logits).argmax())


def prefer_use(outcomes: dict[str, list[Outcome]], cost: float) -> bool:
    """先比存活场数，持平再比战后血量减耗药成本。平手不喝。"""
    def value(rows):
        return sum(r.won for r in rows), sum(r.hp - cost * r.used for r in rows if r.won)
    return value(outcomes["U"]) > max(value(outcomes["D"]), value(outcomes["B"]))


class Trial:
    def __init__(self, evaluator, cards, mirror, worlds, cost):
        self.ev, self.cards, self.mirror = evaluator, cards, mirror
        self.worlds, self.cost = worlds, cost

    def score(self, o: Obs) -> np.ndarray:
        logits, _ = self.ev.forward([o], [MODE_RUN])
        return logits[0, :o.num_actions].numpy()

    def rollout(self, o, first, blocked_slot=None):
        """首步执行指定动作，此后一直按冻结策略出手。"""
        used = 0
        while not o.done:
            if o.steps >= 200:
                raise RuntimeError("推演超过 200 步")
            if first is not None:
                j, first = first, None
            elif o.num_actions == 1 and blocked_slot is None:
                j = 0
            else:
                lg = self.score(o)
                j = int(lg.argmax()) if blocked_slot is None else without_bottle(o, lg, blocked_slot)
            used += int(o.cand_ints[j, 0] == ActionKind.USE_POTION)
            o = self.mirror.step(j)
        return Outcome(o.victory, o.hp, used, o.steps)

    def probe(self, seed, potion, prefix, o, use, defer):
        # 独立进程回放，不能让试探改写正式战斗的 RNG 或抽牌堆。
        sim = self.mirror
        copy = sim.potion_trial(seed, potion)
        for j in prefix:
            copy = sim.step(j)
        same_visible(o, copy)
        sim.save(0)
        return self.probe_saved(o, use, defer)

    def probe_saved(self, o, use, defer):
        """槽 0 存放当前决策，槽 1 临时存放同一个重采样未来。调用方需要自行恢复。"""
        sim = self.mirror
        slot = int(o.tok_feats[o.cand_ints[use, 1], 0])
        arms = {"U": [], "D": [], "B": []}
        for w in range(self.worlds):
            sim.load(0)
            root = sim.reseed(1000003 * (o.steps + 1) + w)
            same_visible(o, root)
            sim.save(1)
            now = self.rollout(root, use)
            restored = sim.load(1)
            same_visible(root, restored)
            later = self.rollout(restored, defer)
            # 单瓶实验中，D 到战斗结束都没用药时，B 每一步必然做出同一动作。
            held = later
            if later.used:
                restored = sim.load(1)
                same_visible(root, restored)
                held = self.rollout(restored, defer, slot)
            if now.used != 1 or held.used:
                raise RuntimeError("U / B 干预未按预期生效")
            arms["U"].append(now)
            arms["D"].append(later)
            arms["B"].append(held)
        accepted = prefer_use(arms, self.cost)
        return dict(step=o.steps, use=use, target=int(o.cand_ints[use, 2]), defer=defer, accepted=accepted,
                    **{k: [asdict(r) for r in v] for k, v in arms.items()})

    def play(self, sim, start, seed, potion, mode):
        o = sim.potion_trial(seed, potion)
        same_visible(start, o)
        actions, probes, used = [], [], 0
        while not o.done:
            if o.steps >= 200:
                raise RuntimeError("正式战斗超过 200 步")
            raw = self.score(o)
            base = j = int(raw.argmax())
            if mode != "baseline":
                j = int(self.cards.rerank(o, raw, self.score).argmax())
            if mode == "gated" and j != base:
                use = j if o.cand_ints[j, 0] == ActionKind.USE_POTION else base
                if o.cand_ints[use, 0] != ActionKind.USE_POTION:
                    raise RuntimeError("重评分改变了非药水之间的顺序")
                slot = int(o.tok_feats[o.cand_ints[use, 1], 0])
                defer = without_bottle(o, raw, slot)
                probe = self.probe(seed, potion, actions, o, use, defer)
                probes.append(probe)
                j = use if probe["accepted"] else defer
            used += int(o.cand_ints[j, 0] == ActionKind.USE_POTION)
            actions.append(j)
            o = sim.step(j)
        if used > 1 or sum(o.tok_ints[:, 0] == TokenKind.POTION) != 1 - used:
            raise RuntimeError("药水库存与使用次数不符")
        result = dict(**asdict(Outcome(o.victory, o.hp, used, o.steps)), actions=actions)
        if probes:
            result["probes"] = probes
        return result

    def pair(self, sim, seed, potion, vocab):
        start = sim.potion_trial(seed, potion)
        if not list(self.cards.views(start)):
            raise RuntimeError(f"{potion}: 首帧没有药水映射")
        enemies = [vocab[vid] for kind, vid, zone, *_ in start.tok_ints
                   if kind == TokenKind.CREATURE and zone == Zone.ENEMY]
        row = dict(seed=seed, potion=potion, start_hp=start.hp, enemies=enemies)
        for mode in ("baseline", "cards", "gated"):
            row[mode] = self.play(sim, start, seed, potion, mode)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--weight", type=float, default=0.85)
    parser.add_argument("--cost", type=float, default=3.0, help="示例保留价值，单位为 HP")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--potions", nargs="+", choices=POTIONS, default=POTIONS)
    args = parser.parse_args()
    if min(args.seeds, args.worlds) < 1 or not 0 <= args.cost < float("inf"):
        parser.error("种子数、未来数须为正数，成本须为非负有限数")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    blob = torch.load(args.ckpt, weights_only=True, map_location="cpu")
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"]), catalog_version=VERSION).eval()
    load_state(net, blob["state"], blob.get("content_names"))
    ev = ModelEvaluator(net, strip_priv=True)
    catalog = Catalog(VERSION)
    cards = PotionCards(catalog, args.weight)
    paths = dict(vocab=REPO / "engine/catalog/vocab.txt", tables=REPO / "engine/Sts2SimServe/ObsPort/sim_tables.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with SimClient(**paths) as sim, SimClient(**paths) as mirror, args.out.open("w", encoding="utf-8") as out:
        trial = Trial(ev, cards, mirror, args.worlds, args.cost)
        for potion in args.potions:
            rows = []
            for i in range(args.offset, args.offset + args.seeds):
                row = trial.pair(sim, f"POT{i:04d}", potion, catalog.vocab)
                rows.append(row)
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            print(potion, {mode: (sum(r[mode]["won"] for r in rows), sum(r[mode]["hp"] for r in rows),
                                  sum(r[mode]["used"] for r in rows)) for mode in ("baseline", "cards", "gated")},
                  "probes", sum(len(r["gated"].get("probes", [])) for r in rows), flush=True)


if __name__ == "__main__":
    main()
