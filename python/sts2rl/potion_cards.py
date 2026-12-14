"""格式 19 的可选药水重评分。只在推理副本里借用卡牌表示，执行仍用原候选下标。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone
from .catalog import Catalog

# 只类比主要效果，不继承能耗、卡牌触发、附魔或真实打牌动作。+ 表示升级版。
SAME_EFFECT = {
    "STRENGTH_POTION": "INFLAME", "DEXTERITY_POTION": "FOOTWORK", "FYSH_OIL": "PROWESS",
    "FOCUS_POTION": "DEFRAGMENT+", "FLEX_POTION": "FEEDING_FRENZY", "ENERGY_POTION": "PRODUCTION",
    "SWIFT_POTION": "SKIM", "CURE_ALL": "ADRENALINE", "VULNERABLE_POTION": "TREMBLE",
    "LUCKY_TONIC": "BUFFER", "GHOST_IN_A_JAR": "APPARITION", "LIQUID_BRONZE": "CALTROPS",
    "POTION_OF_CAPACITY": "CAPACITOR", "STAR_POTION": "VENERATE+", "DROPLET_OF_PRECOGNITION": "WISH",
}
RESCALED = {
    "BLOCK_POTION": "LEAP+", "FIRE_POTION": "STRIKE_DEFECT", "POTION_SHAPED_ROCK": "STRIKE_DEFECT",
    "EXPLOSIVE_AMPOULE": "DRAMATIC_ENTRANCE", "SHIP_IN_A_BOTTLE": "DODGE_AND_ROLL",
    "FORTIFIER": "ENTRENCH", "HEART_OF_IRON": "STONE_ARMOR", "SPEED_POTION": "ANTICIPATE",
    "POISON_POTION": "DEADLY_POISON", "POTION_OF_DOOM": "DEATH", "SHACKLING_POTION": "PIERCING_WAIL",
    "POTION_OF_BINDING": "SHOCKWAVE", "BOTTLED_POTENTIAL": "REBOOT", "KINGS_COURAGE": "THE_SMITH",
    "BONE_BREW": "BODYGUARD", "PRECISION_POTION": "NOCK",
}


class PotionCards:
    """只为词表和版本目录中同时存在的配对构造视图。其他药水保留原分数。"""

    def __init__(self, catalog: Catalog, weight: float = 0.85):
        if not 0 <= weight <= 1:
            raise ValueError("weight 必须在 [0, 1]")
        self.weight = weight
        self.pairs = {}
        for name, analog in (SAME_EFFECT | RESCALED).items():
            potion = catalog.entities.get("POTION." + name)
            card = catalog.entities.get("CARD." + analog.rstrip("+"))
            if potion and card:
                self.pairs[potion["id"]] = (potion, card["id"], analog.endswith("+"))

    def views(self, o: Obs):
        """每瓶一份副本，该瓶的多个合法目标共享它。格式约定见 ObsPort/Observation.cs。"""
        if o.header[0] != 19 or o.decision != DecisionKind.COMBAT or not o.in_combat:
            return
        ci, ti = o.cand_ints, o.tok_ints
        uses = np.flatnonzero(ci[:, 0] == ActionKind.USE_POTION)
        for a in np.unique(ci[uses, 1]):
            if not 0 <= a < len(ti) or ti[a, 0] != TokenKind.POTION or ti[a, 2] != Zone.ALLY:
                continue
            pair = self.pairs.get(ti[a, 1])
            if pair is None:
                continue
            potion, card_id, upgraded = pair
            ids = uses[ci[uses, 1] == a]
            targets = ci[ids, 2]
            enemy = potion["target"] == "AnyEnemy"
            if enemy or potion["target"] == "AnyPlayer":
                zone = Zone.ENEMY if enemy else Zone.ALLY
                if any(not 0 <= t < len(ti) or ti[t, 0] != TokenKind.CREATURE or ti[t, 2] != zone for t in targets):
                    continue
                if not enemy and (len(ids) != 1 or o.tok_feats[targets[0], 5] != 1):
                    continue  # 只支持单人自身目标，不能把给队友的药视作给自己
            elif potion["target"] != "AllEnemies" or np.any(targets != -1):
                continue

            v = replace(o, tok_ints=ti.copy(), tok_feats=o.tok_feats.copy(),
                        cand_ints=ci.copy(), cand_feats=o.cand_feats.copy())
            v.tok_ints[a] = TokenKind.CARD, card_id, Zone.HAND, -1, 0
            f = v.tok_feats[a]
            f.fill(0)
            f[2:5] = -1, upgraded, 1  # 无星费、升级标志、可用。能量费用为 0
            values = potion["vars"]
            damage, block = values.get("Damage", 0), values.get("Block", 0)
            if potion["key"] == "POTION.FORTIFIER":
                block = 2 * o.tok_feats[targets[0], 2]
            f[5] = f[16] = damage
            f[6] = f[17] = block
            other = [n for key, n in values.items() if key not in ("Damage", "Block")]
            f[7:7 + len(other)] = other
            v.cand_ints[ids, 0] = ActionKind.PLAY_CARD
            if not enemy:
                v.cand_ints[ids, 2] = -1  # 自用牌无显式目标；真实药水仍指向玩家
            if enemy and damage:
                # 格式 19 只给单体出牌预览。无力量/易伤乘区，击杀位只近似比较生命和格挡。
                for j, t in zip(ids, targets):
                    hp, _, shield = o.tok_feats[t, :3]
                    v.cand_feats[j, 4:8] = damage, 1, damage, damage >= hp + shield
            if block:
                # 绝大多数格挡药水本来就有 [8]。仅用差额估计动态格挡，不重复加。
                delta = block - o.cand_feats[ids, 8]
                v.cand_feats[ids, 8] = block
                v.cand_feats[ids, 10] = np.maximum(0, o.cand_feats[ids, 10] - delta)
                v.cand_feats[ids, 11] = o.hp - v.cand_feats[ids, 10]
            yield ids, v

    def rerank(self, o: Obs, logits: np.ndarray, score: Callable[[Obs], np.ndarray]) -> np.ndarray:
        """按相对于最佳非药水候选的 logit 差混合。score 只读，返回一维未归一化分数。"""
        if self.weight == 0:
            return logits
        ordinary = ~np.isin(o.cand_ints[:, 0], [ActionKind.USE_POTION, ActionKind.DISCARD_POTION])
        if not ordinary.any():
            return logits
        out = logits.copy()
        for ids, view in self.views(o):
            shadow = score(view)
            aligned = shadow[ids] - shadow[ordinary].max() + logits[ordinary].max()
            out[ids] = (1 - self.weight) * logits[ids] + self.weight * aligned
        return out
