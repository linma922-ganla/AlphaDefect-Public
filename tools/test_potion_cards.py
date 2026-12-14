"""不需要游戏、模拟器或模型权重。python tools/test_potion_cards.py"""
import copy
import os
import unittest

import numpy as np

from potion_trial import REPO, VERSION, Outcome, prefer_use, same_visible, without_bottle
from sts2env.protocol import ActionKind, DecisionKind, Obs, TokenKind, Zone
from sts2env.sim_client import SimClient
from sts2rl.catalog import Catalog
from sts2rl.potion_cards import PotionCards, RESCALED, SAME_EFFECT


class PotionCardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog("v0.113.1")
        cls.cards = PotionCards(cls.catalog)

    def obs(self, potion):
        p = self.catalog.entities["POTION." + potion]
        targets = {"AnyPlayer": [1], "AnyEnemy": [2, 3], "AllEnemies": [-1], "Self": [1]}[p["target"]]
        h = np.zeros(34, np.int32)
        h[[0, 1, 2, 3, 8, 11]] = 19, DecisionKind.COMBAT, 5, len(targets) + 1, 60, 1
        ti = np.array([[1, 0, 0, -1, 0], [2, 0, 1, -1, 0], [2, 0, 2, -1, 0], [2, 0, 2, -1, 0],
                       [6, p["id"], 1, -1, 0]], np.int32)
        tf = np.zeros((5, 30), np.float32)
        tf[1, [0, 2, 5]] = 60, 7, 1
        tf[2, [0, 2]] = 17, 3
        tf[3, [0, 2]] = 17, 4
        tf[4, 0:2] = 1, 1
        ci = np.array([[3, 4, t, 0, 0] for t in targets] + [[1, -1, -1, 0, 0]], np.int32)
        cf = np.zeros((len(ci), 20), np.float32)
        cf[:, 10:12] = 15, 45
        return Obs(h, ti, tf, np.zeros((5, 2), np.float32), ci, cf)

    def test_coverage_and_versions(self):
        self.assertEqual(len(PotionCards(Catalog("v0.111.0")).pairs), 29)
        self.assertEqual(len(self.cards.pairs), 31)
        for p, card in (SAME_EFFECT | RESCALED).items():
            with self.subTest(potion=p):
                o = self.obs(p)
                original = copy.deepcopy(o)
                ids, view = next(self.cards.views(o))
                self.assertEqual(len(ids), o.num_actions - 1)
                self.assertEqual(view.tok_ints[4].tolist(),
                                 [TokenKind.CARD, self.catalog.entities["CARD." + card.rstrip("+")]["id"], Zone.HAND, -1, 0])
                self.assertEqual(view.tok_feats[4, :5].tolist(), [0, 0, -1, card.endswith("+"), 1])
                self.assertTrue(np.all(view.cand_ints[ids, 0] == ActionKind.PLAY_CARD))
                same_visible(o, original)

    def test_block_preview_and_self_target(self):
        o = self.obs("BLOCK_POTION")
        o.cand_feats[0, 8:12] = 12, 0, 3, 57
        _, v = next(self.cards.views(o))
        self.assertEqual(v.tok_feats[4, [6, 17]].tolist(), [12, 12])
        self.assertEqual(v.cand_feats[0, 8:12].tolist(), [12, 0, 3, 57])
        self.assertEqual((o.cand_ints[0, 2], v.cand_ints[0, 2]), (1, -1))
        _, v = next(self.cards.views(self.obs("FORTIFIER")))
        self.assertEqual(v.cand_feats[0, 8:12].tolist(), [14, 0, 1, 59])

    def test_direct_damage_and_target(self):
        o = self.obs("FIRE_POTION")
        _, v = next(self.cards.views(o))
        self.assertEqual(v.cand_feats[:2, 4:8].tolist(), [[20, 1, 20, 1], [20, 1, 20, 0]])
        self.assertEqual(v.cand_ints[:2, 2].tolist(), [2, 3])
        _, aoe = next(self.cards.views(self.obs("EXPLOSIVE_AMPOULE")))
        self.assertEqual(aoe.tok_feats[4, 16], 10)
        self.assertEqual(aoe.cand_ints[0, 2], -1)
        self.assertFalse(aoe.cand_feats[0, 4:8].any())

    def test_blend_uses_relative_scores_and_executes_original(self):
        o = self.obs("FIRE_POTION")
        raw = np.array([-4., -3., 1.])
        mixed = self.cards.rerank(o, raw, lambda _: np.array([100., 105., 102.]))
        np.testing.assert_allclose(mixed, [-1.45, 2.95, 1.])
        self.assertEqual(o.cand_ints[mixed.argmax(), :3].tolist(), [ActionKind.USE_POTION, 4, 3])
        self.assertEqual(raw.tolist(), [-4., -3., 1.])

    def test_fallback_never_calls_shadow(self):
        for p in ("FAIRY_IN_A_BOTTLE", "ENTROPIC_BREW", "POWER_POTION"):
            self.assertFalse(list(self.cards.views(self.obs(p))))
        o = self.obs("BLOCK_POTION")
        raw = np.array([-1., 0.])
        self.assertIs(PotionCards(self.catalog, 0).rerank(o, raw, self.fail), raw)
        o.header[0] = 29
        np.testing.assert_equal(self.cards.rerank(o, raw, self.fail), raw)
        o.header[0] = 19
        o.header[1] = DecisionKind.CARD_SELECT
        self.assertFalse(list(self.cards.views(o)))

    def test_mask_specific_slot_and_discard(self):
        o = self.obs("FIRE_POTION")
        o.tok_feats[0, 0] = 0
        o.tok_ints[0] = o.tok_ints[4]
        o.cand_ints = np.vstack([o.cand_ints, [4, 4, -1, 0, 0], [3, 0, 2, 0, 0]])
        o.header[3] = len(o.cand_ints)
        self.assertEqual(without_bottle(o, np.array([8, 9, 0, 7, 1]), 1), 4)

    def test_survival_before_cost_and_tie_defers(self):
        use = Outcome(True, 65, 1, 10)
        keep = Outcome(True, 62, 0, 10)
        arms = {"U": [use], "D": [keep], "B": [keep]}
        self.assertFalse(prefer_use(arms, 3))
        self.assertTrue(prefer_use(arms, 2))
        arms["U"] = [Outcome(True, 1, 1, 10)]
        arms["D"] = arms["B"] = [Outcome(False, 0, 0, 10)]
        self.assertTrue(prefer_use(arms, 20))

    @unittest.skipUnless(os.getenv("POTION_SIM_TEST") == "1", "需要 WithObs 版 Sts2SimServe")
    def test_sim_execution_and_replay(self):
        cards = PotionCards(Catalog(VERSION))
        with SimClient(vocab=REPO / "engine/catalog/vocab.txt",
                       tables=REPO / "engine/Sts2SimServe/ObsPort/sim_tables.json") as sim:
            for potion, _, _ in cards.pairs.values():
                name = potion["key"].removeprefix("POTION.")
                with self.subTest(potion=name):
                    o = sim.potion_trial("POT0000", name)
                    ids, _ = next(cards.views(o))
                    self.assertEqual(len(ids), 2 if potion["target"] == "AnyEnemy" else 1)
                    before = sim.state()
                    sim.save(1)
                    for i, j in enumerate(ids):
                        sim.load(1)
                        after = sim.step(j)
                        state = sim.state()
                        self.assertFalse(any(state["potions"]))
                        self.assertEqual(state["energy"] - before["energy"], potion["vars"].get("Energy", 0))
                        if name == "BLOCK_POTION":
                            self.assertEqual(state["player"]["block"], 12)
                        if name in ("FIRE_POTION", "EXPLOSIVE_AMPOULE"):
                            expected = [10, 10] if name == "EXPLOSIVE_AMPOULE" else [20 if k == i else 0 for k in range(2)]
                            self.assertEqual([a["hp"] - b["hp"] for a, b in zip(before["enemies"], state["enemies"])], expected)
                        sim.load(1)
                        same_visible(after, sim.step(j))


if __name__ == "__main__":
    unittest.main()
