"""Slot identity, paired regret, and optional live simulator checks."""
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from potion_collect_v3 import (
    Agent, CombatLimit, FAIRY, PATHS, Scenario, SimClient, active, bottles, masks, options,
    rollout, same_visible, scenarios, start, T,
)
from potion_eval_v3 import bottle_matrix, plan_at, probe, regrets, timed_fight
from sts2env.protocol import ActionKind

FIRE = "FIRE_POTION"
BLOCK = "BLOCK_POTION"


class DecisionTests(unittest.TestCase):
    def test_matrix(self):
        cases = list(bottle_matrix(1))
        self.assertEqual(len({c.seed for c in cases}), 72)
        self.assertEqual(len({c.potions for c in cases}), 72)
        self.assertEqual(sum(len(c.potions) == 1 for c in cases), 8)

    def test_regret_both_directions(self):
        q = {"00": 0.60, "01": 0.72, "10": 0.65, "11": 0.68}
        r = regrets(q, (0, 1))
        self.assertEqual(r["plan"], "01")
        self.assertAlmostEqual(r["regret"]["00"], .12)
        self.assertAlmostEqual(r["slots"][1]["hold"], .12)
        self.assertAlmostEqual(r["slots"][0]["use"], .04)
        self.assertEqual(r["slots"][0]["hold"], 0)
        self.assertEqual(regrets(dict.fromkeys(q, .9), (0, 1))["plan"], "00")

    def test_physical_mask(self):
        self.assertEqual(masks({}, 3), ["000"])
        self.assertEqual(masks({1, 3}, 4), ["0000", "0001", "0100", "0101"])
        self.assertEqual(len(masks(range(6), 6)), 64)
        self.assertEqual(len(masks(range(9), 9)), 512)
        with self.assertRaises(ValueError):
            masks([4], 4)

    def test_no_overlap(self):
        seen = set()
        for split in ("train", "valid", "test"):
            cases = list(scenarios(split, 4))
            self.assertEqual({c.capacity for c in cases}, {2, 3, 4})
            self.assertTrue(any(c.belt and len(c.potions) == 4 and None not in c.potions
                                and FAIRY not in c.potions for c in cases))
            for c in cases:
                self.assertNotIn(c.seed, seen)
                seen.add(c.seed)

    def test_timeout_replaces_the_entire_paired_world(self):
        agent, root, model = Mock(), Mock(steps=0), Mock()
        model.score.side_effect = lambda context, end: end
        retries = []
        # Even the completed first candidate of the aborted world must be discarded.
        with patch("potion_eval_v3.same_visible"), patch(
            "potion_eval_v3.rollout", side_effect=[1., CombatLimit(), .3, .4, .5, .8]
        ):
            q = probe(agent, root, {}, {"0": ("0", None), "1": ("1", None)},
                      {}, model, 2, 0, retries)
        self.assertEqual(retries, [0])
        self.assertAlmostEqual(q["0"], .4)
        self.assertAlmostEqual(q["1"], .6)
        self.assertEqual(agent.sim.reseed.call_count, 3)


@unittest.skipUnless(os.environ.get("POTION_CKPT"), "set POTION_CKPT for simulation")
class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = SimClient(**PATHS)
        cls.addClassCleanup(cls.sim.close)
        cls.agent = Agent(cls.sim, Path(os.environ["POTION_CKPT"]))

    def fixture(self, size, pots, belt=False):
        c = Scenario("V3CHECK", 1, "monster", False, 45, pots, .4, 0, 0, size, belt)
        return start(self.agent, c)

    def test_slots_and_gaps(self):
        for n in [1, 2, 3, 4, 5, 6, 9]:
            pots = [BLOCK if k % 2 == 0 or k == n - 1 else None for k in range(n)]
            o = self.fixture(n, tuple(pots), n == 4)
            self.assertEqual("RELIC.POTION_BELT" in [self.agent.vocab[t[1]] for t in o.tok_ints
                                                     if t[0] == T.RELIC], n == 4)
            slots = active(self.agent, o)
            uses, _ = options(o, self.agent.raw(o))
            self.assertEqual(uses.keys(), slots.keys())
            self.sim.save(0)
            for i in slots:
                same_visible(o, self.sim.load(0))
                new = self.sim.step(uses[i][0])
                self.assertEqual(bottles(self.agent, new), {k: BLOCK for k in slots if k != i})
                self.sim.save(1)
                same_visible(new, self.sim.load(1))

    def test_keep_and_consume_duplicate(self):
        root = self.fixture(4, (FAIRY, FIRE, None, FIRE), True)
        slots = active(self.agent, root)
        self.assertEqual(slots, {1: FIRE, 3: FIRE})
        self.sim.save(0)
        keep = rollout(self.agent, root, slots, "0000")
        self.assertEqual(keep["used"], 0)
        self.assertEqual(keep["inv"].count(FIRE), 2)
        one = rollout(self.agent, self.sim.load(0), slots, "0001")
        self.assertEqual([a[0] for a in one["actions"]], [3])
        self.assertEqual(one["inv"].count(FIRE), 1)

    def test_masked_ppo_all_allowed_matches_native(self):
        root = self.fixture(4, (FIRE, "FOCUS_POTION", None, FIRE), True)
        self.sim.save(2)
        expected = self.agent.finish(root)
        with patch("potion_eval_v3.probe", side_effect=AssertionError):
            end, trace = timed_fight(self.agent, self.sim.load(2), {}, None,
                                     {"plan": "1101"}, 1, 0, masked_ppo=True)
        self.assertEqual({k: end[k] for k in expected}, expected)
        self.assertFalse(trace["timings"])

    def test_masked_ppo_no_forced_drink(self):
        root = self.fixture(4, (FIRE, "FOCUS_POTION", None, FIRE), True)
        original = self.agent.raw
        def prefer_blocked(o):
            raw = original(o).copy()
            uses, _ = options(o, raw)
            for slot, ids in uses.items():
                raw[ids] = {0: 2000, 1: -1000, 3: 1000}[slot]
            return raw
        with patch.object(self.agent, "raw", side_effect=prefer_blocked):
            end, trace = timed_fight(self.agent, root, {}, None, {"plan": "0101"},
                                     1, 0, masked_ppo=True)
        self.assertEqual([a[0] for a in end["actions"]], [3])
        self.assertEqual(trace["timings"][0]["blocked_slot"], 0)

    def test_cards_respect_mask_and_immediate_priority(self):
        root = self.fixture(4, (FIRE, "FOCUS_POTION", None, FIRE), True)
        cards = Mock()
        def prefer_fire(o, raw, score):
            mixed = raw.copy()
            uses, _ = options(o, raw)
            mixed[uses[0]] = 2000
            mixed[uses[3]] = 1000
            return mixed
        cards.rerank.side_effect = prefer_fire
        with patch("potion_eval_v3.probe", side_effect=AssertionError):
            end, trace = timed_fight(self.agent, root, {}, None, {"plan": "0101"},
                                     1, 0, cards=cards)
        self.assertEqual([(a[0], a[2]) for a in end["actions"]], [(1, 0), (3, 1)])
        self.assertEqual(trace["timings"][0]["slots"], [3])

    def test_second_turn_all_masks(self):
        # Force high use scores to test permissions independently of model preference.
        root = self.fixture(2, (FIRE, FIRE))
        end = next(i for i, a in enumerate(root.cand_ints) if a[0] == ActionKind.END_TURN)
        root = self.sim.step(end)
        self.assertEqual(int(root.tok_feats[0, 9]), 2)
        self.sim.save(2)
        def prefer_use(o, raw, score):
            mixed = raw.copy()
            mixed[o.cand_ints[:, 0] == ActionKind.USE_POTION] = 1000
            return mixed
        cards = Mock()
        cards.rerank.side_effect = prefer_use
        for mask in ("00", "01", "10", "11"):
            for mode in (cards, None):
                with patch("potion_eval_v3.probe", side_effect=lambda *a, **kw:
                           {j: int(p > 0) for p, j in enumerate(a[3])}):
                    result, trace = timed_fight(self.agent, self.sim.load(2), {}, None,
                                                {"plan": mask}, 1, 0, cards=mode)
                self.assertEqual(sorted(a[0] for a in result["actions"]),
                                 [i for i, b in enumerate(mask) if b == "1"])
                self.assertEqual([t["turn"] for t in trace["timings"]], [2] * mask.count("1"))

    def test_probes_and_greedy_wait(self):
        o = self.fixture(3, (None, None, FIRE))
        slots = active(self.agent, o)
        model = Mock()
        model.score.return_value = .8
        with patch.object(self.sim, "reseed", wraps=self.sim.reseed) as draws:
            selected = plan_at(self.agent, o, slots, {}, model, 2)
            self.assertEqual(selected["plan"], "000")
            self.assertEqual(draws.call_count, 2)
            self.assertEqual(model.score.call_count, 4)
        same_visible(o, self.sim.load(0))
        end, trace = timed_fight(self.agent, o, {}, model, {"plan": "001"}, 1, 0)
        self.assertTrue(trace["timings"])
        self.assertEqual(end["used"], 0)
        for window in trace["timings"]:
            self.assertEqual(window["wait"], window["action"])

    def test_error_restores_root(self):
        root = self.fixture(2, (FIRE,))
        with patch("potion_eval_v3.rollout", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                probe(self.agent, root, {0: FIRE}, {"10": ("10", None)}, {}, None, 1, 0)
        same_visible(root, self.sim.load(0))


if __name__ == "__main__":
    unittest.main()
