"""Search, paired sampling, and real-run boundary checks."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from potion_search_v4 import Search, alternatives, boundary, restricted, same_root, select
from sts2env.protocol import ActionKind as A, DecisionKind as D, Obs, TokenKind as T, Zone


def root():
    h = np.zeros(34, dtype=np.int32)
    h[[1, 3, 7, 11]] = [D.COMBAT, 4, 7, 1]
    tok = np.zeros((3, 5), dtype=int)
    tok[1:, 1] = 24
    feats = np.zeros((3, 30))
    feats[:, 0] = [0, 1, 3]
    feats[0, 11] = 4
    actions = np.array([[A.END_TURN, 0], [A.USE_POTION, 1],
                        [A.USE_POTION, 2], [A.USE_POTION, 2]])
    return Obs(h, tok, feats, np.zeros((3, 2)), actions, np.zeros((4, 20)))


class SearchTests(unittest.TestCase):
    def test_slot_identity_targets_and_native_ties(self):
        o, raw = root(), np.array([1., 4., 2., 3.])
        arms = alternatives(o, raw)
        self.assertEqual(set(arms), {"ppo", "0000", "0001", "0100", "now:3"})
        self.assertEqual(arms["now:3"][1], 3)
        self.assertEqual(restricted(o, raw, arms["0001"][0]), 3)
        self.assertEqual(restricted(o, raw, arms["0000"][0]), 0)
        self.assertEqual(select([dict(ppo=.4, hold=.4)])["choice"], "ppo")

    def test_paired_regret(self):
        decision = select([dict(ppo=0., hold=.4), dict(ppo=.6, hold=.4)])
        self.assertEqual(decision["choice"], "hold")
        self.assertAlmostEqual(decision["regret"]["ppo"], .1)
        self.assertAlmostEqual(decision["paired_se"], .3)

    def test_resampling_is_paired_and_stops_before_rewards(self):
        o = root()
        sim = Mock()
        sim.start.return_value = o
        sim.step.return_value = SimpleNamespace(done=False, in_combat=False, num_actions=2, stuck=False)
        value = Mock()
        value.score.return_value = .4
        search = Search(None, sim, value, 2)
        result = search.probe(o, "a", [1], {"ppo": ({}, 1), "now:3": ({}, 3)})
        samples = [x.args[-1] for x in sim.start.call_args_list]
        self.assertEqual(samples[::2], samples[1::2])
        self.assertNotEqual(samples[0], samples[2])
        self.assertEqual(result["choice"], "ppo")
        self.assertEqual(value.score.call_count, 4)
        self.assertEqual(sim.step.call_count, 4)

    def test_replay_mismatch_aborts_pair(self):
        a, b = root(), root()
        b.header[12:15] = 92
        self.assertTrue(same_root(a, b))
        b.tok_feats[0, 4] = 1
        sim = Mock()
        sim.start.return_value = b
        result = Search(None, sim, None, 2).probe(a, "s", [], {"ppo": ({}, 1)})
        self.assertEqual(result["fallback"], "root_mismatch")
        sim.step.assert_not_called()

    def test_boundary_next_boss(self):
        a, b = root(), root()
        self.assertFalse(boundary(a, b))
        b.header[7] += 1
        self.assertTrue(boundary(a, b))

    def test_draw_pile_permutation_keeps_all_visible_attributes(self):
        a, b = root(), root()
        for o in (a, b):
            o.cand_ints[:, 1] = 0
            o.tok_ints[1:, 0] = T.CARD
            o.tok_ints[1:, 2] = Zone.DRAW
            o.tok_ints[1, 4] = 647
        b.tok_ints[1:] = b.tok_ints[[2, 1]]
        b.tok_feats[1:] = b.tok_feats[[2, 1]]
        self.assertTrue(same_root(a, b))
        b.tok_ints[2, 4] = 0
        self.assertFalse(same_root(a, b))
        b.tok_ints[2, 4] = 647
        a.cand_ints[1, 1] = b.cand_ints[1, 1] = 1
        self.assertFalse(same_root(a, b))


if __name__ == "__main__":
    unittest.main()
