"""Checks for matched potion interventions and outcome handling."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from potion_collect_cf import Point, UnresolvedRun, branch, collect
from test_potion_v4 import root


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.point = Point(root(), 2, 1, 24, 1, 0)
        self.agent = Mock()
        self.agent.raw.return_value = np.array([1., 3., 2., 0.])
        self.env = Mock()
        self.env.request.return_value = root()

    def play(self, use):
        return branch(self.env, self.agent, "s", [3, 1, 0], self.point, use)

    def test_protect_one_duplicate_then_restore_native_ppo(self):
        next_fight, end = root(), root()
        next_fight.header[7] += 1
        end.header[4] = 1
        end.header[5] = 1
        self.env.step.side_effect = [next_fight, end]
        with patch("potion_collect_cf.features", return_value=[.3]) as feats:
            result = self.play(False)
            feats.assert_called_once_with(next_fight)
        self.assertEqual([c.args[0] for c in self.env.step.call_args_list], [2, 1])
        self.assertFalse(result["used"])
        self.assertTrue(result["won"])
        req = self.env.request.call_args.args[0]
        self.assertEqual(req["replay"], [3, 1])
        self.assertNotIn("reseed", req)

    def test_force_preserves_target_and_terminal_result(self):
        end = root()
        end.header[4] = 1
        self.env.step.return_value = end
        result = self.play(True)
        self.env.step.assert_called_once_with(self.point.action)
        self.assertTrue(result["used"])
        self.assertFalse(result["won"])
        self.assertIsNone(result["state"])

    def test_mismatched_prefix_never_becomes_a_loss(self):
        self.env.request.return_value.header[8] += 5
        with self.assertRaises(UnresolvedRun):
            self.play(True)
        self.env.step.assert_not_called()

    def test_stuck_arm_excludes_entire_pair(self):
        end = dict(done=True, won=True, floor=47, steps=760)
        with patch("potion_collect_cf.baseline", return_value=([self.point], [1, 0], end)), \
                patch("potion_collect_cf.branch", side_effect=UnresolvedRun("stuck")):
            row = collect(self.env, self.agent, "s")
        self.assertFalse(row["cases"])
        self.assertEqual(row["excluded"], [{"step": 2, "reason": "stuck"}])


if __name__ == "__main__":
    unittest.main()
