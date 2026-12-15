"""Test fixed cohort selection, exact paired deltas and robustness criteria."""

import unittest

import numpy as np
from potion_act_stats import paired_ci
from potion_stability import ARMS, PRIMARY, SECONDARY, assess, flat


def sample(i, wins):
    row = {"seed": f"V4E{i:06d}", "worlds": 2, "errors": {}}
    for key, v in zip(ARMS, wins, strict=True):
        if v is None:
            row[key] = None
            row["errors"][key] = "limit"
        else:
            row[key] = {
                "won": bool(v),
                "floor": 47 if v else 34,
                "act": 3,
                "plans": [],
                "steps": 30,
                "used": [[16, 2, "p"], [17, 7, "q"]],
            }
    return row


class StabilityTests(unittest.TestCase):
    def test_strong_gain_and_paired_bootstrap(self):
        rows = [sample(i, (0, 1, i % 2)) for i in range(16)]
        d = assess(rows, block=2)
        self.assertEqual(len(PRIMARY), 2)
        self.assertEqual(set(SECONDARY), {("ABC", "v4")})
        a = d["primary"]["v4-ppo"]
        self.assertEqual(a["positive_blocks"], 8)
        self.assertTrue(a["stable_gain"])
        self.assertAlmostEqual(a["holm_p"], 4 / 2**16)
        self.assertEqual(a["ci95"]["win_rate"], [1.0, 1.0])
        self.assertEqual(d["arms"]["ppo"]["early_uses"], 16)
        x = np.array([[i % 2] for i in range(16)])
        np.testing.assert_allclose(
            d["primary"]["ABC-ppo"]["ci95"]["win_rate"], paired_ci(x)[:, 0]
        )
        self.assertFalse(d["secondary"]["ABC-v4"]["stable_gain"])

    def test_all_missing_assignments_and_available_pairs(self):
        rows = [
            sample(0, (1, None, 0)),
            sample(1, (0, 1, 1)),
            sample(2, (0, 1, None)),
            sample(3, (1, 1, 1)),
        ]
        d = assess(rows, block=1)
        a = d["primary"]["v4-ppo"]
        self.assertEqual(d["complete"], 2)
        self.assertEqual(a["pairwise"]["n"], 3)
        self.assertEqual(a["pairwise"]["delta"], 2 / 3)
        self.assertEqual(a["missing_bounds"], [0.25, 0.5])
        self.assertEqual(d["all_attempts"]["v4"]["unresolved"], 1)
        self.assertEqual(flat(rows[0])["v4_won"], "")
        self.assertEqual(flat(rows[0])["ppo_early_uses"], 1)

    def test_first_half_only_cannot_qualify(self):
        rows = [sample(i, (0, i < 16, 0)) for i in range(32)]
        a = assess(rows, block=4)["primary"]["v4-ppo"]
        self.assertLess(a["holm_p"], 0.05)
        self.assertFalse(a["stable_gain"])
        self.assertEqual(a["halves"][1]["delta"], 0.0)
        self.assertEqual(len(a["omitted"]), 8)
        with self.assertRaises(ValueError):
            assess(rows[:31], block=4)


if __name__ == "__main__":
    unittest.main()
