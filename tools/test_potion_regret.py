"""Counterfactual estimator checks, including reference isolation and noisy pairing."""
from copy import deepcopy
from unittest import TestCase, main

import numpy as np
from potion_eval_v3 import DEFAULT_WORLDS, means, paired_error, regrets
from potion_fit_regret import diagnostics
from potion_regret_report import evaluate, losses, summary


class RegretTests(TestCase):
    def test_paired_se_cancels_shared_noise(self):
        draws = [{"0": -1, "1": 0}, {"0": 1, "1": 2}]
        self.assertEqual(paired_error(draws, "1", "0"), 0)
        self.assertIsNone(paired_error(draws[:1], "1", "0"))
        draws[0]["1"] = -2
        self.assertAlmostEqual(paired_error(draws, "1", "0"), 1)
        result = regrets(means(draws), [0], draws)
        self.assertEqual(result["plan"], "0")
        self.assertEqual(result["slots"][0]["paired_se"], 1)
        self.assertEqual(result["slots"][0]["delta"], 0)

    def test_average_before_max(self):
        draws = [{"0": 0, "1": 1}, {"0": 1, "1": 0}]
        result = regrets(means(draws), [0], draws)
        self.assertEqual(result["regret"], {"0": 0, "1": 0})
        self.assertEqual(result["worlds"], 2)
        for bad in [[], [{"0": 1}, {"1": 1}], [{}]]:
            with self.assertRaises(ValueError):
                means(bad)

    def test_loss_and_rank_are_distinct(self):
        ref = [{"0": 0., "1": 1.}] * 4
        half = losses([{"0": .5, "1": 1.}] * 8, ref, [0])
        self.assertAlmostEqual(half["chosen_loss"], 0.)
        self.assertAlmostEqual(half["regret_rmse"] ** .5, .5 / 2**.5)
        miss = losses([{"0": 1., "1": 0.}] * 2, ref, [0])
        self.assertEqual(miss["chosen_loss"], 1.)
        self.assertEqual(miss["slot_agreement"], 0.)
        case = {"act": 1, "room": "monster"}
        result = summary([(case, {2: miss, 4: miss, 8: half})])
        self.assertEqual(result["paired_8_minus_2"]["chosen_loss"]["ci95"], [-1., -1.])

    def test_no_reference_leak(self):
        class Dummy:
            def score(self, context, arm):
                if "seed" in context or "offer" in context or "last" in arm:
                    raise AssertionError("hidden outcome")
                return arm["score"]
        case = dict(seed="RG00000", act=1, room="elite", second=False,
                    variant=0, capacity=3, odds=.4, potions=[None, "FIRE_POTION"])
        arms = {"000": {"last": {"won": True, "hp": 45}}, "010": {"last": {"won": False, "hp": 0}}}
        row = dict(case=case, samples=[{"000": {"score": .25}, "010": {"score": .5}}] * 8,
                   reference=[dict(arms=arms)] * 4, reference_phase=1000)
        a = evaluate(row, Dummy())
        other = deepcopy(row)
        other["reference"][0]["arms"]["010"]["last"].update(won=True, hp=75)
        b = evaluate(other, Dummy())
        for k in a:
            self.assertEqual(a[k]["plan"], b[k]["plan"])
            self.assertEqual(a[k]["hold_regret"], b[k]["hold_regret"])
            self.assertNotEqual(a[k]["chosen_loss"], b[k]["chosen_loss"])
        del row["samples"][0]["000"]
        with self.assertRaises(ValueError):
            evaluate(row, Dummy())

    def test_seed_weight_not_mask_weight(self):
        pred = np.array([0., 1., 1., 1., 1., 1.])
        target = np.ones(6)
        d = diagnostics(pred, target, np.array([2, 4]))
        self.assertAlmostEqual(d["regret_rmse"], .5)
        self.assertEqual(d["selected_loss"], 0)
        self.assertEqual(DEFAULT_WORLDS, 8)


if __name__ == "__main__":
    main()
