"""Regression checks for act targets, healing, shared search and seed-level inference."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from potion_act_batch import SharedSearch
from potion_act_fit import ARMS, MODELS, ROOT, WEIGHTS, ActValue, carry, past
from potion_act_stats import (
    COLUMNS,
    effects,
    factor_pairs,
    first_difference,
    holm,
    metrics,
    summarize,
)
from potion_search_v4 import Search
from sts2rl.potion_v4_value import NAMES, features
from test_potion_v4 import root
from test_potion_v4_value import observation


def load(arm):
    path = ROOT / f"experiments/potion_v42/fit/{MODELS[arm]}.json"
    return ActValue(arm, json.loads(path.read_text()))


class ActTests(unittest.TestCase):
    def test_project_only_first_two_act_exits(self):
        o = observation()
        x = np.array(features(o))
        self.assertEqual(x[1], 1.0)
        np.testing.assert_array_equal(x, carry(x))
        x[12] = 1
        original = x.copy()
        z = carry(x)
        self.assertAlmostEqual(z[3], 64 / 75)
        self.assertEqual(z[5], 0.0)
        self.assertEqual(x[5] < 0.0, True)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(z[6:], x[6:])
        x[1], x[2] = 0, 1
        np.testing.assert_array_equal(carry(x), x)
        x[2], x[13] = 0, 1
        np.testing.assert_array_equal(carry(x), x)
        x[13], x[3] = 0, 19 / 75
        self.assertAlmostEqual(carry(x)[3], 63 / 75)

    def test_stage_credit_at_terminal_and_inference(self):
        o = observation()
        for arm in MODELS:
            model = load(arm)
            for act in range(3):
                o.header[6], o.header[4], o.header[5] = act, 0, 0
                floor = WEIGHTS[:act].sum() if "A" in arm else 0.0
                x = np.asarray(features(o))
                self.assertAlmostEqual(float(past(x) @ WEIGHTS), WEIGHTS[:act].sum())
                self.assertGreaterEqual(model.score(o), floor)
                self.assertLessEqual(model.score(o), 1.0)
                self.assertAlmostEqual(model.score(o), model.predict(x[None, :])[0])
                o.header[4] = 1
                self.assertAlmostEqual(model.score(o), floor)
                o.header[5] = 1
                self.assertEqual(model.score(o), 1.0)
        o.header[15] = 1
        with self.assertRaises(ValueError):
            load("A").score(o)

    def test_head_gating(self):
        for key in ("B", "BC"):
            model, weighted = load(key), load("A" + key)
            x = np.zeros((3, len(NAMES)))
            x[:, 4] = 0.75
            x[1, 1], x[2, 2] = 1, 1
            for m in (model, weighted):
                for v in m.net.values():
                    v.fill(0.0)
            np.testing.assert_allclose(model.predict(x), [0.5, 0.5, 0.5])
            np.testing.assert_allclose(weighted.predict(x), [0.5, 0.525, 0.575])

    def test_shared_search_reuses_only_same_history_and_rescores(self):
        o, sim = root(), Mock()
        sim.start.return_value = o
        arms = {"ppo": ({}, 1), "now:3": ({}, 3)}

        def after(j):
            return SimpleNamespace(
                done=False, in_combat=False, num_actions=2, stuck=False, hp=j
            )

        sim.step.side_effect = after
        high = SimpleNamespace(score=lambda a: a.hp / 4)
        low = SimpleNamespace(score=lambda a: 1 - a.hp / 4)
        cache = {}
        expected = Search(None, sim, high, 2).probe(o, "s", [0], arms)
        result = SharedSearch(None, sim, high, 2, cache).probe(o, "s", [0], arms)
        self.assertEqual(result, expected)
        self.assertEqual(result["choice"], "now:3")
        self.assertEqual(sim.step.call_count, 8)
        search = SharedSearch(None, sim, low, 2, cache)
        self.assertEqual(search.probe(o, "s", [0], arms)["choice"], "ppo")
        self.assertEqual(sim.step.call_count, 8)
        search.probe(o, "s", [1], arms)
        self.assertEqual(sim.step.call_count, 12)

    def test_first_difference_is_plan_level(self):
        r = {
            "plans": [
                {"choice": "ppo", "step": 0, "floor": 16},
                {"choice": "00", "step": 20, "floor": 17},
            ]
        }
        b = {"plans": [r["plans"][0], {"choice": "now:1", "step": 20, "floor": 17}]}
        self.assertEqual(first_difference(r, r), "same")
        self.assertEqual(first_difference(r, b), "boss_1_or_2")
        self.assertEqual(first_difference(r, {"plans": []}), "unmatched")

    def test_factor_averaging(self):
        # A has a +1, -1, and zero effect on the three seeds. B/C have none.
        mats = {a: np.zeros((3, len(COLUMNS))) for a in ARMS}
        for a in ARMS:
            mats[a][:, 0] = (1, 0, 1) if "A" in a else (0, 1, 1)
        result = effects(mats)
        for f in "ABC":
            self.assertEqual(len(factor_pairs(f)), 4)
            self.assertAlmostEqual(result[f]["delta"]["win_rate"], 0.0)
        self.assertEqual(result["A"]["seed_signs"], [1, 1, 1])
        self.assertEqual(result["C"]["ci95"]["win_rate"], [0.0, 0.0])
        self.assertEqual(
            holm({"a": 0.02, "b": 0.01, "c": 0.025}), {"b": 0.03, "a": 0.04, "c": 0.04}
        )

    def test_exclude_incomplete_entire_seed(self):
        run = {
            "act": 3,
            "won": False,
            "used": [[16, 0, "a"], [17, 1, "b"]],
            "plans": [],
            "floor": 44,
        }
        row = {a: run for a in ARMS}
        row.update(seed="s", worlds=2, errors={})
        partial = dict(row, C=None, errors={"C": "limit"}, seed="t")
        report = summarize([row, partial])
        self.assertEqual(report["complete"], 1)
        self.assertEqual(report["arms"]["A"]["early_uses"], 1)
        self.assertEqual(report["available"]["A-v4"]["n"], 2)
        self.assertEqual(report["available"]["C-v4"]["n"], 1)
        self.assertAlmostEqual(metrics(run)[-1], 0.15)
        self.assertEqual(len(report["comparisons"]), 15)
        bounds = report["unresolved_win_rate_bounds"]
        self.assertEqual(bounds["pairs"]["C-v4"], [0.0, 0.5])
        self.assertEqual(bounds["pairs"]["AB-ppo"], [0.0, 0.0])
        self.assertEqual(bounds["effects"]["A"], [-0.125, 0.0])
        self.assertEqual(bounds["effects"]["C"], [0.0, 0.125])


if __name__ == "__main__":
    unittest.main()
