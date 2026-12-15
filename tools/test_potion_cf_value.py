"""Paired continuation fitting, seed isolation, and terminal scoring."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from potion_fit_cf import Pairs, RunValue, fit, folds, metrics, read_cases, train
from sts2rl.potion_v4_value import NAMES


def arm(hp, won):
    state = None
    if hp is not None:
        state = [0.] * len(NAMES)
        state[NAMES.index("hp")] = hp
    return dict(done=True, won=bool(won), state=state)


def case(use, hold, ppo=None, slot=0):
    return dict(step=10, slot=slot, arms=dict(use=use, hold=hold, ppo=ppo or use))


def write(root, seed, cases):
    root.mkdir(exist_ok=True)
    (root / f"{seed}.json").write_text(json.dumps(dict(seed=seed, cases=cases)), encoding="utf-8")


class PairTests(unittest.TestCase):
    def test_terminal_and_opposite_outcomes(self):
        rows = [("a", case(arm(None, 1), arm(.2, 0))), ("b", case(arm(None, 0), arm(None, 1)))]
        batch = Pairs(rows)
        self.assertEqual(len(batch.y), 1)
        pred = batch.predictions(.3)
        np.testing.assert_allclose(pred, [[1, .3], [0, 1]])
        self.assertEqual(metrics(batch.targets, pred)["correct"], 2)
        self.assertTrue(np.isfinite(batch.predictions(RunValue(fit(batch)))).all())

    def test_duplicate_ppo_not_counted_twice(self):
        a, b = arm(.9, 1), arm(.2, 0)
        rows = [("a", case(a, b, b)), ("a", case(a, b, slot=1)), ("b", case(a, b, arm(.4, 0)))]
        batch = Pairs(rows)
        self.assertEqual(len(batch.y), 5)
        np.testing.assert_allclose(batch.state_weights, [.25, .25, 1/6, 1/6, 1/6])
        np.testing.assert_allclose(batch.pair_weights, [.25, .25, .5])
        self.assertEqual(folds(rows)[0], folds(rows)[1])
        self.assertNotEqual(folds(rows)[1], folds(rows)[2])

    def test_unresolved_or_invalid(self):
        for bad in (dict(done=False, won=False, state=None), dict(done=True, won=0),
                    arm(float("nan"), 0), dict(done=True, won=False, state=[1])):
            with self.assertRaises(ValueError):
                Pairs([("s", case(bad, arm(.1, 0)))])

    def test_all_tied_one_seed_and_empty_cases(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write(root, "s", [case(arm(.7, 0), arm(.3, 0))])
            write(root, "empty", [])
            report = train(root, root/"out")
            self.assertIsNone(report["oof"])
            cfg = json.loads((root/"out"/"model.json").read_text())
            self.assertEqual(cfg["train_seeds"], ["empty", "s"])
            batch = Pairs(read_cases(root)[0])
            result = metrics(batch.targets, batch.predictions(RunValue(cfg)))
            self.assertIsNone(result["direction_accuracy"])
            self.assertTrue(np.isfinite(result["delta_rmse"]))

    def test_train_and_evaluate_fresh_seeds(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = arm(.9, 1), arm(.1, 0)
            for i in range(8):
                write(root/"train", f"s{i}", [case(a, b) if i % 2 else case(b, a)])
            write(root/"test", "other", [case(b, a), case(arm(None, 1), b, slot=1)])
            base = fit(Pairs([]))
            base.update(train_seeds=["v4"])
            path = root/"old.json"
            path.write_text(json.dumps(base))
            report = train(root/"train", root/"out", root/"test", path)
            self.assertEqual(report["folds"], 4)
            for name in ("test", "oof"):
                result = report[name]["both_nonterminal"]
                self.assertEqual(result["paired"]["pairs"], result["absolute_only"]["pairs"])
                self.assertEqual(result["paired"]["direction_accuracy"], 1.)
                self.assertLess(result["paired"]["delta_rmse"], result["constant"]["delta_rmse"])
                self.assertEqual(result["v4"]["delta_rmse"], 1.)
            self.assertEqual(report["test"]["both_nonterminal"]["paired"]["pairs"], 1)
            self.assertEqual(report["test"]["all"]["paired"]["pairs"], 2)
            self.assertEqual(RunValue.load(root/"out"/"model.json").predict(np.zeros(len(NAMES))).shape, ())
            write(root/"test", "s0", [])
            with self.assertRaisesRegex(ValueError, "overlap"):
                train(root/"train", root/"bad", root/"test")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
