"""Small synthetic tests for the paired continuation estimator. No simulator needed."""

import gzip
import io
import json
import unittest
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from potion_fit_v3 import PRIOR, centered, features, read_rows, train
from sts2rl.potion_dynamic import FAIRY, InventoryModel
from sts2rl.potion_v3_value import ValueModel, expected_stock, refill, utility

FIRE = "FIRE_POTION"


def example(seed, hp=40):
    case = dict(seed=seed, act=1, room="monster", second=False, variant=0,
                hp=60, potions=[FIRE], odds=0.4)
    hold = dict(won=True, hp=hp, inv=[FIRE], used=0)
    use = dict(won=True, hp=hp + 10, inv=[], used=1)
    return dict(case=case, arms={
        "00": dict(first=hold, last=dict(won=False, hp=0)),
        "10": dict(first=use, last=dict(won=True, hp=10)),
    })


def save(path, *rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class ValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior = json.loads(PRIOR.read_text(encoding="utf-8"))
        cls.inventory = InventoryModel(cls.prior)

    def test_refill_capacity(self):
        nxt, inv = (1, "elite", False), [FIRE, FAIRY]
        args = self.inventory, nxt, 30, inv
        self.assertEqual(refill(*args, FIRE, 2), (inv, "skip"))
        self.assertEqual(refill(*args, FIRE, 3), (inv + [FIRE], "take"))
        self.assertEqual(refill(*args, FAIRY, 2), ([FAIRY, FAIRY], "swap"))
        self.assertEqual(refill(*args, FAIRY, 3), (inv + [FAIRY], "take"))
        self.assertEqual(refill(self.inventory, nxt, 30, [FAIRY], FIRE, 1), ([FAIRY], "skip"))
        self.assertEqual(refill(self.inventory, None, 30, inv, FIRE, 3), (inv, "none"))
        self.assertNotAlmostEqual(expected_stock(*args, 2, 0.8), expected_stock(*args, 3, 0.8))
        self.assertEqual(inv, [FIRE, FAIRY])

    def test_paired_objective(self):
        sizes = np.array([1, 2, 7])
        values = np.random.default_rng(1).normal(size=(10, 4))
        w = np.arange(4)
        brute = 0.0
        for group in np.split(values @ w, np.cumsum(sizes)[:-1]):
            if len(group) > 1:
                brute += np.mean([(a - b) ** 2 for a, b in combinations(group, 2)])
        self.assertAlmostEqual(np.sum((centered(values, sizes) @ w) ** 2), brute)

    def test_masks_and_overlap(self):
        row = example("A")
        row["case"].update(capacity=4, potions=[FAIRY, None, FIRE])
        row["arms"] = dict(zip(("0000", "0010"), row["arms"].values()))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.jsonl.gz"
            save(path, row)
            seen = set()
            self.assertEqual(read_rows(path, seen), [row])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                read_rows(path, seen)
            row["arms"]["1000"] = row["arms"].pop("0010")
            bad = Path(tmp) / "bad.jsonl.gz"
            save(bad, row)
            with self.assertRaisesRegex(ValueError, "mask"):
                read_rows(bad, set())

    def test_fit_and_score(self):
        row = example("V")
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            out = data / "model"
            save(data / "train.jsonl.gz", example("T1", 30), example("T2", 50))
            save(data / "valid.jsonl.gz", row)
            with redirect_stdout(io.StringIO()):
                train(data, out)
            report = json.loads((out / "fit.json").read_text(encoding="utf-8"))
            config = json.loads((out / "model.json").read_text(encoding="utf-8"))
        self.assertEqual(report["valid"]["pairs"], 1)
        self.assertEqual(report["valid"]["loss"], min(g["loss"] for g in report["grid"]))
        model = ValueModel(config)
        case, first = row["case"], row["arms"]["10"]["first"]
        score = model.score(case, first)
        self.assertGreater(score, model.score(case, row["arms"]["00"]["first"]))
        hidden = dict(seed="hidden", index=3, offer=FAIRY, last={"hp": 0})
        self.assertEqual(score, model.score({**case, **hidden}, {**first, **hidden}))
        self.assertEqual(model.score(case, dict(first, won=False, hp=0)), 0.0)
        self.assertEqual(model.score(dict(case, act=3, room="boss", second=True), first),
                         utility(first))
        np.testing.assert_array_equal(features(case, first, self.inventory),
                                      features(dict(case, capacity=2), first, self.inventory))
        with self.assertRaises(ValueError):
            ValueModel(dict(config, weights=[float("nan")] * len(config["weights"])))


if __name__ == "__main__":
    unittest.main()
