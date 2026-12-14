"""Unit tests and optional replay checks for the dynamic policy."""

import copy
import json
import os
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from potion_dataset import PATHS, SimClient, read_rows
from potion_eval_v2 import policy_rows
from potion_fit_v2 import validate
from potion_play_v2 import play
from potion_scenes import POTIONS, Agent, Case, cases, start
from sts2rl.potion_dynamic import (
    CELLS,
    FAIRY,
    InventoryModel,
    drop_probability,
    entry_hp,
    next_room,
    targets,
)

ROOT = Path(__file__).resolve().parents[1] / "experiments/potion_value_v2"
CKPT = os.environ.get("POTION_CKPT")


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "model/model.json").read_text())
        cls.m = InventoryModel(cls.config)
        cls.tr = read_rows(ROOT / "train.jsonl.gz")

    def test_strata(self):
        valid = read_rows(ROOT / "valid.jsonl.gz")
        validate(self.tr, "train", 0)
        validate(valid, "valid", 0)
        seeds = set()
        for s, k in [("train", 8), ("valid", 2), ("test", 4)]:
            batch = list(cases(s, k))
            self.assertEqual(len(batch), k * 72)
            self.assertEqual({(c.act, c.room) for c in batch}, set(CELLS))
            self.assertEqual(sum(c.second for c in batch), k * 4)
            for c in batch:
                self.assertNotIn(c.seed, seeds)
                seeds.add(c.seed)
        bad = copy.deepcopy(valid)
        bad[0]["case"]["seed"] = bad[1]["case"]["seed"]
        with self.assertRaises(ValueError):
            validate(bad, "valid", 0)

    def test_drop(self):
        self.assertAlmostEqual(drop_probability(1, "elite", 0.4), 0.525)
        self.assertEqual(drop_probability(2, "elite", 0.95), 1.0)
        self.assertEqual(drop_probability(1, "monster", -0.1), 0)
        self.assertEqual(drop_probability(2, "boss", 0.4), 0.4)
        self.assertEqual(drop_probability(3, "boss", 0.7), 0)
        self.assertAlmostEqual(sum(self.m.pool.values()), 1.0)
        self.assertAlmostEqual(self.m.pool["FOCUS_POTION"], 0.65 / 16)

    def test_progression(self):
        self.assertEqual(next_room(3, "boss"), (3, "boss", True))
        self.assertIsNone(next_room(3, "boss", True))
        self.assertEqual(next_room(1, "boss"), (2, "monster", False))
        self.assertEqual(entry_hp(2, "boss", 11), 62)
        self.assertEqual(entry_hp(3, "boss", 11), 11)
        self.assertEqual(entry_hp(1, "boss", 0), 0)
        self.assertEqual(entry_hp(1, "elite", 21), 21)

    def test_fairy_replacement(self):
        n = (2, "elite", False)
        self.assertEqual(
            self.m.refill(n, 45, [FAIRY, FAIRY], POTIONS[0], True), ([FAIRY, FAIRY], "skip")
        )
        self.assertEqual(
            self.m.refill(n, 45, [FAIRY, POTIONS[0]], FAIRY, True), ([FAIRY, FAIRY], "swap")
        )
        self.assertEqual(self.m.refill(n, 45, [FAIRY], POTIONS[0], True), ([FAIRY, POTIONS[0]], "take"))

    def test_price(self):
        c = asdict(next(cases("train", 1)))
        for p in POTIONS:
            c["potions"] = [p]
            c["odds"] = 0.8
            self.assertAlmostEqual(self.m.price(c)["relief"], 0)
            c["potions"] = [p, FAIRY]
            rich = self.m.price(c)
            c["odds"] = 0.2
            scarce = self.m.price(c)
            self.assertLessEqual(rich["cost"], scarce["cost"] + 1e-9)
            self.assertGreaterEqual(rich["cost"], -1e-9)
        c.update(act=3, room="boss", second=True)
        self.assertEqual(self.m.price(c)["cost"], 0.0)

    def test_losing_has_no_fairy_credit(self):
        a = {"won": True, "hp": 10, "inv": [FAIRY]}
        b = {"won": False, "hp": 0, "inv": [FAIRY]}
        self.assertEqual(targets({"U": a, "D": b, "B": b}), [32, 0])

    def test_survival_and_ties(self):
        r = self.tr[0]
        a = {"won": True, "hp": 1, "inv": []}
        b = {"won": False, "hp": 0, "inv": [FAIRY]}
        for mode in ("dynamic", "fixed3", "no_refill"):

            def pick(u, d, h, mode=mode):
                return self.m.decide(r["case"], r["point"], [{"U": u, "D": d, "B": h}], mode)[0]

            self.assertEqual(pick(a, b, b), "U")
            self.assertEqual(pick(a, b, a), "D")
            self.assertEqual(pick(a, a, b), "D")
            self.assertEqual(pick(b, a, b), "D")

    def test_no_peeking(self):
        row = copy.deepcopy(self.tr[0])
        row["probes"] = [copy.deepcopy(row["actual"])]
        before = policy_rows(row, self.m)
        row["actual"]["U"]["hp"] = 2
        row["reward"]["offer"] = FAIRY
        row["case"]["seed"] = "INVISIBLE"
        after = policy_rows(row, self.m)
        for m in before:
            for key in ("arm", "scores"):
                self.assertEqual(before[m][key], after[m][key])

    def test_invalid_model(self):
        for key, value in [("format", 1), ("weights", [[1]]), ("pool", {"x": 1.1})]:
            with self.assertRaises(ValueError):
                InventoryModel({**self.config, key: value})

    @unittest.skipUnless(CKPT, "set POTION_CKPT to run simulator tests")
    def test_native_replay(self):
        with (
            SimClient(**PATHS) as sim,
            patch("sts2rl.potion_cards.PotionCards.__init__", side_effect=AssertionError),
        ):
            agent = Agent(sim, Path(CKPT))
            # Verify a real no-intervention rollout against the independent branch log.
            for idx in (0, 9, 18, 27, 36, 45, 54, 63, 64, 66):
                row = self.tr[idx]
                case = Case(**row["case"])
                root = start(sim, case)
                actual = agent.finish(root)
                p = row["point"]
                self.assertEqual(actual, row["actual"]["U" if p["base"] == p["use"] else "D"])
            pilot = next(cases("pilot", 1))
            first = play(agent, self.m, pilot)
            again = play(agent, self.m, pilot)
            self.assertEqual(first, again)
            self.assertEqual(len(first["probes"]), 2)


if __name__ == "__main__":
    unittest.main()
