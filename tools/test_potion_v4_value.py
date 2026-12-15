"""Small deterministic checks for A10 run-value fitting and inference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from potion_fit_v4 import load_runs, train
from sts2env.protocol import Obs, TokenKind as T, Zone
from sts2rl.potion_v4_value import NAMES, RunValue, features


def observation():
    vocab = (Path(__file__).resolve().parents[1] / "engine/catalog/vocab.txt").read_text(
        encoding="utf-8").splitlines()
    fire = vocab.index("POTION.FIRE_POTION")
    h = np.zeros(34, dtype=np.int32)
    h[6:11] = [1, 24, 20, 75, 100]
    tokens = np.array([[T.GLOBAL, 0, Zone.NONE, -1, 0], [T.POTION, fire, Zone.ALLY, -1, 0],
                       [T.POTION, fire, Zone.ALLY, -1, 0], [T.POTION, fire, Zone.OFFER, -1, 0]])
    tf = np.zeros((4, 30), dtype=np.float32)
    tf[0, 11] = 4
    tf[1:3, 0] = [1, 3]
    return Obs(h, tokens, tf, np.zeros((4, 2)), np.zeros((0, 5)), np.zeros((0, 20)))


class RunValueTests(unittest.TestCase):
    def test_public_features_and_inventory(self):
        o = observation()
        x = dict(zip(NAMES, features(o), strict=True))
        self.assertEqual(x["stock"], 2)
        self.assertEqual(x["POTION.FIRE_POTION"], 2)
        o.tok_priv[:] = 9
        o.tok_feats[0, 19] = .8
        o.tok_ints[3, :3] = T.RELIC, 0, Zone.OFFER
        self.assertEqual(features(o), list(x.values()))
        o.header[11] = 1
        self.assertEqual(features(o)[NAMES.index("in_combat")], 1)

    def test_train_and_terminal_score(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i in range(8):
                o = observation()
                o.header[8] = 65 if i % 2 else 10
                row = dict(seed=f"g{i}", won=bool(i % 2), states=[features(o)] * 2)
                (root / f"g{i}.json").write_text(json.dumps(row), encoding="utf-8")
            report = train(root, root / "fit")
            self.assertEqual((report["runs"], report["states"], report["folds"]), (8, 16, 4))
            self.assertLess(report["oof"]["brier"], report["oof_constant"]["brier"])
            model = RunValue.load(root / "fit/model.json")
            p = model.score(o)
            o.header[8] = 10
            self.assertLess(model.score(o), p)
            o.header[4] = 1
            self.assertEqual(model.score(o), 0)
            o.header[5] = 1
            self.assertEqual(model.score(o), 1)
            o.header[15] = 1
            with self.assertRaises(ValueError):
                model.score(o)

    def test_duplicate_seed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("a", "b"):
                (root / f"{name}.json").write_text(json.dumps(
                    dict(seed="same", states=[features(observation())], won=False)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate seed"):
                load_runs(root)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
