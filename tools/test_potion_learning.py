"""药水模型的切分、标签、可见性、决策和实战回放。"""
import copy
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from potion_dataset import (FEATURES, PATHS, POTIONS, SPLITS, Collector, SimClient, cases, frozen,
                            write_rows)
from potion_eval import FLOORS, choose_floor, evaluate_one, want_probe
from potion_fit import benefit, checked, fit, tensors
from potion_value_report import verify_replay
from sts2rl.potion_value import PotionValue, load_potion_value


def outcome(hp, used):
    return {"hp": hp, "won": hp > 0, "used": used, "steps": 8}


def sample(split, n=16):
    result = []
    for i, (seed, potion) in enumerate(cases(split, n)):
        x = [float(k == potion) for k in POTIONS] + [0.] * (len(FEATURES)-len(POTIONS))
        x[10] = float(i % 4)
        s = dict(use=1, defer=2, step=0, U=outcome(60+i%4, 1), D=outcome(60, 0), x=x)
        result.append(dict(seed=seed, potion=potion, B=outcome(60, 0), actions=[2], samples=[s]))
    return result


class TestLearning(unittest.TestCase):
    def test_splits_and_rejection(self):
        all_seeds = set()
        for split, (_, n) in SPLITS.items():
            items = cases(split)
            self.assertEqual(len({s for s, _ in items}), n)
            self.assertFalse(all_seeds.intersection(s for s, _ in items))
            self.assertEqual({sum(k == p for _, k in items) for p in POTIONS}, {n // len(POTIONS)})
            all_seeds.update(s for s, _ in items)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.gz"
            rows = sample("train")
            write_rows(path, rows)
            self.assertEqual(checked(path, "train", 16), rows)
            with self.assertRaises(ValueError):
                checked(path, "test", 16)
            rows[1]["seed"] = rows[0]["seed"]
            write_rows(path, rows)
            with self.assertRaises(ValueError):
                checked(path, "train", 16)

    def test_targets_and_weights(self):
        rows = sample("train", 2)
        s = rows[0]["samples"][0]
        s["U"] = outcome(70, 1)
        s["D"] = outcome(68, 1)
        self.assertEqual(benefit(rows[0], s), 5)
        s["D"] = outcome(61, 1)
        self.assertEqual(benefit(rows[0], s), 10)
        rows[0]["samples"].append(copy.deepcopy(s))
        _, _, weights = tensors(rows)
        self.assertEqual(weights.tolist(), [0.5, 0.5, 1.])

    def test_train_normalization_and_checkpoint(self):
        batch = tensors(sample("train"))
        valid = tensors(sample("valid"))
        valid[0][:, 10] = 50
        net, _, _ = fit(batch, valid, epochs=2)
        self.assertEqual(float(net.mean[10]), 1.5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save(dict(format=1, state=net.state_dict(), features=FEATURES, config={}), path)
            restored, _ = load_potion_value(path, FEATURES)
            self.assertEqual(net.predict(batch[0][0]), restored.predict(batch[0][0]))
            with self.assertRaises(ValueError):
                load_potion_value(path, tuple(reversed(FEATURES)))

    def test_trigger_and_frozen_validation_rule(self):
        self.assertFalse(want_probe(True, 1.9, 2))
        self.assertTrue(want_probe(True, 2., 2))
        self.assertFalse(want_probe(False, 3., 2))
        self.assertTrue(want_probe(False, 3.5, 2))
        rows = [{f"learn_{t}": dict(**outcome(60, 0), probes=5-t) for t in FLOORS}]
        self.assertEqual(choose_floor(rows), 4)
        rows[0]["learn_2"].update(hp=64, used=1)
        self.assertEqual(choose_floor(rows), 2)

    def test_mandatory_search(self):
        rows = sample("test", 1)
        rec = dict(seed=rows[0]["seed"], potion=rows[0]["potion"], trace=[],
                   trained=dict(**outcome(60, 1), step=0, action=1))
        with self.assertRaises(ValueError):
            verify_replay(rows, [rec], ["trained"])

    @unittest.skipUnless(os.getenv("POTION_CKPT"), "需要模拟器和公共权重，设置 POTION_CKPT")
    def test_replay_future_and_private_input(self):
        with SimClient(**PATHS) as sim:
            agent = Collector(frozen(os.environ["POTION_CKPT"]), sim)
            seed, potion = cases("train", 2)[1]
            r = agent.collect(seed, potion)
            s = r["samples"][0]
            o = sim.potion_trial(seed, potion)
            _, initial = agent.decision(o, potion)
            self.assertEqual(initial["x"], s["x"])
            # 以随机值替换特权区并禁用缓存，结果必须不变。
            altered = copy.deepcopy(o)
            altered.tok_priv[:] = np.random.default_rng(123).normal(size=o.tok_priv.shape)
            agent.cache.clear()
            self.assertEqual(agent.decision(altered, potion)[1], initial)
            # 不经任何反向复用，直接从首步各跑一次 U、D、B。
            for arm, action, blocked in (("U", s["use"], None), ("D", s["defer"], None),
                                         ("B", s["defer"], 0)):
                root = sim.potion_trial(seed, potion)
                end = agent.rollout(root, action, blocked)
                self.assertEqual(vars(end), r["B"] if arm == "B" else s[arm])
            self.assertNotEqual(s["D"], r["B"])
            net = PotionValue(len(FEATURES)).eval()
            replay = evaluate_one(agent, net, seed, potion, {"trained": 2})
            verify_replay([r], [replay], ("baseline", "old_gate", "trained"))


if __name__ == "__main__":
    unittest.main()
