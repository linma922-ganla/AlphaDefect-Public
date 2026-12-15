"""Regression tests for the P3 tools. All native frames here are synthetic fixtures."""

import struct
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import paired as p
import probe
import replay

A, D, T, Z = p.A, p.D, p.T, p.Zone
BLOCK, FIRE, BLOOD = [
    p.VOCAB.index("POTION." + name + "_POTION") for name in ["BLOCK", "FIRE", "BLOOD"]
]


def frame(phase="start", mixed=True, other=p.FAIRY):
    cards = [
        [1, p.VOCAB.index("CHARACTER.DEFECT"), 0, -1, 0],
        [2, p.VOCAB.index("CHARACTER.DEFECT"), 1, -1, 0],
    ]
    pots = {
        "start": [BLOCK, other],
        "gap": [other],
        "swapped": [FIRE, other],
        "kept": [BLOCK, other],
        "end": [],
    }[phase]
    cards.extend([T.POTION, v, Z.ALLY, -1, 0] for v in pots)
    actions = [[A.LEAVE, -1, -1, 0, 0]]
    if phase in ("start", "gap"):
        pos = len(cards)
        cards.append([T.POTION, FIRE, Z.OFFER, -1, 0])
        if phase == "start":
            actions.extend(
                [[A.DISCARD_POTION, 2, -1, 0, 0], [A.DISCARD_POTION, 3, -1, 0, 0]]
            )
        else:
            actions.append([A.TAKE_REWARD, pos, -1, 0, 0])
        if mixed:
            cards.append([T.OPTION, 1, Z.OFFER, -1, 0])
            actions.append([A.TAKE_REWARD, len(cards) - 1, -1, 0, 0])
    n, m = len(cards), len(actions)
    h = np.zeros(34, np.int32)
    h[:12] = [19, 5, n, m, 0, 0, 0, 9, 51, 75, 100, 0]
    if phase == "end":
        h[1], h[4], h[5] = 12, 1, 1
    f = np.zeros((n, 20), np.float32)
    f[0, [0, 1, 2, 3, 4, 5, 11, 14, 19]] = [0, 9, 10, 100, 51, 75, 2, 2, 0.4]
    return b"".join(
        [
            h.tobytes(),
            np.array(cards, np.int32).tobytes(),
            f.tobytes(),
            bytes(n * 2 * 4),
            np.array(actions, np.int32).tobytes(),
            bytes(m * 12 * 4),
            struct.pack("<i", 0),
        ]
    )


class ReplayTests(unittest.TestCase):
    def test_menu(self):
        d = dict(
            g=[0] * 10,
            d=D.REWARDS,
            c=[[4, [6, BLOCK, 1, 0]], [11, None], [10, [9, 6, 8, 0]]],
        )
        self.assertEqual(replay.menu(d), ["discard", "leave", "other"])
        self.assertFalse(replay.clean(replay.menu(d), False))
        d["g"][8] = 1
        self.assertIsNone(replay.menu(d))

    def test_shop(self):
        d = dict(g=[0] * 10, d=D.SHOP, c=[[14, [4, 1, 8, 0]], [11, None]])
        self.assertIsNone(replay.menu(d))
        d["c"][0][1][0] = 6
        self.assertEqual(replay.menu(d), ["buy", "leave"])

    def test_window(self):
        self.assertFalse(replay.window(1, 8, {(1, 8), (2, 9), (1, 12)}))
        self.assertTrue(replay.window(1, 8, {(1, 11)}))

    def test_no_labels(self):
        x = dict(
            hp=25,
            max_hp=70,
            act=2,
            floor=21,
            room="shop",
            gold=213,
            deck=17,
            relics=3,
            prev3=1,
            seen3=2,
            held=2,
            full=1,
            ids="1234 1234",
        )
        y = dict(
            x,
            win=1,
            get3=1,
            refill3=1,
            first="buy",
            obtained=1,
            seed="RT0000",
            anchor=90,
        )
        for k in probe.MODELS:
            self.assertEqual(
                probe.features(x, k, ["1234"]), probe.features(y, k, ["1234"])
            )

    def test_seed_split(self):
        rows = probe.read(Path(__file__).parent / "splits.csv")
        self.assertEqual(len(set(r["seed"] for r in rows)), 1000)
        self.assertEqual(
            [sum(r["split"] == k for r in rows) for k in ["train", "val", "test"]],
            [584, 116, 300],
        )

    def test_aggregate(self):
        home = Path(__file__).parent
        menus = probe.read(home / "menus.csv")
        scenes = probe.read(home / "scenes.csv")
        for v in replay.VERSIONS:
            c = [r for r in scenes if int(r["version"]) == v]
            m = [
                r
                for r in menus
                if int(r["version"]) == v and r["context"] == "combat_reward"
            ]
            self.assertEqual(len(c), 9)
            for col, other in [
                ("supply", "points"),
                ("taken", "obtained"),
                ("anchor", "anchors"),
            ]:
                self.assertEqual(
                    sum(int(r[col]) for r in c), sum(int(r[other]) for r in m)
                )
            self.assertEqual(
                sum(int(r["full_taken"]) for r in c), int(m[1]["obtained"])
            )
            self.assertTrue(
                all(
                    int(r["taken"]) <= int(r["supply"]) <= int(r["reward_menu"])
                    for r in c
                )
            )

    def test_net_inventory(self):
        rows = probe.read(Path(__file__).parent / "inventory.csv")
        f = [r for r in rows if r["potion"] == "POTION.FAIRY_IN_A_BOTTLE"]
        self.assertEqual(sum(int(r["first_discard"]) for r in f), 2)
        self.assertEqual(sum(int(r["fewer_after_take"]) for r in f), 0)
        self.assertTrue(
            all(int(r["fewer_after_take"]) <= int(r["points"]) for r in rows)
        )

    def test_scores(self):
        rows = probe.read(Path(__file__).parent / "scores.csv")
        self.assertEqual(len(rows), 18)
        self.assertTrue(
            all(int(r["seeds"]) == 300 and 0 <= float(r["brier"]) <= 1 for r in rows)
        )


class PairTests(unittest.TestCase):
    def setUp(self):
        self.o = p.parse(frame())
        self.scores = np.array([0.0, 4.0, 5.0, 3.0])
        self.plan = p.eligible(self.o, self.scores)

    def test_select(self):
        self.assertTrue(self.plan["mixed"])
        self.assertEqual(self.plan["options"], [1])
        self.assertEqual(self.plan["offer"], FIRE)
        self.assertEqual(p.keep_action(self.o, self.scores), 3)
        self.assertEqual(
            p.eligible(p.parse(frame(other=BLOOD)), self.scores)["swap"], 2
        )

    def test_reject(self):
        self.o.header[1] = 8
        self.assertIsNone(p.eligible(self.o, self.scores))
        self.assertIsNone(p.eligible(p.parse(frame("gap")), self.scores))

    def test_swap(self):
        self.assertEqual(
            p.potions(
                p.force_swap(
                    self.o,
                    self.plan,
                    1,
                    unittest.mock.Mock(
                        side_effect=[p.parse(frame("gap")), p.parse(frame("swapped"))]
                    ),
                ),
                Z.ALLY,
            ),
            [FIRE, p.FAIRY],
        )

    def test_refuse_wrong_swap(self):
        with self.assertRaises(ValueError):
            p.force_swap(self.o, self.plan, 2, lambda j: None)
        with self.assertRaises(ValueError):
            p.force_swap(
                self.o,
                self.plan,
                1,
                unittest.mock.Mock(
                    side_effect=[p.parse(frame("gap")), p.parse(frame("kept"))]
                ),
            )

    def test_worlds(self):
        resets = []
        phase = "start"

        def raw(run, req):
            nonlocal phase
            if req["op"] == "reset":
                resets.append(req)
                phase = "start"
            elif phase == "start":
                phase = "gap" if req["action"] == 1 else "kept"
            elif phase == "gap":
                phase = "swapped"
            else:
                phase = "end"
            return frame(phase, mixed=False)

        f = frame(mixed=False)
        policy = lambda o: np.arange(o.num_actions, dtype=float) * -1
        plan = p.eligible(p.parse(f), policy(p.parse(f)))
        with patch.object(p, "raw", raw):
            result = p.paired_world(None, "P3", ([9], f, plan), 42, policy)
        self.assertEqual(set(result), {"ppo", "keep", "swap_1"})
        self.assertEqual(len(resets), 3)
        self.assertTrue(all(r["branch"] == 42 and r["replay"] == [9] for r in resets))
        self.assertTrue(all(r["win"] == 1 for r in result.values()))

    def test_identical_exchange(self):
        self.o.tok_ints = self.o.tok_ints.copy()
        self.o.tok_ints[-2, 1] = BLOCK
        self.assertIsNone(p.eligible(self.o, self.scores))

    def test_cap_is_not_loss(self):
        with (
            patch.object(p, "raw", return_value=frame()),
            self.assertRaisesRegex(ValueError, "step limit"),
        ):
            p.paired_world(
                None, "seed", ([], frame(), self.plan), 2, lambda o: self.scores, cap=1
            )

    def test_abort_on_drift(self):
        with (
            patch.object(p, "raw", return_value=frame("gap")),
            self.assertRaises(ValueError),
        ):
            p.paired_world(
                None, "P3", ([], frame(), self.plan), 42, lambda o: self.scores
            )

    def test_incomplete(self):
        rows = [dict(seed="a", status="error"), dict(seed="b", status="no_point")]
        self.assertEqual(p.summarize(rows), dict(ok=0, error=1, no_point=1))
        with self.assertRaises(ValueError):
            p.summarize(rows + rows)

    def test_seeds_not_salts(self):
        def row(seed, x, y, n):
            arms = {"keep": {"win": x}, "ppo": {"win": x}, "swap_1": {"win": y}}
            return dict(
                seed=seed, status="ok", worlds=[dict(arms=arms)] * n, primary="swap_1"
            )

        result = p.summarize([row("a", 1, 0, 1), row("b", 0, 1, 4)])
        self.assertEqual(result["swap_minus_keep"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
