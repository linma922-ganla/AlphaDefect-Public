"""Finite-sample checks for three-policy full-run comparisons."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from potion_batch_stats import ARMS, compare, load_rows, mcnemar, summarize, validate, write_report


def case(i, wins, counts=(1, 2, 3), floors=(15, 23, 47)):
    row = dict(seed=f"V4E{i:06d}", errors={}, worlds=2)
    for k, won, count, floor in zip(ARMS, wins, counts, floors, strict=True):
        if won is None:
            row[k] = None
            row["errors"][k] = "step limit"
        else:
            row[k] = dict(won=won, done=True, steps=800, used=[[]]*count, plans=[],
                          floor=floor, act=3, seed=row["seed"])
    return row


class BatchStatsTests(unittest.TestCase):
    def test_exact_paired_tail(self):
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(3, 4), 1)
        self.assertEqual(mcnemar(5, 0), .0625)
        self.assertEqual(mcnemar(1, 7), 18/256)
        self.assertEqual(mcnemar(7, 1), mcnemar(1, 7))

    def test_complete_triples_and_pairwise_exclusions(self):
        rows = [case(16, (False, True, True)), case(17, (True, True, True), counts=(3, 1, 5)),
                case(18, (True, None, False)), case(19, (None, None, None))]
        result = summarize(rows)
        self.assertEqual(result["complete"], 2)
        self.assertEqual(result["valid"], dict(ppo=3, v4=2, paired=3))
        self.assertEqual(result["invalid"], dict(ppo=1, v4=2, paired=1))
        self.assertEqual(result["arms"]["paired"]["uses"], 8)
        main = result["comparisons"]["paired_vs_ppo"]
        self.assertEqual((main["gained"], main["lost"], main["both_won"]), (1, 0, 1))
        self.assertEqual(main["delta"], dict(win_rate=.5, mean_uses=2, mean_floor=32))
        # The matched difference is constant even if individual outcomes vary.
        self.assertEqual(main["ci95"]["mean_uses"], [2, 2])
        self.assertEqual(main["ci95"]["win_rate"], [0, 1])
        pair = result["pairwise_available"]["paired_vs_ppo"]["comparison"]
        self.assertEqual((pair["n"], pair["gained"], pair["lost"]), (3, 1, 1))
        self.assertEqual(pair["delta"]["win_rate"], 0)
        self.assertEqual(pair, compare(rows[:3], "paired", "ppo"))

    def test_only_pair_available(self):
        r = summarize([case(16, (False, None, True))])
        self.assertIsNone(r["arms"]["ppo"]["win_rate"])
        self.assertEqual(r["comparisons"]["paired_vs_ppo"], {"n": 0})
        self.assertEqual(r["pairwise_available"]["paired_vs_ppo"]["comparison"]["gained"], 1)

    def test_verify_scores_and_fallback_counts(self):
        row = case(16, (True, False, True))
        row["v4"]["plans"] = [
            dict(choice="now:2", worlds=2, q={"ppo": .1, "now:2": .2}, regret={"ppo": .1, "now:2": 0}),
            dict(choice="ppo", worlds=0, fallback="root_mismatch"),
            dict(choice="0100", worlds=2, q={"ppo": 0, "0100": .4}, regret={"ppo": .4, "0100": 0}),
        ]
        validate(row, row["seed"], 2)
        arm = summarize([row])["arms"]["v4"]
        self.assertEqual(arm["decisions"], dict(now=1, fallback=1, protect=1))
        self.assertEqual(arm["fallback_reasons"], dict(root_mismatch=1))
        row["v4"]["plans"][0]["regret"]["ppo"] = .04
        with self.assertRaisesRegex(ValueError, "regret"):
            validate(row, row["seed"], 2)

    def test_files_missing_mismatch_and_nonoverwrite(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "manifest.json").write_text("{}", encoding="utf-8")
            row = case(16, (True, None, False))
            (folder / "V4E000016.json").write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing seeds"):
                load_rows(folder, 16, 2, 2)
            with self.assertRaisesRegex(ValueError, "budget mismatch"):
                load_rows(folder, 16, 1, 8)
            rows = load_rows(folder, 16, 1, 2)
            out = folder / "report"
            write_report(rows, out)
            with (out / "paired.csv").open(encoding="utf-8") as f:
                detail = list(csv.DictReader(f))
            self.assertEqual(detail[0]["paired_won"], "0")
            self.assertEqual(detail[0]["v4_won"], "")
            self.assertEqual(detail[0]["v4_error"], "step limit")
            self.assertEqual(json.loads((out / "summary.json").read_text())["complete"], 0)
            with self.assertRaises(FileExistsError):
                write_report(rows, out)
            row["errors"].clear()
            with self.assertRaisesRegex(ValueError, "incomplete arm"):
                validate(row, row["seed"], 2)


if __name__ == "__main__":
    unittest.main()
