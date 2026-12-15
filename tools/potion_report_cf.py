"""Compare original PPO, unpaired V4 and matched-outcome V4 on identical runs."""
import argparse
import json
from pathlib import Path
import zipfile

from potion_report_v4 import sensitivity, summarize
from sts2rl.potion_v4_value import RunValue


def compare(old, new, baseline, model, worlds):
    before = summarize(old, baseline)
    after = summarize(new, model)
    if before["excluded"] or after["excluded"]:
        raise ValueError("Incomplete evaluation. Resolve invalid seed(s) before reporting.")
    names = {f.name for f in old.glob("V4E*.json")}
    if names != {f.name for f in new.glob("V4E*.json")}:
        raise ValueError("Expected identical evaluation seeds")
    pairs = []
    for name in sorted(names):
        a, b = (json.loads((folder/name).read_text(encoding="utf-8")) for folder in (old, new))
        if a["ppo"] != b["ppo"] or a["worlds"] != worlds or b["worlds"] != worlds:
            raise ValueError(f"Different control trajectory or search budget: {name}")
        rows = {"ppo": a["ppo"], "v4": a["v4"], "paired": b["v4"]}
        pairs.append(dict(seed=a["seed"], **{
            k: dict(won=r["won"], floor=r["floor"], uses=len(r["used"]))
            for k, r in rows.items()}))
    return dict(n=len(pairs), worlds=worlds, ppo=before["ppo"],
                v4=before["v4"], paired=after["v4"],
                paired_vs_ppo=dict(gained=after["gained"], lost=after["lost"]),
                paired_vs_v4=dict(gained=sum(r["paired"]["won"] and not r["v4"]["won"] for r in pairs),
                                  lost=sum(r["v4"]["won"] and not r["paired"]["won"] for r in pairs)),
                decisions=dict(v4=before["decisions"], paired=after["decisions"]), seeds=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "new", "baseline", "model", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--worlds", type=int, required=True)
    cli.add_argument("--stock-reference", type=Path, help="Optional V4 train.zip for a fixed inventory diagnostic")
    args = cli.parse_args()
    report = compare(args.old, args.new, json.loads(args.baseline.read_text(encoding="utf-8")),
                     json.loads(args.model.read_text(encoding="utf-8")), args.worlds)
    if args.stock_reference:
        with zipfile.ZipFile(args.stock_reference) as z:
            states = [x for name in z.namelist() if name.endswith(".json")
                      for x in json.loads(z.read(name))["states"]]
        report["remove_one"] = {name: sensitivity(RunValue.load(path), states) for name, path in
                                (("v4", args.baseline), ("paired", args.model))}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "seeds"}, indent=2))
