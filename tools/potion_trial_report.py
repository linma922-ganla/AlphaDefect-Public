"""合并不重叠的配对实验分片，并导出可直接核算的逐场结果。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

MODES = ("baseline", "cards", "gated")


def summarize(rows):
    for mode in MODES:
        wins = sum(r[mode]["won"] for r in rows)
        uses = sum(r[mode]["used"] for r in rows)
        delta = [r[mode]["hp"] - r["baseline"]["hp"] for r in rows if r[mode]["won"] and r["baseline"]["won"]]
        print(mode, f"获胜 {wins}/{len(rows)}，耗药 {uses}，双方均胜时 ΔHP 合计 {sum(delta):+d}，"
              f"血量更多/相同/更少 {sum(d > 0 for d in delta)}/{delta.count(0)}/{sum(d < 0 for d in delta)}")


def compact(r):
    out = {k: r[k] for k in ("seed", "potion", "start_hp")}
    out["enemies"] = "+".join(x.removeprefix("MONSTER.") for x in r["enemies"])
    for mode in MODES:
        for k in ("won", "hp", "used"):
            out[f"{mode}_{k}"] = int(r[mode][k])
    probes = r["gated"].get("probes", [])
    out["probes"] = len(probes)
    accepted = next((p for p in probes if p["accepted"]), None)
    for k in ("step", "target"):
        out[f"accepted_{k}"] = accepted[k] if accepted else ""
    for k in ("U", "D", "B"):
        out[f"accepted_{k}_hp"] = "|".join(str(x["hp"]) for x in accepted[k]) if accepted else ""
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.inputs:
        with path.open(encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f)
    if not rows or len({(r["seed"], r["potion"]) for r in rows}) != len(rows):
        parser.error("数据为空或有重复的种子和药水组合")
    rows.sort(key=lambda r: (r["seed"], r["potion"]))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(compact(rows[0])), lineterminator="\n")
        writer.writeheader()
        writer.writerows(compact(r) for r in rows)
    summarize(rows)
    for p in sorted({r["potion"] for r in rows}):
        print(p)
        summarize([r for r in rows if r["potion"] == p])
    probes = [p for r in rows for p in r["gated"].get("probes", [])]
    print("分歧", len(probes), "接受", sum(p["accepted"] for p in probes),
          "每个分歧的推演未来数分布", dict(Counter(len(p["U"]) for p in probes)))


if __name__ == "__main__":
    main()
