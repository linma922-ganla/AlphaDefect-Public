"""核对学习数据、盲测轨迹与模型，生成汇总及按种子配对的区间。无需运行模拟器。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch

from potion_dataset import COST, FEATURES, POTIONS, SPLITS, read_rows
from potion_eval import MODES, choose_floor, totals
from potion_fit import checked, metrics, sha, tensors
from sts2rl.potion_value import load_potion_value


def verify_replay(dataset, replay, modes):
    if len(dataset) != len(replay):
        raise ValueError("战斗数不同")
    for d, r in zip(dataset, replay):
        if (r["seed"], r["potion"]) != (d["seed"], d["potion"]):
            raise ValueError("战斗与数据不匹配")
        # 留药、原策略和分支 U 均来自另一轮采样，与不读标签的实战评测独立核对。
        events = {s["step"]: s for s in d["samples"]}
        for m in modes:
            actual = r[m]
            if m == "baseline":
                expected = d["baseline"]
            elif actual["step"] == -1:
                expected = d["B"]
            else:
                s = events[actual["step"]]
                if actual["action"] != s["use"]:
                    raise ValueError(f"{r['seed']} {m} 动作与标注不同")
                expected = s["U"]
            if any(expected[k] != actual[k] for k in ("won", "hp", "used", "steps")):
                raise ValueError(f"{r['seed']} {m} 独立回放与标注不同")
            if m.startswith("learn_") or m == "trained":
                if actual["step"] >= 0 and not any(
                    t["step"] == actual["step"] and m in t["request"] and t["probe"]["accepted"]
                    for t in r["trace"]
                ):
                    raise ValueError("新策略喝药前缺少通过的反事实筛选")


def paired(rows, candidate, ref):
    hp = np.array([r[candidate]["hp"] - r[ref]["hp"] for r in rows])
    used = np.array([r[candidate]["used"] - r[ref]["used"] for r in rows])
    both = np.array([r[candidate]["won"] and r[ref]["won"] for r in rows])
    # 每个种子只分配一种药水。药水内对种子有放回抽样，每次保留全套配对。
    rng = np.random.default_rng(20261214)
    grouped = [np.array([i for i, r in enumerate(rows) if r["potion"] == p and both[i]]) for p in POTIONS]
    if any(len(g) == 0 for g in grouped):
        raise ValueError("缺少成对胜场")
    delta = np.column_stack([hp, used, hp - COST*used])
    sample = np.zeros((10000, 3), dtype=np.float64)
    for idx in grouped:
        draw = rng.choice(idx, (len(sample), len(idx)))
        sample += delta[draw].sum(1)
    ci = np.quantile(sample / both.sum(), [0.025, 0.975], axis=0)
    result = dict(both=int(both.sum()), hp_more=int(sum(both & (hp > 0))),
                  hp_same=int(sum(both & (hp == 0))), hp_less=int(sum(both & (hp < 0))),
                  extra_bottle_without_hp=int(sum(both & (used > 0) & (hp <= 0))))
    for j, k in enumerate(("hp", "used", "net")):
        result[k] = dict(total=float(delta[both, j].sum()), mean=float(delta[both, j].mean()),
                         ci95=ci[:, j].tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="包含 data、model、eval 的目录")
    root = parser.parse_args().dir
    torch.set_num_threads(1)
    paths = {s: root / "data" / f"{s}.jsonl.gz" for s in SPLITS}
    splits = {s: checked(p, s) for s, p in paths.items()}
    all_seeds = [r["seed"] for rows in splits.values() for r in rows]
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("种子重叠")
    ckpt = root / "model/potion_value.pt"
    net, cfg = load_potion_value(ckpt, FEATURES)
    out = root / "eval"
    policy = json.loads((out / "policy.json").read_text())
    if policy["sha256"]["model"] != sha(ckpt) or any(sha(paths[s]) != cfg["datasets"][s] for s in ("train", "valid")):
        raise ValueError("文件与训练记录不符")
    valid = read_rows(out / "eval-valid.jsonl.gz")
    verify_replay(splits["valid"], valid, policy["valid"].keys())
    if choose_floor(valid) != policy["floor"] or any(totals(valid, k) != v for k, v in policy["valid"].items()):
        raise ValueError("验证汇总不一致")
    test = read_rows(out / "eval-test.jsonl.gz")
    verify_replay(splits["test"], test, MODES)
    summary = dict(seed_count=len(all_seeds), selected_floor=policy["floor"], cost=COST,
                   model_parameters=sum(p.numel() for p in net.parameters()), splits={})
    _, y, w = tensors(splits["train"])
    const = float(y @ w / w.sum())
    for s, data in splits.items():
        batch = tensors(data)
        _, y, w = batch
        stats = metrics(net, batch)
        stats.update(constant_rmse=float(((y-const).square() @ w / w.sum()).sqrt()),
                     fights=len(data), potions=dict(Counter(d["potion"] for d in data)),
                     samples_differing_db=sum(d["B"] != event["D"] for d in data for event in d["samples"]))
        summary["splits"][s] = stats
    summary["test"] = {m: totals(test, m) for m in MODES}
    summary["comparisons"] = {m: paired(test, "trained", m) for m in MODES if m != "trained"}
    summary["potions"] = {p: {m: totals([r for r in test if r["potion"] == p], m)
                              for m in MODES} for p in POTIONS}
    summary["shared_probes"] = sum("probe" in t for r in test for t in r["trace"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (out / "test.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        keys = ("won", "hp", "used", "step", "action", "probes")
        writer.writerow(["seed", "potion", "enemies", *[m+"_"+k for m in MODES for k in keys]])
        for r, d in zip(test, splits["test"]):
            writer.writerow([r["seed"], r["potion"], "+".join(d["enemies"]),
                             *[int(r[m][k]) for m in MODES for k in keys]])
    print(json.dumps({k: summary[k] for k in ("test", "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
