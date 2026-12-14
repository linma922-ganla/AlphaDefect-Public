"""只读 train / valid 两个数据集，拟合药水省血模型并按验证集选轮次。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from potion_dataset import COST, FEATURES, POTIONS, VERSION, WEIGHT, cases, read_rows
from sts2rl.potion_value import PotionValue, load_potion_value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, split, count=None):
    rows = read_rows(path)
    expected = cases(split, count)
    if [(r["seed"], r["potion"]) for r in rows] != expected:
        raise ValueError(f"{split} 数据有缺失、重复、错序或跨集合种子")
    for r in rows:
        if r["B"]["used"] or not r["samples"] or r["samples"][0]["step"] != 0:
            raise ValueError(f"{r['seed']} 持有轨迹不完整")
        last = -1
        for s in r["samples"]:
            x = s["x"]
            if (not last < s["step"] < len(r["actions"]) or s["defer"] != r["actions"][s["step"]]
                    or s["use"] == s["defer"] or s["U"]["used"] != 1
                    or len(x) != len(FEATURES) or not np.isfinite(x).all()
                    or x[:len(POTIONS)] != [float(r["potion"] == p) for p in POTIONS]):
                raise ValueError(f"{r['seed']} 的动作或特征有误")
            last = s["step"]
    return rows


def benefit(r, s):
    # D 仍有机会在后面消耗药水。U 本瓶的成本在决策时统一扣除。
    def value(y):
        return y["hp"] if y["won"] else -75
    return value(s["U"]) - max(value(r["B"]), value(s["D"]) - COST * s["D"]["used"])


def tensors(rows):
    x, y, w = [], [], []
    for r in rows:
        for s in r["samples"]:
            x.append(s["x"])
            y.append(benefit(r, s))
            w.append(1 / len(r["samples"]))  # 避免分歧多、战斗长的种子主导损失
    return tuple(torch.tensor(a, dtype=torch.float32) for a in (x, y, w))


@torch.inference_mode()
def metrics(net, batch):
    x, y, w = batch
    pred = net(x)
    err = pred - y
    return {"n": len(x), "rmse": float((err.square() @ w / w.sum()).sqrt()),
            "mae": float(err.abs() @ w / w.sum()), "positive": int((y > COST).sum()),
            "pred_positive": int((pred > COST).sum()),
            "true_positive": int(((pred > COST) & (y > COST)).sum())}


def fit(train, valid, seed=20261214, epochs=120):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    x, y, w = train
    net = PotionValue(x.size(1))
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    best = float("inf")
    history, best_epoch, best_state = [], 0, None
    w = w / w.mean()
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = ((net(x[idx]) - y[idx]).square() * w[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        net.eval()
        train_rmse, val_rmse = metrics(net, train)["rmse"], metrics(net, valid)["rmse"]
        history.append(dict(epoch=epoch, train_rmse=train_rmse, valid_rmse=val_rmse))
        if val_rmse < best:
            best, best_epoch, best_state = val_rmse, epoch, copy.deepcopy(net.state_dict())
        if epoch - best_epoch >= 18:
            break
    net.load_state_dict(best_state)
    return net.eval(), best_epoch, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {s: args.data / f"{s}.jsonl.gz" for s in ("train", "valid")}
    rows = {s: checked(f, s) for s, f in paths.items()}
    if {r["seed"] for r in rows["train"]} & {r["seed"] for r in rows["valid"]}:
        raise ValueError("训练集与验证集重叠")
    batches = {s: tensors(r) for s, r in rows.items()}
    net, epoch, history = fit(batches["train"], batches["valid"])
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(seed=20261214, version=VERSION, weight=WEIGHT, cost=COST, worlds=4, best_epoch=epoch,
                  datasets={s: sha(p) for s, p in paths.items()})
    checkpoint = args.out / "potion_value.pt"
    torch.save(dict(format=1, features=list(FEATURES), state=net.state_dict(), config=config), checkpoint)
    loaded, _ = load_potion_value(checkpoint, FEATURES)
    with torch.inference_mode():
        torch.testing.assert_close(net(batches["valid"][0]), loaded(batches["valid"][0]), rtol=0, atol=0)
    report = dict(config=config, metrics={s: metrics(loaded, b) for s, b in batches.items()}, history=history)
    (args.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("best epoch", epoch, "metrics", report["metrics"])


if __name__ == "__main__":
    main()
