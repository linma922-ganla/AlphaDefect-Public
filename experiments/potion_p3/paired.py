"""Opt-in P3 full-slot intervention. Requires the author's v0.111.0 game host.
No Rust fallback, no training changes. See README for the estimand and limitations.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / "game-v0.111.0"
sys.path[:0] = [str(GAME / "tools"), str(GAME / "python")]
from branch_check import raw, same_obs
from branch_label import MAX_STEPS, RESET
from sts2env import env
from sts2env.protocol import ActionKind as A
from sts2env.protocol import DecisionKind as D
from sts2env.protocol import TokenKind as T
from sts2env.protocol import Zone, parse
from sts2rl.actor import MODE_RUN
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import ModelConfig, PolicyValueNet, load_state

VOCAB = (GAME / "engine/catalog/vocab.txt").read_text().splitlines()
FAIRY = VOCAB.index("POTION.FAIRY_IN_A_BOTTLE")
WEIGHT = next(
    line.split()[0]
    for line in (ROOT / "weights/SHA256SUMS_core.txt").read_text().splitlines()
    if line.split()[-1] == "student_e_v165018.pt"
)


def load(path, device):
    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHT:
        raise ValueError(
            "requires weights-v1 student_e_v165018.pt with published SHA256"
        )
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"]))
    load_state(net, blob["state"])
    return net.eval().to(device)


def logits(net, device, o):
    batch = collate_ragged(Ragged.from_obs([o], np.full(1, MODE_RUN))).to(device)
    with torch.no_grad():
        scores = net(batch)[0][0, : o.num_actions].cpu().numpy()
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    return scores


def potions(o, zone):
    return [int(row[1]) for row in o.tok_ints if row[0] == T.POTION and row[2] == zone]


def bottle(o, j, zone):
    idx = int(o.cand_ints[j, 1])
    if 0 <= idx < len(o.tok_ints):
        k, vid, z = o.tok_ints[idx, :3]
        if k == T.POTION and z == zone:
            return int(vid)
    return None


def eligible(o, scores):
    """Only one pending bottle, real full slots, a LEAVE. Other rewards stay available."""
    if o.in_combat or o.decision != D.REWARDS or int(o.header[0]) != 19:
        return None
    g = o.tok_feats[0]
    if int(g[14]) not in (1, 2, 3) or int(g[11]) != len(potions(o, Zone.ALLY)):
        return None
    offers = potions(o, Zone.OFFER)
    kinds = list(o.cand_ints[:, 0])
    if len(offers) != 1 or offers[0] <= 1 or kinds.count(A.LEAVE) != 1:
        return None
    if any(
        k == A.TAKE_REWARD and bottle(o, i, Zone.OFFER) is not None
        for i, k in enumerate(kinds)
    ):
        return None
    if not set(kinds) <= {A.LEAVE, A.DISCARD_POTION, A.USE_POTION, A.TAKE_REWARD}:
        return None
    actions = [
        i
        for i, k in enumerate(kinds)
        if k == A.DISCARD_POTION
        and bottle(o, i, Zone.ALLY) not in (None, 0, 1, FAIRY, offers[0])
    ]
    if not actions:
        return None
    # A pre-outcome policy, never select the best outcome after simulating.
    ranked = sorted(actions, key=lambda j: -float(scores[j]))
    return dict(
        swap=ranked[0], options=ranked, offer=offers[0], mixed=A.TAKE_REWARD in kinds
    )


def keep_action(o, scores):
    # Preserve cards, gold, relics and leaving. Do not discard other rewards to force "keep".
    ids = [
        i
        for i, c in enumerate(o.cand_ints)
        if c[0] not in (A.DISCARD_POTION, A.USE_POTION)
        and not (c[0] == A.TAKE_REWARD and bottle(o, i, Zone.OFFER) is not None)
    ]
    if not ids:
        raise ValueError("no legal keep action")
    return max(ids, key=lambda i: float(scores[i]))


def force_swap(o, plan, j, step):
    if j not in plan["options"]:
        raise ValueError("ineligible discard")
    old = potions(o, Zone.ALLY)
    old.remove(bottle(o, j, Zone.ALLY))
    after = step(j)
    if (
        after.done
        or after.stuck
        or after.decision != D.REWARDS
        or after.floor != o.floor
        or after.act != o.act
    ):
        raise ValueError("discard changed menu")
    actions = [
        k
        for k, row in enumerate(after.cand_ints)
        if row[0] == A.TAKE_REWARD and bottle(after, k, Zone.OFFER) == plan["offer"]
    ]
    if len(actions) != 1:
        raise ValueError("offered potion unavailable after discard")
    new = step(actions[0])
    if (
        new.stuck
        or new.done
        or sorted(potions(new, Zone.ALLY)) != sorted(old + [plan["offer"]])
    ):
        raise ValueError("swap did not deliver the exact inventory")
    return new


def paired_world(run, seed, point, salt, policy, cap=MAX_STEPS):
    tape, original, plan = point
    obs = parse(original)
    result = {}

    def step(i):
        return parse(raw(run, dict(op="step", action=int(i))))

    for arm in ["ppo", "keep"] + [f"swap_{j}" for j in plan["options"]]:
        b = raw(run, dict(RESET, seed=seed, replay=tape, branch=salt))
        if not same_obs(original, b):
            raise ValueError("public frame changed on replay or branch")
        o = parse(b)
        if arm.startswith("swap_"):
            o = force_swap(o, plan, int(arm[5:]), step)
        refill = collected = False
        for _ in range(cap):
            if o.stuck:
                raise ValueError("engine stuck")
            if o.done:
                result[arm] = dict(
                    win=int(o.victory),
                    floor=o.floor,
                    act=o.act + 1,
                    refill3=int(refill),
                    get3=int(collected),
                )
                break
            scores = policy(o)
            lock = (
                arm == "keep"
                and o.decision == D.REWARDS
                and o.act == obs.act
                and o.floor == obs.floor
            )
            a = keep_action(o, scores) if lock else int(scores.argmax())
            if (
                o.decision == D.REWARDS
                and o.act == obs.act
                and 1 <= o.floor - obs.floor <= 3
                and int(o.tok_feats[0, 14]) in (1, 2, 3)
            ):
                take = [
                    i
                    for i, c in enumerate(o.cand_ints)
                    if c[0] == A.TAKE_REWARD and bottle(o, i, Zone.OFFER) is not None
                ]
                refill |= bool(take) or A.DISCARD_POTION in o.cand_ints[:, 0]
                collected |= a in take
            o = step(a)
        else:
            raise ValueError("step limit")
    return result


def collect(run, seed, policy, salts):
    rng = random.Random("p3-v1|" + seed)
    b = raw(run, dict(RESET, seed=seed))
    tape, picked, n = [], None, 0
    seen = set()
    for _ in range(MAX_STEPS):
        o = parse(b)
        if o.stuck:
            raise ValueError("base stuck")
        if o.done:
            break
        scores = policy(o)
        plan = eligible(o, scores)
        floor = (o.act, o.floor)
        if plan and floor not in seen:
            seen.add(floor)
            n += 1
            if rng.randrange(n) == 0:
                picked = (tape.copy(), b, plan)
        a = int(scores.argmax())
        tape.append(a)
        b = raw(run, dict(op="step", action=a))
    else:
        raise ValueError("base step limit")
    if picked is None:
        return dict(seed=seed, status="no_point")
    tape, b, plan = picked
    o = parse(b)
    # Keep all assigned salts in the same seed cluster, fail the entire seed on any invalid arm.
    worlds = []
    for salt in rng.sample(range(1, 2**31), salts):
        result = paired_world(run, seed, picked, salt, policy)
        worlds.append(dict(salt=salt, arms=result))
    return dict(
        status="ok",
        seed=seed,
        points=n,
        t=len(tape),
        act=o.act + 1,
        floor=o.floor,
        hp=o.hp,
        max_hp=o.max_hp,
        gold=o.gold,
        room=int(o.tok_feats[0, 14]),
        odds=float(o.tok_feats[0, 19]),
        slots=int(o.tok_feats[0, 11]),
        inventory=potions(o, Zone.ALLY),
        offer=plan["offer"],
        mixed=plan["mixed"],
        discard={f"swap_{j}": bottle(o, j, Zone.ALLY) for j in plan["options"]},
        primary="swap_" + str(plan["swap"]),
        worlds=worlds,
    )


def summarize(rows):
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("duplicate seed")
    ok = [r for r in rows if r["status"] == "ok"]
    out = {k: sum(r["status"] == k for r in rows) for k in ("ok", "no_point", "error")}
    if not ok:
        return out
    for control in ("keep", "ppo"):
        diffs = []
        for r in ok:
            pairs = [
                (w["arms"][r["primary"]]["win"], w["arms"][control]["win"])
                for w in r["worlds"]
            ]
            diffs.append(np.mean([x - y for x, y in pairs]))
        a = np.asarray(diffs)
        item = dict(
            delta=float(a.mean()),
            positive_seeds=int((a > 0).sum()),
            negative_seeds=int((a < 0).sum()),
        )
        if len(ok) >= 30 and (a != 0).sum() >= 10:
            rng = np.random.default_rng(1831)
            boot = [rng.choice(a, (50, len(a))).mean(axis=1) for _ in range(100)]
            item["bootstrap95"] = np.quantile(
                np.concatenate(boot), [0.025, 0.975]
            ).tolist()
        out["swap_minus_" + control] = item
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dll", type=Path, default=env.DEFAULT_DLL)
    ap.add_argument("--dotnet", type=Path, default=env.DOTNET)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--salts", type=int, default=2)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check-model", action="store_true")
    args = ap.parse_args()
    if min(args.games, args.salts) < 1 or args.start < 0:
        ap.error("invalid budget")
    torch.set_num_threads(2)
    net = load(args.ckpt, args.device)
    if args.check_model:
        print(
            "verified weight and loaded model",
            WEIGHT,
            sum(p.numel() for p in net.parameters()),
        )
        return
    if not args.dll.is_file() or not args.dotnet.is_file() or not args.out:
        ap.error("requires --out and installed v0.111.0 Sts2Headless + .NET 9")
    env.DOTNET = args.dotnet.resolve()
    rows = []

    def policy(o):
        return logits(net, args.device, o)

    with args.out.open("x", encoding="utf-8") as f:
        for i in range(args.start, args.start + args.games):
            seed = f"P3O{i:06d}"
            try:
                with env.Sts2Env(dll=args.dll.resolve(), engine="csharp") as run:
                    row = collect(run, seed, policy, args.salts)
            except (env.EngineError, ValueError) as exc:
                row = dict(seed=seed, status="error", reason=str(exc))
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
    print(json.dumps(summarize(rows), indent=2))
    if any(r["status"] == "error" for r in rows):
        raise SystemExit(
            "Incomplete pairs: check error records before interpreting results."
        )


if __name__ == "__main__":
    main()
