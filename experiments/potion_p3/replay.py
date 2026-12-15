"""Defect v0.111.0. Summarize author replays by room, never by repeated menu frame."""

import argparse
import csv
import gzip
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "game-v0.111.0/python"))

from sts2env.protocol import ActionKind as A
from sts2env.protocol import DecisionKind as D
from sts2env.protocol import TokenKind as T

spec = importlib.util.spec_from_file_location(
    "dynamic", ROOT / "python/sts2rl/potion_dynamic.py"
)
dynamic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dynamic)

ROOMS = {1: "monster", 2: "elite", 3: "boss"}
VERSIONS = (103049, 130051)


def menu(d):
    """Classify only *legal* actions. Hidden full-slot reward ID is unavailable in JSONL."""
    if d["g"][8] or d["d"] not in (D.REWARDS, D.SHOP):
        return None
    take = A.TAKE_REWARD if d["d"] == D.REWARDS else A.BUY
    types = []
    for action, obj, *_ in d["c"]:
        if action == take and obj and obj[0] == T.POTION:
            types.append("take" if take == A.TAKE_REWARD else "buy")
        elif action == A.DISCARD_POTION:
            types.append("discard")
        elif action == A.USE_POTION:
            types.append("use")
        elif action == A.LEAVE:
            types.append("leave")
        else:
            types.append("other")
    if not set(types).intersection({"take", "buy", "discard"}):
        return None
    return types


def clean(types, shop):
    # LEAVE also skips all other unclaimed items. Never use this as a pure
    # potion contrast while a card, gold or relic reward remains.
    return (
        "leave" in types
        and (shop or "other" not in types)
        and ("discard" in types or ("buy" if shop else "take") in types)
    )


def window(act, floor, supply):
    return int(any((act, floor + j) in supply for j in (1, 2, 3)))


def state(d, types, t):
    g = d["g"]
    return dict(
        t=t,
        hp=g[2],
        max_hp=g[3],
        gold=g[4],
        deck=len(d.get("deck", [])),
        relics=len(d["rel"]),
        held=len(d["pot"]),
        ids=" ".join(str(p[0]) for p in d["pot"]),
        full=int("discard" in types),
        first=types[d["a"]],
    )


def extract(path, version):
    with gzip.open(path, "rb") as f:
        h = json.loads(next(f))
        if h["version"] != version or path.name.split(".")[0] != h["seed"]:
            raise ValueError(path)
        # One point per menu kind and floor, even when revisited after freeing a slot.
        events = {}
        fights = h["combats"]
        keys = [(r["act"] + 1, r["floor"]) for r in fights]
        if len(set(keys)) != len(keys):
            raise ValueError(("duplicate fight floor", path, keys))
        kset = set(keys)
        visited = set()
        pending = None
        for t, line in enumerate(f):
            # Only parse the two menu types (fallback for re-formatted JSON).
            if pending is not None:
                post = sorted(p[0] for p in json.loads(line)["pot"])
                start = sorted(map(int, pending["ids"].split()))
                pending["same_after_take"] = int(start == post)
                pending["net_out"] = " ".join(
                    str(i) for i in sorted(set(start)) if start.count(i) > post.count(i)
                )
                pending = None
            if line.startswith(b'{"d":') and not line.startswith(
                (b'{"d":5,', b'{"d":8,', b'{"d": 5,', b'{"d": 8,')
            ):
                continue
            d = json.loads(line)
            if d["d"] not in (D.REWARDS, D.SHOP):
                continue
            act, floor = d["g"][0] + 1, d["g"][1]
            shop = d["d"] == D.SHOP
            if not shop and d["g"][9] in ROOMS:
                visited.add((act, floor))
            types = menu(d)
            if not types:
                continue
            key = act, floor, shop
            if key not in events:
                loc = "shop" if shop else ROOMS.get(d["g"][9], "other")
                events[key] = dict(
                    version=version,
                    seed=h["seed"],
                    act=act,
                    floor=floor,
                    room=loc,
                    **state(d, types, t),
                    obtained=0,
                    discarded=0,
                    drop_id=None,
                    same_after_take=None,
                    net_out="",
                    used=0,
                    anchor=-1,
                )
            rec = events[key]
            action = types[d["a"]]
            if action in ("buy", "take"):
                pending = rec
            rec["obtained"] |= int(action in ("buy", "take"))
            if action == "discard" and not rec["discarded"]:
                rec["drop_id"] = d["c"][d["a"]][1][1]
            rec["discarded"] |= int(action == "discard")
            rec["used"] |= int(action == "use")
            if (
                rec["anchor"] == -1
                and clean(types, shop)
                and action in ("take", "buy", "discard", "leave")
            ):
                rec["anchor"] = t
        if t + 1 != h["steps"]:
            raise ValueError(("incomplete", path, t + 1, h["steps"]))
    supply = {
        (a, fl)
        for (a, fl, shop), e in events.items()
        if not shop and (a, fl) in kset and e["room"] in ROOMS.values()
    }
    taken = {
        (a, fl)
        for (a, fl, shop), e in events.items()
        if not shop and e["obtained"] and (a, fl) in supply
    }
    for (a, fl, shop), e in events.items():
        e["refill3"] = window(a, fl, supply)
        e["get3"] = window(a, fl, taken)
        e["win"] = int(h["win"])
        e["prev3"] = sum((a, fl - j) in supply for j in (1, 2, 3))
        e["seen3"] = sum((a, fl - j) in kset for j in (1, 2, 3))
        if (
            not shop
            and (a, fl) in supply
            and e["room"] != fights[keys.index((a, fl))]["room"].lower()
        ):
            raise ValueError(("unexpected room", path, a, fl))
        if not shop and (a, fl) not in kset:
            e["room"] = "other"
    diag = Counter()
    for j, ((a, fl), fight) in enumerate(zip(keys, fights)):
        room = fight["room"].lower()
        cell = a, room
        diag[cell, "entered"] += 1
        diag[cell, "reward_menu"] += int((a, fl) in visited)
        diag[cell, "supply"] += int((a, fl) in supply)
        diag[cell, "taken"] += int((a, fl) in taken)
        e = events.get((a, fl, False))
        if e and (a, fl) in supply:
            diag[cell, "full"] += e["full"]
            diag[cell, "full_taken"] += e["full"] * e["obtained"]
            diag[cell, "full_discard"] += e["full"] * e["discarded"]
            diag[cell, "full_use"] += e["full"] * e["used"]
            diag[cell, "anchor"] += int(e["anchor"] >= 0)
        if j + 1 < len(fights):
            nxt = fights[j + 1]
            second = (
                room == "boss"
                and a == 3
                and j > 0
                and fights[j - 1]["room"] == "Boss"
                and keys[j - 1][0] == 3
            )
            forecast = dynamic.next_room(a, room, second)
            diag[cell, "with_next"] += 1
            diag[cell, "match"] += int(
                forecast is not None
                and forecast[:2] == (nxt["act"] + 1, nxt["room"].lower())
            )
    return list(events.values()), diag, int(h["win"])


def save(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("--out", type=Path, default=Path("."))
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    cells, totals, held = [], [], []
    vocab = json.loads((a.records / "data/vocab.json").read_text(encoding="utf-8"))
    for version in VERSIONS:
        base = a.records / "evaluations" / f"v{version}"
        files = sorted((base / "replays").glob("RT*.jsonl.gz"))
        if [f.name for f in files] != [f"RT{i:04d}.jsonl.gz" for i in range(1000)]:
            raise ValueError("expected 1,000 full RT games")
        diag = Counter()
        events, wins = [], 0
        for path in files:
            rows, d, w = extract(path, version)
            events.extend(rows)
            diag.update(d)
            wins += w
        with open(base / "summary/runs.csv") as f:
            if wins != sum(r["result"] == "win" for r in csv.DictReader(f)):
                raise ValueError("manifest disagreement")
        fields = "entered reward_menu supply taken full full_taken full_discard full_use anchor with_next match".split()
        for cell in dynamic.CELLS:
            cells.append(
                dict(
                    version=version,
                    act=cell[0],
                    room=cell[1],
                    **{k: diag[cell, k] for k in fields},
                )
            )
        save(a.out / f"points_{version}.csv", events)
        for context in ("combat_reward", "shop", "other"):
            for full in (0, 1):
                sub = [
                    r
                    for r in events
                    if (
                        ("combat_reward" if r["room"] in ROOMS.values() else r["room"])
                        == context
                    )
                    and r["full"] == full
                ]
                totals.append(
                    dict(
                        version=version,
                        wins=wins,
                        context=context,
                        full=full,
                        points=len(sub),
                        seeds=len({r["seed"] for r in sub}),
                        same_after_take=sum(r["same_after_take"] == 1 for r in sub),
                        no_post=sum(
                            r["obtained"] and r["same_after_take"] is None for r in sub
                        ),
                        anchors=sum(r["anchor"] >= 0 for r in sub),
                        anchor_obtained=sum(
                            r["obtained"] for r in sub if r["anchor"] >= 0
                        ),
                        **{
                            k: sum(r[k] for r in sub)
                            for k in (
                                "obtained",
                                "discarded",
                                "used",
                                "refill3",
                                "get3",
                            )
                        },
                    )
                )
        full = [r for r in events if r["room"] in ROOMS.values() and r["full"]]
        by_type = {}
        for r in full:
            for i in set(map(int, r["ids"].split())):
                by_type.setdefault(i, []).append(r)
        for i, sub in sorted(by_type.items()):
            if not vocab[i]["key"].startswith("POTION."):
                raise ValueError(("unexpected potion id", i))
            held.append(
                dict(
                    version=version,
                    potion=vocab[i]["key"],
                    points=len(sub),
                    seeds=len({r["seed"] for r in sub}),
                    fewer_after_take=sum(str(i) in r["net_out"].split() for r in sub),
                    first_discard=sum(r["drop_id"] == i for r in sub),
                )
            )
        print(version, wins, len(events), "points", flush=True)
    save(a.out / "inventory.csv", held)
    save(a.out / "scenes.csv", cells)
    save(a.out / "menus.csv", totals)


if __name__ == "__main__":
    main()
