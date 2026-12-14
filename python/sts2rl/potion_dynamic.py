"""Two-fight potion valuation. The policy never receives the actual draw or test outcomes."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np

FAIRY = "FAIRY_IN_A_BOTTLE"
FAIRY_HP = int(0.30 * 75)
ROOMS = ("monster", "elite", "boss")
CELLS = tuple((act, room) for act in (1, 2, 3) for room in ROOMS)
RARITY = {"Common": 0.65, "Uncommon": 0.25, "Rare": 0.10}
MODES = ("baseline", "fixed3", "no_refill", "dynamic")


def next_room(act, room, second=False):
    """Explicit two-fight itinerary, not a forecast of a natural map route."""
    if room == "monster":
        return act, "elite", False
    if room == "elite":
        return act, "boss", False
    if act < 3:
        return act + 1, "monster", False
    return None if second else (3, "boss", True)


def entry_hp(act, room, hp):
    if hp > 0 and room == "boss" and act < 3:
        return hp + (75 - hp) * 4 // 5
    return hp


def drop_probability(act, room, odds):
    if act == 3 and room == "boss":
        return 0.0
    return min(1.0, max(0.0, odds + (0.125 if room == "elite" else 0.0)))


def pool_probabilities(pool):
    counts = Counter(p["rarity"] for p in pool)
    weights = {p["id"]: RARITY[p["rarity"]] / counts[p["rarity"]] for p in pool}
    if set(counts) != set(RARITY) or len(weights) != len(pool) or abs(sum(weights.values()) - 1) > 1e-8:
        raise ValueError("Invalid Defect potion pool")
    return weights


def design(act, room, second, hp, full, potion, types):
    """Partially pooled ridge features. Hold-out potion types use the eight-type mean."""
    cell = np.eye(9)[CELLS.index((act, room))]
    kind = (
        np.eye(len(types))[types.index(potion)]
        if potion in types
        else np.full(len(types), 1.0 / len(types))
    )
    h = (hp - 52.5) / 22.5
    return np.concatenate(
        (
            [1.0, h, float(full), float(second)],
            cell,
            kind,
            np.outer(cell, kind).ravel(),
            h * cell,
            h * kind,
        )
    )


def targets(arms):
    # Difference between playing now / delaying and carrying an unusable bottle.
    # No future price for this bottle is credited inside its own training target.
    def score(a):
        if not a["won"]:
            return 0
        return a["hp"] + FAIRY_HP * a["inv"].count(FAIRY)

    return [score(arms[k]) - score(arms["B"]) for k in ("U", "D")]


class InventoryModel:
    """Expected post-reward value of a two-slot inventory at the next encounter."""

    def __init__(self, config):
        if config.get("format") != 2:
            raise ValueError("Wrong inventory model format")
        self.weights = np.asarray(config["weights"], dtype=np.float64)
        self.types = config["types"]
        self.pool = config["pool"]
        if self.weights.shape != (4 + 2 * len(CELLS) + (len(CELLS) + 2) * len(self.types), 2):
            raise ValueError("Wrong feature schema")
        if (
            not np.isfinite(self.weights).all()
            or not all(0 < p <= 1 for p in self.pool.values())
            or abs(sum(self.pool.values()) - 1) > 1e-8
        ):
            raise ValueError("Invalid inventory model")

        self.value = lru_cache(maxsize=4096)(self.value)

    def value(self, nxt, hp, full, potion):
        if nxt is None:
            return 0.0
        if potion == FAIRY:
            return float(FAIRY_HP)
        if potion not in self.types:
            potion = None
        pred = design(*nxt, hp, full, potion, self.types) @ self.weights
        return float(np.clip(pred.max(), 0, 75))

    def refill(self, nxt, hp, inventory, offer, full):
        """Keep passive fairies, retain ties, replace only for a strict improvement."""
        inv = list(inventory)
        if not offer or nxt is None:
            return inv, "none"
        if len(inv) < 2:
            return inv + [offer], "take"
        replaceable = [i for i, p in enumerate(inv) if p != FAIRY]
        if not replaceable:
            return inv, "skip"
        price = lambda p: self.value(nxt, hp, full, p)
        i = min(replaceable, key=lambda j: price(inv[j]))
        if offer == FAIRY or price(offer) > price(inv[i]):
            inv[i] = offer
            return inv, "swap"
        return inv, "skip"

    def stock(self, nxt, hp, inv, full, probability):
        """Price both branches after the same random offer. Avoid double counting drops."""
        if nxt is None:
            return 0.0

        def val(items):
            return sum(self.value(nxt, hp, full, p) for p in items)

        before = val(inv)
        if probability == 0:
            return before
        expected = sum(w * val(self.refill(nxt, hp, inv, new, full)[0]) for new, w in self.pool.items())
        return before + probability * (expected - before)

    def price(self, case, hp=None):
        """Cost at matched post-combat HP, for diagnostics. During search use each arm's own HP."""
        act, room = case["act"], case["room"]
        nxt = next_room(act, room, case["second"])
        h = entry_hp(act, room, case["hp"] if hp is None else hp)
        inv = case["potions"]
        full = FAIRY in inv
        prob = drop_probability(act, room, case["odds"])
        raw = self.value(nxt, h, full, inv[0])
        net = self.stock(nxt, h, inv, full, prob) - self.stock(nxt, h, inv[1:], full, prob)
        if abs(raw - net) < 1e-10:
            net = raw
        return {"retain": raw, "relief": raw - net, "cost": net, "probability": prob}

    def score(self, case, result, mode):
        if not result["won"]:
            return (0, 0.0)
        act, room = case["act"], case["room"]
        nxt = next_room(act, room, case["second"])
        hp = entry_hp(act, room, result["hp"])
        inv = result["inv"]
        if nxt is None:
            return (1, float(hp))
        if mode == "fixed3":
            return (1, hp + sum(FAIRY_HP if p == FAIRY else 3.0 for p in inv))
        if mode not in ("dynamic", "no_refill"):
            raise ValueError(mode)
        prob = drop_probability(act, room, case["odds"]) if mode == "dynamic" else 0.0
        return (1, hp + self.stock(nxt, hp, inv, FAIRY in inv, prob))

    def decide(self, case, point, probes, mode):
        """Returns U or D. B is only a comparator, never a commitment to a future action."""
        if "use" not in point:
            return "D", {}
        if mode == "baseline":
            return ("U" if point["base"] == point["use"] else "D"), {}
        if not probes:
            raise ValueError("Missing independent simulations")
        scores = {}
        for arm in ("U", "D", "B"):
            pairs = [self.score(case, row[arm], mode) for row in probes]
            scores[arm] = (sum(p[0] for p in pairs), round(sum(p[1] for p in pairs) / len(pairs), 8))
        return ("U" if scores["U"] > max(scores["D"], scores["B"]) else "D"), scores
