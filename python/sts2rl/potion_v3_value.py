"""Two-fight utility from a simulated first combat and the public scenario only."""

from __future__ import annotations

import numpy as np

from .potion_dynamic import (
    CELLS,
    FAIRY,
    InventoryModel,
    drop_probability,
    entry_hp,
    next_room,
)


def utility(result):
    return 1.0 + result["hp"] / 300.0 if result["won"] else 0.0


def refill(inventory_model, nxt, hp, inv, offer, capacity):
    """One offer, any slot count. Keep passive fairies and retain ties."""
    items = list(inv)
    if len(items) > capacity:
        raise ValueError("Inventory exceeds slot capacity")
    if not offer or nxt is None:
        return items, "none"
    if len(items) < capacity:
        return items + [offer], "take"
    candidates = [i for i, name in enumerate(items) if name != FAIRY]
    if not candidates:
        return items, "skip"

    def value(name):
        return inventory_model.value(nxt, hp, True, name)

    i = min(candidates, key=lambda j: value(items[j]))
    if offer == FAIRY or value(offer) > value(items[i]):
        items[i] = offer
        return items, "swap"
    return items, "skip"


def expected_stock(inventory, nxt, hp, inv, capacity, probability):
    """Average over the public reward pool, using the same refill rule as settlement."""
    if len(inv) > capacity:
        raise ValueError("Inventory exceeds slot capacity")

    def total(items):
        return sum(inventory.value(nxt, hp, len(items) == capacity, name) for name in items)

    before = total(inv)
    if not probability or nxt is None:
        return before
    after = sum(
        prob * total(refill(inventory, nxt, hp, inv, offer, capacity)[0])
        for offer, prob in inventory.pool.items()
    )
    return (1 - probability) * before + probability * after


def features(case, first, inventory):
    """Return None for resolved outcomes. Passing inventory=None is the HP-only ablation."""
    act, room = case["act"], case["room"]
    nxt = next_room(act, room, case["second"])
    if not first["won"] or nxt is None:
        return None

    hp = entry_hp(act, room, first["hp"])
    stock, counts = 0.0, []
    if inventory is not None:
        inv = first["inv"]
        p = drop_probability(act, room, case["odds"])
        stock = expected_stock(inventory, nxt, hp, inv, case.get("capacity", 2), p)
        counts = [inv.count(kind) / 5.0 for kind in (*inventory.types, FAIRY)]

    # Share an effective-HP curve across rooms, with room-specific corrections.
    # Shrink individual bottle effects more strongly than the common stock estimate.
    h = (hp + stock - 40.0) / 30.0
    common = np.array([1.0, h, min(h, 0.0), case["variant"] - 0.5])
    local = np.zeros((len(CELLS), len(common)))
    local[CELLS.index((act, room))] = common
    return np.concatenate((common, local.ravel(), [stock / 30.0], counts))


def predict(x, weights):
    # Preserve a strict preference for a surviving first arm over certain death.
    return np.clip(x @ weights, 1e-8, 1.25)


class ValueModel:
    def __init__(self, config):
        if config.get("format") != 3:
            raise ValueError("Wrong continuation model format")
        self.inventory = InventoryModel(config["inventory"])
        self.weights = np.asarray(config["weights"], dtype=np.float64)
        width = 4 * (1 + len(CELLS)) + 2 + len(self.inventory.types)
        if self.weights.shape != (width,) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid continuation weights")

    def score(self, case, first):
        x = features(case, first, self.inventory)
        return utility(first) if x is None else float(predict(x, self.weights))
