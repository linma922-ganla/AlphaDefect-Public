"""Estimate A10 run victory from public post-combat observations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sts2env.protocol import TokenKind as T, Zone


_VOCAB = (Path(__file__).resolve().parents[2] / "engine/catalog/vocab.txt").read_text(
    encoding="utf-8").splitlines()
POTIONS = tuple(name for name in _VOCAB if name.startswith("POTION."))
_INDEX = {_VOCAB.index(name): j for j, name in enumerate(POTIONS)}
NAMES = ("floor", "act2", "act3", "hp", "max_hp", "low_hp", "gold", "deck_size",
         "upgrades", "relics", "slots", "stock", "boss_room", "in_combat", *POTIONS)


def features(o) -> list[float]:
    """Use the same public fields for supervised training and branch evaluation."""
    if o.stuck or o.done:
        raise ValueError("Need an unfinished, valid run")
    kind, vid, zone = o.tok_ints[:, :3].T
    g = o.tok_feats[np.flatnonzero(kind == T.GLOBAL)[0]]
    # A branch must not benefit from seeing a future reward or its updated drop odds.
    inventory = vid[(kind == T.POTION) & (zone == Zone.ALLY)]
    counts = [0.0] * len(POTIONS)
    for token in inventory:
        if token in _INDEX:
            counts[_INDEX[token]] += 1.0
    deck = (kind == T.CARD) & (zone == Zone.DECK)
    hp = o.hp / max(o.max_hp, 1)
    values = [o.floor / 50, o.act == 1, o.act == 2, hp, o.max_hp / 100,
              min(0.0, hp - .35), o.gold / 300, g[12] / 40,
              np.count_nonzero(o.tok_feats[deck, 3] > 0) / max(1, g[12]),
              np.count_nonzero((kind == T.RELIC) & (zone == Zone.ALLY)) / 20,
              g[11] / 4, len(inventory), g[14] == 3, o.in_combat]
    return [float(x) for x in values] + counts


N_SCALARS = len(NAMES) - len(POTIONS)
HIDDEN = 8


class RunValue:
    """Linear skip + small tanh network. The final sigmoid predicts full-run victory."""

    def __init__(self, config):
        if config.get("format") != "a10-postfight-v4" or config.get("features") != list(NAMES):
            raise ValueError("Incompatible run-value schema or potion vocabulary")
        for name, shape in (("skip", (len(NAMES),)), ("bias", ()),
                            ("hidden", (N_SCALARS, HIDDEN)), ("offset", (HIDDEN,)),
                            ("output", (HIDDEN,))):
            value = np.asarray(config[name], dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid run-value parameter: {name}")
            setattr(self, name, value)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != len(NAMES) or not np.isfinite(x).all():
            raise ValueError("Invalid post-combat state")
        z = np.tanh(x[..., :N_SCALARS] @ self.hidden + self.offset)
        logits = x @ self.skip + self.bias + z @ self.output
        return np.exp(-np.logaddexp(0., -logits))

    def score(self, o) -> float:
        if o.stuck:
            raise ValueError("Stuck simulator is not a terminal training label")
        if o.done:
            return float(o.victory)
        return float(self.predict(features(o)))
