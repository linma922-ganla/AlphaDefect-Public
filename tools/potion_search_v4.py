"""One paired search per combat. The real run never steps inside a probe."""
from __future__ import annotations

import numpy as np

from potion_collect_v3 import masks, options
from potion_eval_v3 import means, paired_error
from sts2env.protocol import ActionKind as A, DecisionKind as D, TokenKind as T, Zone


def boundary(before, after):
    return before.in_combat and (after.done or not after.in_combat or
                                 (before.act, before.floor) != (after.act, after.floor))


def same_root(a, b):
    # 12 and 14 are cumulative process counters. Rust replays do not increment 13.
    if not (np.array_equal(a.header[:12], b.header[:12]) and
            np.array_equal(a.header[15:], b.header[15:]) and
            all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("cand_ints", "cand_feats"))):
        return False
    if np.array_equal(a.tok_ints, b.tok_ints) and np.array_equal(a.tok_feats, b.tok_feats):
        return True
    # Rust sorts the concealed draw pile by card ID and upgrade only. Reordering
    # differently enchanted copies is immaterial, but their full records must match.
    def public(o):
        hidden = (o.tok_ints[:, 0] == T.CARD) & (o.tok_ints[:, 2] == Zone.DRAW)
        refs = np.concatenate((o.cand_ints[:, 1:3].ravel(), o.tok_ints[:, 3]))
        hidden[refs[(refs >= 0) & (refs < len(hidden))]] = False
        rows = [(i.tobytes(), f.tobytes()) for i, f in zip(o.tok_ints, o.tok_feats)]
        return (hidden.tobytes(), [x for x, h in zip(rows, hidden) if not h],
                sorted(x for x, h in zip(rows, hidden) if h))
    return public(a) == public(b)


def alternatives(o, raw):
    """PPO, all combinations of protected slots, and an immediate use per slot.

    The first arm is always native PPO. Ties retain it. For immediate use PPO
    picks the target and plays from the next step without restrictions.
    """
    uses, _ = options(o, raw)
    capacity = int(o.tok_feats[0, 11])
    arms = {"ppo": ({}, None)}
    items = {i: int(o.tok_ints[o.cand_ints[ids[0], 1], 1]) for i, ids in uses.items()}
    for mask in masks(items, capacity):
        held = {i: v for i, v in items.items() if mask[i] == "0"}
        if held:
            arms[mask] = (held, None)
    for i, ids in uses.items():
        j = max(ids, key=raw.__getitem__)
        if j != int(raw.argmax()):
            arms[f"now:{i}"] = ({}, j)
    return arms


def restricted(o, raw, held):
    best = int(raw.argmax())
    if not held or o.decision != D.COMBAT:
        return best
    def legal(j):
        kind, tok = o.cand_ints[j, :2]
        return (kind not in (A.USE_POTION, A.DISCARD_POTION) or
                held.get(int(o.tok_feats[tok, 0])) != int(o.tok_ints[tok, 1]))
    if legal(best):
        return best
    return max(filter(legal, range(o.num_actions)), key=raw.__getitem__)


def select(draws):
    q = means(draws)
    winner = max(q, key=q.get)
    return dict(choice=winner, q=q, regret={k: q[winner]-v for k, v in q.items()},
                paired_se=paired_error(draws, winner, "ppo"))


class Search:
    def __init__(self, agent, sim, model, worlds):
        if worlds < 1:
            raise ValueError("Positive sample count required")
        self.agent, self.sim, self.model, self.worlds = agent, sim, model, worlds
        self.reset()

    def reset(self):
        self.held = None

    def probe(self, root, seed, tape, arms):
        draws = []
        for w in range(self.worlds):
            # The seed and action tape rebuild the public root. Only the
            # independent reseeded combat continuation is used to score arms.
            sample = ((len(tape) + 1) * 1000003 + w) & 0xffffffff
            scores = {}
            for name, (held, first) in arms.items():
                o = self.sim.start(seed, tape, sample)
                if not same_root(root, o):
                    return dict(choice="ppo", fallback="root_mismatch", worlds=len(draws))
                for _ in range(600):
                    if first is not None:
                        j, first = first, None
                    else:
                        j = 0 if o.num_actions == 1 else restricted(o, self.agent.raw(o), held)
                    after = self.sim.step(j)
                    if after.stuck or (not after.done and not after.num_actions):
                        return dict(choice="ppo", fallback="stuck_branch", worlds=len(draws))
                    if boundary(o, after):
                        scores[name] = self.model.score(after)
                        break
                    o = after
                else:
                    return dict(choice="ppo", fallback="combat_limit", worlds=len(draws))
            draws.append(scores)
        return dict(worlds=len(draws), **select(draws))

    def action(self, o, seed, tape, native, plans):
        if not o.in_combat or o.decision != D.COMBAT:
            return native
        if self.held is None and np.any(o.cand_ints[:, 0] == A.USE_POTION):
            arms = alternatives(o, self.agent.raw(o))
            result = self.probe(o, seed, tape, arms)
            self.held, first = arms[result["choice"]]
            plans.append(dict(step=len(tape), floor=o.floor, **result))
            if first is not None:
                return first
        return restricted(o, self.agent.raw(o), self.held) if self.held else native
