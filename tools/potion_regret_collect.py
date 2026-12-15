"""Independent reference outcomes for evaluating opening potion regrets."""
from dataclasses import asdict, replace
from functools import partial

from potion_collect_v3 import active, masks, parser, run, settle, start
from potion_eval_v3 import sample_arms


def collect_reference(agent, inventory, case, draws, references):
    # Reuse the balanced fixtures, but never a prior training or evaluation seed.
    c = replace(case, seed="RG" + case.seed[3:])
    root = start(agent, c)
    slots = active(agent, root)
    candidates = {m: (m, None) for m in masks(slots, c.capacity)}
    rejected, rejected_ref = [], []
    # Phase 0 matches online play, including V3's first two draws. The independent
    # reference stream is never passed into the model, even for budget selection.
    samples = sample_arms(agent, root, slots, candidates, draws, 0, rejected)
    phase = 1000 + int(c.seed[2:])
    ref = sample_arms(agent, root, slots, candidates, references, phase, rejected_ref)
    outcomes = []
    for j, arms in enumerate(ref):
        # V3’s second A10 Act 3 boss is determined by the starting run. Keep it.
        follow = c if (c.act, c.room) == (3, "boss") else replace(c, seed=f"F{j}{c.seed}")
        row = settle(agent, inventory, follow, arms)
        outcomes.append(dict(offer=row["offer"], arms=row["arms"]))
    return dict(case=asdict(c), samples=samples, reference=outcomes,
                rejected=rejected, rejected_reference=rejected_ref, reference_phase=phase)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--draws", type=int, default=8)
    cli.add_argument("--references", type=int, default=4)
    args = cli.parse_args()
    if args.draws < 2 or args.references < 2 or args.rounds > 1000:
        cli.error("Need at least two worlds per stream, at most 1000 rounds")
    args.split = "pilot"
    run(args, partial(collect_reference, draws=args.draws, references=args.references))
