"""Generate deck-family-disjoint transition datasets from a frozen Stage One actor."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from ptcg import stage1_encode as E


EVENTS = ("switch_seat", "main_menu", "can_attack", "hand_up", "hand_down",
          "deck_down", "bench_up", "energy_up", "enemy_hp_down", "prizes_down")


def board(row, seat):
    kind, area, _, side, _ = row["token_meta"].T
    mine = side == (1 if row["seat"] == seat else 2)
    player, = row["token_feat"][(kind == E.PLAYER) & mine]
    pokemon = kind == E.POKEMON
    hand, deck, prizes = player[2], player[1], player[0]
    bench = (mine & pokemon & (area == E.BENCH) & (row["token_cards"][:, 0] > 0)).sum()
    energy = (mine & (kind == E.CARD) & (area == E.ENERGY)).sum()
    hp = row["token_feat"][~mine & pokemon, 1].sum()
    return hand, deck, prizes, bench, energy, hp


def targets(row, successor):
    # Orient both boards to the actor at t, even if the engine switches seats.
    seat = row["seat"]
    h, d, p, b, e, hp = board(row, seat)
    hh, dd, pp, bb, ee, hhp = board(successor, seat)
    return np.asarray([seat != successor["seat"], successor["global"][9] == 0,
                       np.any(successor["opt_feat"][:, 0] == 13 / 32),
                       hh > h, hh < h, dd < d, bb > b, ee > e, hhp < hp - 1e-5, pp < p], np.float32)


def transitions(samples):
    previous = {}
    for row in samples:
        before = previous.get(row["gid"])
        if before is not None and before["entropy_steps"]:
            yield dict(before, events=targets(before, row))
        previous[row["gid"]] = row


def split_pool(pool, seed, held_out):
    names = sorted({d["archetype"] for d in pool})
    if not 0 < held_out < len(names):
        raise ValueError("need at least one training and one validation family")
    reserved = set(random.Random(seed).sample(names, held_out))
    return [[d for d in pool if (d["archetype"] in reserved) == valid] for valid in (False, True)]


def run(args):
    import torch
    from ptcg.decks import load_stage1_training_pool
    from ptcg.rollout import RolloutCollector
    from ptcg.stage1_data import RolloutRows
    from ptcg.stage1_eval import EvaluationPolicy, fingerprint
    from ptcg.stage1_sampling import DeckSampler, SamplingConfig

    torch.set_num_threads(1)
    teacher = EvaluationPolicy.load(args.teacher, args.device)
    if teacher.legacy:
        raise ValueError("require Stage One V2 teacher")
    pool = load_stage1_training_pool("pool", include_metadata=True)
    train, valid = split_pool(pool, args.seed, args.held_out)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(seed=args.seed, teacher_sha256=fingerprint(args.teacher), history=teacher.history_events,
                   events=EVENTS, validation_families=sorted({d["archetype"] for d in valid}))
    for i, (split, decks, budget) in enumerate([("valid", valid, args.valid), ("train", train, args.train)]):
        sampler = DeckSampler(decks, SamplingConfig("archetype", "archetype"))
        sampler.prepare(1)
        collector = RolloutCollector(args.workers, 1000, args.seed + i, sampler,
                                     teacher.history_events, per_seat_history=True)
        try:
            samples, finishes, _ = collector.collect(teacher.model, args.device, budget)
            if collector.diagnostics["worker_exchange_failures"]:
                raise RuntimeError(collector.diagnostics)
            rows = list(transitions(samples))
            if not rows:
                raise ValueError("no non-forced transitions, increase budget")
            for row in rows:
                row.update(adv=0., ret=0.)
            RolloutRows(rows).write(args.output / f"{split}.bin")
            summary[split] = dict(budget=budget, examples=len(rows), games=len({r["gid"] for r in rows}),
                                  decks=len({r["deck_id"] for r in rows}),
                                  terminals=sum(f["terminated"] for f in finishes),
                                  positive_rates=np.mean([r["events"] for r in rows], axis=0).tolist())
            print(split, summary[split], flush=True)
            del rows, samples
        finally:
            collector.close()
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=315)
    parser.add_argument("--held-out", type=int, default=24)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--train", type=int, default=49152)
    parser.add_argument("--valid", type=int, default=8192)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.train, args.valid, args.workers) < 1:
        parser.error("budgets and worker count must be positive")
    run(args)


if __name__ == "__main__":
    main()
