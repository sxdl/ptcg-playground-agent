"""Compare Stage One policies on equal-weight archetypes, with and without deck advantage."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random


def panels(pool, seed, pairs=None):
    """Every selected family plays once per panel, with the same build in both."""
    families = defaultdict(list)
    for deck in pool:
        families[deck["archetype"]].append(deck)
    rng = random.Random(seed)
    names = sorted(families)
    rng.shuffle(names)
    if pairs is None:
        if len(names) % 2:
            raise ValueError("odd number of archetypes, specify --pairs to subsample")
        pairs = len(names) // 2
    if not 1 <= pairs <= len(names) // 2:
        raise ValueError("each pair needs two distinct archetypes")
    builds = [rng.choice(sorted(families[name], key=lambda d: d["id"])) for name in names[:2 * pairs]]
    jobs = {"mirror": [], "cross": []}
    for i in range(0, len(builds), 2):
        a, b = builds[i:i + 2]
        for mode, matches in (("mirror", ((a, a), (b, b))), ("cross", ((a, b), (b, a)))):
            action_seed = rng.randrange(2**32)
            for j, (left, right) in enumerate(matches):
                block = i + j if mode == "mirror" else i // 2
                for seat, first in product(range(2), repeat=2):
                    jobs[mode].append((left, right, seat, first, action_seed, block))
    return jobs


def summarize(rows):
    import numpy as np
    from ptcg.stage1_league import score
    from ptcg.stage1_league_eval import summarize_pair

    summary = summarize_pair(rows)
    # Do not turn stalls into invisible wins by dropping them from the denominator.
    missing = summary["games"] - summary["valid_games"]
    summary["score_bounds_including_invalid"] = [
        (summary["points"] + extra) / len(rows) for extra in (0, missing)]
    summary["candidate_decks"] = len({row["candidate_deck"] for row in rows})
    # Resample whole blocks, retaining the seat and deck swaps in each draw.
    # Descriptive interval across this panel, separate from the Hoeffding bound.
    blocks = defaultdict(lambda: [0.0, 0])
    for row in rows:
        points = score(row["result"], row["candidate_seat"])
        if points is not None:
            block = blocks[row["block"]]
            block[0] += points
            block[1] += 1
    summary["block_bootstrap_ci95"] = None
    if len(blocks) >= 10:
        data = np.array([blocks[key] for key in sorted(blocks)])
        indices = np.random.default_rng(0).integers(len(data), size=(10000, len(data)))
        points, counts = data[indices].sum(axis=1).T
        summary["block_bootstrap_ci95"] = np.quantile(points / counts, [.025, .975]).tolist()
    return summary


def run(args):
    import torch
    from ptcg.decks import load_stage1_training_pool
    from ptcg.stage1_deck_matchups import engine_workers
    from ptcg.stage1_eval import EvaluationPolicy, fingerprint
    from ptcg.stage1_exploiter_eval import evaluate_jobs, evaluation_worker

    torch.set_num_threads(1)
    pool = load_stage1_training_pool("pool", include_metadata=True)
    if args.manifest:
        reserved = set(json.loads(args.manifest.read_text(encoding="utf-8"))["validation_families"])
        pool = [d for d in pool if d["archetype"] in reserved]
        if not reserved or {d["archetype"] for d in pool} != reserved:
            raise ValueError("unknown or empty validation family list")
    jobs = panels(pool, args.seed, args.pairs)
    opponent = EvaluationPolicy.load(args.opponent, args.device)
    if opponent.legacy:
        raise ValueError("expected a Stage One opponent")
    opponent_hash = fingerprint(args.opponent)
    args.output.mkdir(parents=True, exist_ok=False)
    with engine_workers(args.workers, opponent.history_events, args.max_decisions,
                        target=evaluation_worker) as slots:
        for index, path in enumerate(args.candidates):
            candidate = EvaluationPolicy.load(path, args.device)
            if candidate.legacy or candidate.history_events != opponent.history_events:
                raise ValueError("expected Stage One policies with matching history lengths")
            candidate_hash = fingerprint(path)
            for mode, tasks in jobs.items():
                rows = evaluate_jobs(candidate.model, opponent.model, slots, tasks, len(tasks), args.device,
                                     deterministic=args.inference == "greedy")
                report = dict(candidate=str(path), candidate_sha256=candidate_hash,
                              opponent=str(args.opponent), opponent_sha256=opponent_hash, mode=mode,
                              seed=args.seed, inference=args.inference, max_decisions=args.max_decisions,
                              archetypes={deck["id"]: deck["archetype"] for deck, *_ in tasks},
                              **summarize(rows))
                file = args.output / f"{index:02d}-{mode}.json"
                file.write_text(json.dumps(dict(report, games_detail=rows), indent=2, allow_nan=False) + "\n",
                                encoding="utf-8")
                print(json.dumps({k: v for k, v in report.items() if k != "archetypes"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--manifest", type=Path, help="restrict to V3 validation families")
    parser.add_argument("--pairs", type=int, help="number of disjoint archetype pairs, default all")
    parser.add_argument("--inference", choices=("greedy", "stochastic"), default="greedy")
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.workers, args.max_decisions) < 1:
        parser.error("worker and decision counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
