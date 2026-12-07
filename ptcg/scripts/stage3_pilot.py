"""Measure a deck's PPO learning curve against frozen Stage 2 opponents."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ptcg.league import League, Outcomes, available_cpus
from ptcg.scripts.train_league import infer_actions, ppo_update


def integer_list(value):
    if not value:
        return []
    try:
        return [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def atomic_checkpoint(torch, path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def training_identity(config):
    runtime = {"device", "runners", "run_dir", "deck_file", "opponent_dir"}
    args = {key: value for key, value in config["args"].items() if key not in runtime}
    args["init_ckpt"] = Path(args["init_ckpt"]).name
    return dict(args=args, init_iter=config["init_iter"], candidate=config["candidate"],
                opponents=config["opponents"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", type=Path, required=True, help="Stage 1 model checkpoint")
    parser.add_argument("--opponent-dir", type=Path, required=True, help="directory of Stage 2 checkpoints")
    parser.add_argument("--opponent-round", type=int, default=90)
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument("--policy", type=int, help="candidate from the Stage 2 deck order (default: 02)")
    candidate.add_argument("--deck-file", type=Path, help="60 card IDs separated by commas or whitespace")
    parser.add_argument("--train-opponents", type=integer_list, default=[0, 7, 14, 19])
    parser.add_argument("--eval-opponents", type=integer_list, default=[8, 13, 17, 26])
    parser.add_argument("--budgets", type=integer_list, default=[4096, 16384, 65536],
                        help="cumulative learner decisions; zero is evaluated automatically")
    parser.add_argument("--samples-per-update", type=int, default=4096)
    parser.add_argument("--train-games", type=int, default=16, help="games per training opponent per rollout")
    parser.add_argument("--eval-games", type=int, default=24, help="games per evaluation opponent per budget")
    parser.add_argument("--runners", type=int, default=min(11, max(1, available_cpus() - 1)))
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="resume this candidate, optionally with higher cumulative budgets")
    args = parser.parse_args()
    for name in ("samples_per_update", "train_games", "eval_games", "runners",
                 "minibatch", "epochs", "max_decisions", "opponent_round"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.train_games % 2 or args.eval_games % 2:
        parser.error("--train-games and --eval-games must be even for seat balance")
    budgets = sorted(set(args.budgets) | {0})
    if budgets[0] < 0:
        parser.error("--budgets must be nonnegative")
    if not args.eval_opponents or (budgets[-1] and not args.train_opponents):
        parser.error("specify evaluation opponents and, for positive budgets, training opponents")
    opponent_ids = args.train_opponents + args.eval_opponents
    if len(opponent_ids) != len(set(opponent_ids)):
        parser.error("train and evaluation panels must contain distinct policy IDs")

    import numpy as np
    import torch

    from ptcg.decks import top_ladder_decks
    from ptcg.model import PolicyValueNet

    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.set_num_threads(max(1, available_cpus() - args.runners) if device == "cpu" else 1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    subsample = random.Random(args.seed)
    pool = top_ladder_decks()
    policy = 2 if args.policy is None else args.policy
    all_ids = opponent_ids if args.deck_file else [policy, *opponent_ids]
    if any(not 0 <= i < len(pool) for i in all_ids):
        parser.error(f"policy IDs must be in 0–{len(pool) - 1}")
    if args.deck_file:
        try:
            cards = [int(card) for card in args.deck_file.read_text(encoding="utf-8-sig").replace(",", " ").split()]
        except (OSError, ValueError) as exc:
            parser.error(f"could not read candidate deck: {exc}")
        if len(cards) != 60 or any(card <= 0 for card in cards):
            parser.error("candidate deck must contain 60 positive card IDs")
        deck = dict(archetype=args.deck_file.stem, cards=cards)
    else:
        deck = pool[policy]
    learner = PolicyValueNet().to(device)
    initial = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    learner.load_state_dict(initial["model"])
    init_iter = initial.get("iter")
    del initial
    nets = [learner]
    num_train = len(args.train_opponents)
    panel = [dict(pool[i], policy=i) for i in opponent_ids]
    for entry in panel:
        i = entry["policy"]
        path = args.opponent_dir / f"policy_{i:02d}_r{args.opponent_round}.pt"
        if not path.is_file():
            parser.error(f"missing frozen opponent checkpoint: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state.get("policy_idx"), state.get("round")) != (i, args.opponent_round):
            parser.error(f"checkpoint metadata does not match: {path}")
        net = PolicyValueNet().to(device)
        net.load_state_dict(state["model"])
        nets.append(net.eval().requires_grad_(False))
    optimizer = torch.optim.AdamW(learner.parameters(), lr=1e-4, weight_decay=1e-4)
    train_pairs = [(0, i) for i in range(1, num_train + 1)]
    eval_pairs = [(0, i) for i in range(num_train + 1, len(nets))]
    pool_games = max(len(train_pairs) * args.train_games, len(eval_pairs) * args.eval_games)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_args = {k: v for k, v in vars(args).items() if k not in ("resume", "budgets")}
    config = dict(args=config_args, device=device, init_iter=init_iter,
                  budgets=budgets, candidate=deck, opponents=panel)
    config = json.loads(json.dumps(config, ensure_ascii=False, default=str))
    config_path = args.run_dir / "config.json"
    progress_path = args.run_dir / "progress.pt"
    history = {"updates": [], "matchups": [], "curve": []}
    trained = updates = collected = 0
    prior_secs = 0.0
    if config_path.exists():
        if not args.resume:
            parser.error("run directory already contains a pilot configuration")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if training_identity(previous) != training_identity(config):
            parser.error("cannot resume with different candidate, opponents, or training settings")
        if progress_path.exists():
            progress = torch.load(progress_path, map_location="cpu", weights_only=True)
            learner.load_state_dict(progress["model"])
            optimizer.load_state_dict(progress["optimizer"])
            history = progress["history"]
            trained, updates, collected = progress["counts"]
            prior_secs = progress["elapsed_secs"]
            rng.bit_generator.state = progress["rng"]
            subsample.setstate(progress["subsample"])
            algorithm, keys, pos, gaussian, cached = progress["numpy"]
            np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
            torch.set_rng_state(progress["torch"])
            if device.startswith("cuda") and progress["cuda"] is not None:
                torch.cuda.set_rng_state(progress["cuda"], device)
            for name, rows in history.items():
                write_csv(args.run_dir / f"{name}.csv", rows)
            del progress
    config_tmp = config_path.with_suffix(".tmp")
    config_tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    config_tmp.replace(config_path)

    with League([deck["cards"], *(entry["cards"] for entry in panel)], [device],
                min(pool_games, args.runners), max(args.train_games, args.eval_games),
                args.max_decisions, 0.5) as league, ThreadPoolExecutor(max_workers=1) as executor:
        print(f"{deck['archetype']} | {device} | {league.runner_count} runners | "
              f"frozen R{args.opponent_round} | train {args.train_opponents} | eval {args.eval_opponents}",
              flush=True)

        def infer(_, requests):
            return infer_actions(nets, device, requests, rng)

        def collect(pairs, games, phase):
            learner.eval()
            (result,) = league.collect(
                executor, infer,
                lambda rs: print(f"  {phase} | {rs[0].games}/{len(pairs) * games} games | "
                                 f"{rs[0].requests:,} decisions", flush=True),
                matchups=pairs, games_per_matchup=games,
            )
            if result.games != len(pairs) * games or result.requests != result.decisions:
                raise RuntimeError(f"incomplete {phase} rollout")
            return result

        start = time.perf_counter() - prior_secs

        def save_progress(*names):
            algorithm, keys, pos, gaussian, cached = np.random.get_state()
            atomic_checkpoint(torch, progress_path, dict(
                model=learner.state_dict(), optimizer=optimizer.state_dict(), history=history,
                counts=(trained, updates, collected), elapsed_secs=time.perf_counter() - start,
                rng=rng.bit_generator.state, subsample=subsample.getstate(),
                numpy=(algorithm, keys.tolist(), pos, gaussian, cached), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
            ))
            for name in names:
                write_csv(args.run_dir / f"{name}.csv", history[name])

        evaluated = {row["learner_decisions"] for row in history["curve"]}
        for budget in budgets:
            if budget < trained or budget in evaluated:
                continue
            while trained < budget:
                rollout_started = time.perf_counter()
                rollout = collect(train_pairs, args.train_games, "train")
                rollout_secs = time.perf_counter() - rollout_started
                samples = rollout.samples.pop(0, [])
                rollout.samples.clear()
                if not samples:
                    raise RuntimeError("no learner decisions in rollout")
                collected += len(samples)
                take = min(len(samples), args.samples_per_update, budget - trained)
                samples = subsample.sample(samples, take) if take < len(samples) else samples
                ppo_started = time.perf_counter()
                stats = ppo_update(learner.train(), optimizer, samples, device, args.epochs, args.minibatch)
                ppo_secs = time.perf_counter() - ppo_started
                if not stats["steps"] or stats["skipped_minibatches"]:
                    raise RuntimeError(f"unusable PPO update: {stats}")
                trained += take
                updates += 1
                history["updates"].append(dict(
                    update=updates, learner_decisions=trained, samples=take,
                    collected_learner_decisions=collected, rollout_secs=round(rollout_secs, 3),
                    ppo_secs=round(ppo_secs, 3), **stats,
                ))
                save_progress("updates")
                print(f"  PPO {updates} | {trained:,}/{budget:,} learner decisions | KL {stats['approx_kl']:.4f}",
                      flush=True)
                del samples

            eval_started = time.perf_counter()
            evaluation = collect(eval_pairs, args.eval_games, "eval")
            eval_secs = time.perf_counter() - eval_started
            evaluation.samples.clear()
            outcomes = Outcomes()
            matches = []
            for pair in eval_pairs:
                result = evaluation.matchups[pair]
                outcomes.merge(result)
                entry = panel[pair[1] - 1]
                matches.append(dict(learner_decisions=trained, opponent=entry["policy"],
                                    archetype=entry["archetype"], **result.summary()))
            metrics = dict(learner_decisions=trained, updates=updates,
                           elapsed_secs=round(time.perf_counter() - start, 2),
                           eval_secs=round(eval_secs, 3),
                           gpu_peak_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
                           if device.startswith("cuda") else "",
                           **outcomes.summary())
            atomic_checkpoint(torch, args.run_dir / f"learner_{trained}.pt",
                              dict(model=learner.state_dict(), learner_decisions=trained))
            history["matchups"].extend(matches)
            history["curve"].append(metrics)
            save_progress("matchups", "curve")
            print(f"  eval at {trained:,} | {metrics['wins']}/{metrics['games']} wins "
                  f"({metrics['win_rate']:.1%}) | stalls {metrics['stalls']}", flush=True)


if __name__ == "__main__":
    main()
