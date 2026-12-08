"""Train Stage 1 from scratch using information-set search self-play."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from ptcg.decks import load_stage1_training_pool
from ptcg.ismcts import SearchConfig
from ptcg.ismcts_selfplay import GameCollector, SelfPlayConfig
from ptcg.model import PolicyValueNet


ALGORITHM = "ismcts"


def policy_loss(logits, samples):
    # The final column is the fixed STOP logit for the variable-length choice.
    # Each training row represents a legal next choice conditioned on its prefix.
    width = logits.shape[1] + 1
    indexes, masks, targets = [], [], []
    for index, sample in enumerate(samples):
        n_options = int(sample["features"]["n_opt"])
        for _, counts in sample["policy"]:
            indexes.append(index)
            mask = np.zeros(width, dtype=np.bool_)
            target = np.zeros(width, dtype=np.float32)
            total = sum(visits for _, visits in counts)
            for option, visits in counts:
                column = width - 1 if option == n_options else option
                mask[column] = True
                target[column] = visits / total
            masks.append(mask)
            targets.append(target)
    if not indexes:
        return logits.sum() * 0.0
    full = torch.cat((logits[indexes], logits.new_zeros(len(indexes), 1)), dim=-1)
    mask = torch.as_tensor(np.stack(masks), device=logits.device)
    target = torch.as_tensor(np.stack(targets), device=logits.device)
    log_probs = F.log_softmax(full.masked_fill(~mask, -1e9), dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def update(net, optimizer, samples, epochs, batch_size, rng, device):
    policy_total = value_total = 0.0
    steps = 0
    net.train()
    for _ in range(epochs):
        rng.shuffle(samples)
        for offset in range(0, len(samples), batch_size):
            batch = samples[offset:offset + batch_size]
            inputs = PolicyValueNet.collate_inputs([row["features"] for row in batch])
            logits, values, _ = net({key: value.to(device) for key, value in inputs.items()})
            pi_loss = policy_loss(logits, batch)
            target = torch.tensor([row["value"] for row in batch], dtype=values.dtype, device=device)
            v_loss = F.mse_loss(values, target)
            loss = pi_loss + v_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite ISMCTS policy/value loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            policy_total += pi_loss.item()
            value_total += v_loss.item()
            steps += 1
    return dict(policy_loss=policy_total / steps, value_loss=value_total / steps, steps=steps)


def checkpoint(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def reduce_stats(stats, device, world):
    keys = ("games", "completed", "stalls", "unresolved", "decisions", "policy_samples",
            "search_visits", "search_worlds", "rejected_worlds", "fallback_decisions",
            "seat_0_wins", "seat_1_wins", "draws")
    counts = torch.tensor([stats.get(key, 0) for key in keys], dtype=torch.int64, device=device)
    if world > 1:
        dist.all_reduce(counts)
    return dict(zip(keys, counts.tolist()))


def run(args, rank, local_rank, world, device):
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    latest = run_dir / "ckpt_latest.pt"
    deck_snapshot = run_dir / "deck_pool.json"
    if latest.exists() and args.no_resume:
        raise ValueError("--no-resume requires a run directory without ckpt_latest.pt")
    if latest.exists() and not deck_snapshot.exists():
        raise ValueError("existing ISMCTS checkpoints require their run's deck_pool.json")

    torch.manual_seed(args.seed)
    raw = PolicyValueNet().to(device)
    next_iter, best_score = 1, -1.0
    optimizer = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=1e-4)
    if latest.exists():
        data = torch.load(latest, map_location=device, weights_only=True)
        if data.get("algorithm") != ALGORITHM:
            raise ValueError("this run directory contains a checkpoint from another trainer")
        if data["args"]["deck_mode"] != args.deck_mode:
            raise ValueError("resume requires the original deck mode")
        raw.load_state_dict(data["model"])
        optimizer.load_state_dict(data["opt"])
        next_iter, best_score = data["iter"] + 1, data["best_score"]
        if next_iter > args.iters:
            if rank == 0:
                print(f"already trained through iteration {next_iter - 1}", flush=True)
            return

    if rank == 0:
        pool = load_stage1_training_pool(args.deck_mode, [Path(p) for p in args.deck_source], snapshot=deck_snapshot)
    if world > 1:
        dist.barrier()
    if rank != 0:
        pool = load_stage1_training_pool(args.deck_mode, snapshot=deck_snapshot)
    if rank == 0:
        print(f"Stage 1 ISMCTS | {len(pool)} decks | {len({row['archetype'] for row in pool})} archetypes | "
              f"{world} training ranks | iteration {next_iter}", flush=True)

    net = torch.nn.parallel.DistributedDataParallel(
        raw, device_ids=[local_rank] if device.type == "cuda" else None) if world > 1 else raw
    search = SearchConfig(args.simulations, args.search_depth, args.rollout_depth, args.exploration,
                          args.temperature_turns, args.root_noise)
    config = SelfPlayConfig(args.deck_mode, args.max_decisions, search, args.arena_opponent)
    games = args.games // world + int(rank < args.games % world)
    workers = min(games, max(1, (args.workers + world - 1) // world))
    target = max(1, args.samples_per_iter // world)
    batch_size = max(1, args.minibatch // world)
    collector = GameCollector(pool, config, workers)
    log = run_dir / "log.jsonl"
    try:
        for iteration in range(next_iter, args.iters + 1):
            stop = torch.tensor(int((run_dir / "STOP").exists()), device=device)
            if world > 1:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                break
            start = time.monotonic()
            seed = args.seed + iteration * 10**9 + rank * 10**6
            rng = random.Random(seed)
            cold = iteration <= args.cold_start_iters
            samples, totals = collector.collect(raw, games, target, seed, cold=cold)
            stats = reduce_stats(totals, device, world)
            count = torch.tensor(min(target, len(samples)), device=device)
            if world > 1:
                dist.all_reduce(count, op=dist.ReduceOp.MIN)
            count = int(count.item())
            if count == 0:
                raise RuntimeError(f"no complete labeled game on at least one rank: {stats}")
            samples = rng.sample(samples, count)
            metrics = update(net, optimizer, samples, args.epochs, batch_size, rng, device)

            if rank == 0:
                record = dict(iter=iteration, cold=cold, samples=count * world, **stats, **metrics)
                if args.arena_every and iteration % args.arena_every == 0:
                    _, arena = collector.collect(raw, args.arena_games, 0, seed + 900_000, cold=False, arena=True)
                    record.update({key: arena.get(key, 0) for key in ("arena_wins", "arena_draws", "arena_losses")})
                    score = (record["arena_wins"] + 0.5 * record["arena_draws"]) / args.arena_games
                    record["arena_score"] = score
                    if score > best_score:
                        best_score = score
                        checkpoint(run_dir / "ckpt_best.pt", dict(algorithm=ALGORITHM, model=raw.state_dict(),
                                                                 iter=iteration, score=score))
                record["seconds"] = round(time.monotonic() - start, 2)
                line = json.dumps(record)
                print(line, flush=True)
                with log.open("a", encoding="utf-8") as file:
                    file.write(line + "\n")
                if iteration % args.save_every == 0 or iteration == args.iters or (run_dir / "STOP").exists():
                    checkpoint(latest, dict(algorithm=ALGORITHM, model=raw.state_dict(), opt=optimizer.state_dict(),
                                            iter=iteration, best_score=best_score, args=vars(args)))
            if world > 1:
                dist.barrier()
    finally:
        collector.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/stage1-ismcts-scratch")
    parser.add_argument("--deck-mode", choices=["pool", "ladder", "sample", "random"], default="pool")
    parser.add_argument("--deck-source", action="append", default=[])
    parser.add_argument("--games", type=int, default=256, help="maximum games per update, across training ranks")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples-per-iter", type=int, default=16384)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--search-depth", type=int, default=48)
    parser.add_argument("--rollout-depth", type=int, default=384)
    parser.add_argument("--exploration", type=float, default=1.5)
    parser.add_argument("--temperature-turns", type=int, default=12)
    parser.add_argument("--root-noise", type=float, default=0.25)
    parser.add_argument("--cold-start-iters", type=int, default=2)
    parser.add_argument("--arena-every", type=int, default=0)
    parser.add_argument("--arena-games", type=int, default=32)
    parser.add_argument("--arena-opponent", help="fixed policy/value checkpoint to play in the arena")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    positive = (args.games, args.workers, args.iters, args.samples_per_iter, args.epochs, args.minibatch,
                args.max_decisions, args.simulations, args.search_depth, args.save_every, args.arena_games)
    nonnegative = (args.rollout_depth, args.cold_start_iters, args.arena_every, args.temperature_turns)
    if min(positive) < 1 or min(nonnegative) < 0 or not (0 <= args.root_noise <= 1 and args.exploration > 0 and args.lr > 0):
        parser.error("invalid game, search or optimizer settings")
    if args.arena_opponent and not Path(args.arena_opponent).is_file():
        parser.error("arena opponent checkpoint does not exist")

    rank, local_rank = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.games < world:
        parser.error("--games must allow at least one game per training rank")
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    else:
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 1) // world)))
    if world > 1:
        backend = os.environ.get("PTCG_BACKEND", "nccl" if use_cuda else "gloo")
        dist.init_process_group(backend, timeout=timedelta(hours=3))
    try:
        run(args, rank, local_rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
