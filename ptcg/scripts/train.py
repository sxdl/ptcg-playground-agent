"""PPO self-play training (single GPU or torchrun multi-GPU).

Single GPU (4060Ti validation):
  python -m ptcg.scripts.train --games 256 --workers 16 --samples-per-iter 16384 --iters 50

8x GPU (stage1, via torchrun):
  torchrun --nproc_per_node=8 -m ptcg.scripts.train \
      --games 4096 --workers 64 --samples-per-iter 131072 --iters 200000
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ptcg.decks import load_sample_deck, load_stage1_training_pool
from ptcg.encode import encode_decision
from ptcg.model import PolicyValueNet
from ptcg.ppo import compute_gae, compute_old_logp, ppo_update
from ptcg.rollout import RolloutCollector


class NetAgent:
    """Greedy policy agent for arena evaluation."""

    def __init__(self, net, device):
        self.net, self.device = net, device

    def act(self, obs):
        feats = encode_decision(obs)
        feats["action"] = []
        batch = self.net.collate([feats])
        batch = {k: v.to(self.device) for k, v in batch.items()}
        acts, _ = self.net.act(batch, deterministic=True)
        return acts[0]


def quick_arena(net, device, games: int, deck) -> float:
    from ptcg.agents import RandomAgent
    from ptcg.envs.cg_env import play_game
    wins = 0
    for i in range(games):
        rnd = RandomAgent(seed=1234 + i)
        w, _, _ = play_game(deck, deck, NetAgent(net, device), rnd)
        wins += 1 if w == 0 else 0
    return wins / max(games, 1)


def run(args, rank: int = 0, world: int = 1, group=None):
    backend = os.environ.get("PTCG_BACKEND", "nccl")
    if backend == "gloo" or not torch.cuda.is_available():
        device = "cpu"
    else:
        device = f"cuda:{rank % torch.cuda.device_count()}"
    torch.manual_seed(args.seed + rank)
    net = PolicyValueNet().to(device)
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[rank] if device.startswith("cuda") else None)
    raw = net.module if world > 1 else net
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    # crash forensics: on SIGABRT/SEGSEGV etc., dump all Python thread stacks to persistent disk
    import faulthandler
    fh_file = open(run_dir / f"faulthandler_rank{rank}.log", "w")
    faulthandler.enable(file=fh_file, all_threads=True)
    start_it = 1
    ck_path = run_dir / "ckpt_latest.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device)
        if ck.get("algorithm", "ppo") != "ppo":
            raise ValueError("this run directory contains a checkpoint from another trainer")
        if (run_dir / "deck_pool.json").exists() and ck.get("args", {}).get("deck_mode", args.deck_mode) != args.deck_mode:
            raise ValueError("resume requires the original deck mode")
        if not args.no_resume:
            raw.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            start_it = ck["iter"] + 1
            if rank == 0:
                print(f"resumed from {ck_path} at iter {start_it}")
    if rank == 0:
        print(f"device={device} world={world} params={sum(p.numel() for p in raw.parameters()):,}")

    log_path = run_dir / "log.jsonl"
    collector = None
    if rank == 0:
        snapshot = run_dir / "deck_pool.json"
        deck_pool = load_stage1_training_pool(args.deck_mode, [Path(p) for p in args.deck_source], snapshot=snapshot)
        archetypes = len({deck["archetype"] for deck in deck_pool})
        print(f"Stage 1 deck pool: {len(deck_pool)} decks, {archetypes} archetypes ({snapshot})", flush=True)
        collector = RolloutCollector(n_workers=args.workers,
                                     games_per_worker=args.games // args.workers,
                                     deck_mode=args.deck_mode,
                                     max_decisions=args.max_decisions, seed=args.seed,
                                     deck_pool=deck_pool)

    best_wr, bootstrap = -1.0, {}
    for it in range(start_it, args.iters + 1):
        t0 = time.time()
        stop = False
        if rank == 0:
            samples, fins = collector.collect(raw, device, args.samples_per_iter)
            import math
            n0 = len(samples)
            samples = [s for s in samples if math.isfinite(s.get("value", 0.0))]
            if len(samples) != n0:
                print(f"[train] dropped {n0 - len(samples)} samples with non-finite values", flush=True)
            dbg = getattr(collector, "last_debug", None)
            if dbg and dbg["fins"] == 0:
                print("[diag] zero finishes:", dbg)
            if not samples:
                stop = True
            else:
                compute_old_logp(raw, samples, device)
                fin_map = {f["gid"]: f for f in fins}
                bootstrap = compute_gae(samples, fin_map, bootstrap)
                if world > 1:
                    # node-local temp file: never hang on network-mounted disk writes
                    torch.save(dict(samples=samples, fins=fins, log=dict(
                        games_done=len(fins),
                        p0_wr=round(sum(1 for f in fins if f["result"] == 0) / max(len(fins), 1), 3))),
                        "/tmp/ptcg_handoff.pt")
        if world > 1:
            stop_t = torch.tensor([int(stop)], dtype=torch.int64, device=device)
            torch.distributed.broadcast(stop_t, src=0)
            stop = bool(stop_t.item())
            if stop:
                break
            payload = torch.load("/tmp/ptcg_handoff.pt", map_location="cpu", weights_only=False)
        else:
            payload = dict(samples=samples, fins=fins, log=dict(
                games_done=len(fins),
                p0_wr=round(sum(1 for f in fins if f["result"] == 0) / max(len(fins), 1), 3)))
        if stop:
            if rank == 0:
                print("no samples collected, abort")
            break

        samples = payload["samples"]
        net.train()
        stats = ppo_update(raw, net, opt, samples, device, rank=rank, world=world,
                           epochs=args.epochs, minibatch=args.minibatch)
        dt = time.time() - t0
        if rank == 0:
            rec = dict(iter=it, samples=len(samples), secs=round(dt, 1),
                       sps=round(len(samples) / max(dt, 1e-9)),
                       **payload["log"], **{k: round(v, 4) for k, v in stats.items() if k != "steps"})
            print(json.dumps(rec))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if it % args.save_every == 0 or it == args.iters:
                torch.save(dict(algorithm="ppo", model=raw.state_dict(), opt=opt.state_dict(),
                                iter=it, args=vars(args)),
                           run_dir / "ckpt_latest.pt")
            if args.arena_every and it % args.arena_every == 0:
                raw.eval()
                wr = quick_arena(raw, device, args.arena_games, args._deck)
                raw.train()
                print(json.dumps(dict(iter=it, arena_vs_random=round(wr, 3))))
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(iter=it, arena_vs_random=round(wr, 3))) + "\n")
                if wr > best_wr:
                    best_wr = wr
                    torch.save(dict(algorithm="ppo", model=raw.state_dict(), iter=it, wr=wr, args=vars(args)),
                               run_dir / "ckpt_best.pt")
        if world > 1:
            torch.distributed.barrier()
    if rank == 0 and collector is not None:
        collector.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--samples-per-iter", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--deck-mode", type=str, default="pool", choices=["pool", "ladder", "sample", "random"])
    ap.add_argument("--deck-source", action="append", default=[],
                    help="additional deck JSON for a new run's pool (repeatable)")
    ap.add_argument("--max-decisions", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--arena-every", type=int, default=10)
    ap.add_argument("--arena-games", type=int, default=40)
    ap.add_argument("--run-dir", type=str, default="runs/stage1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore existing ckpt_latest.pt and start from iter 1")
    args = ap.parse_args()

    args._deck = load_sample_deck()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        rank = int(os.environ.get("RANK", "0"))
        import datetime
        backend = os.environ.get("PTCG_BACKEND", "nccl")
        torch.distributed.init_process_group(backend, timeout=datetime.timedelta(minutes=180))
        try:
            run(args, rank=rank, world=world)
        finally:
            torch.distributed.destroy_process_group()
    else:
        run(args, rank=0, world=1)


if __name__ == "__main__":
    main()


