"""Stage One shared-policy PPO (single device or single-node torchrun)."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, fields
import json
import math
import os
from pathlib import Path
import tempfile
import time


class NetAgent:
    """Greedy agent for legacy arena and inspection tools."""

    def __init__(self, net, device):
        self.net, self.device = net, device

    def act(self, obs):
        from ptcg.encode import encode_decision

        feats = dict(encode_decision(obs), action=[])
        batch = {k: v.to(self.device) for k, v in self.net.collate([feats]).items()}
        actions, _ = self.net.act(batch, deterministic=True)
        return actions[0]


def _save(torch, path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def run(args, rank=0, world=1):
    import torch

    from ptcg.decks import load_stage1_training_pool
    from ptcg.ppo import PPOConfig, compute_gae, ppo_update
    from ptcg.rollout import RolloutCollector
    from ptcg.stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet
    from ptcg.stage1_opponents import HistoricalPool
    from ptcg.stage1_eval import EvaluationPolicy, evaluate, freeze_panel, load_opponents
    from ptcg.stage1_data import RolloutRows
    from ptcg.stage1_metrics import sampling_summary, training_metrics
    from ptcg.stage1_sampling import DeckSampler, SamplingConfig

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        device = str(torch.device("cuda", torch.cuda.current_device()))
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    model_config = ModelConfig(**{field.name: getattr(args, field.name) for field in fields(ModelConfig)})
    raw = StageOneNet(model_config).to(device)
    network = (torch.nn.parallel.DistributedDataParallel(
        raw, device_ids=[torch.cuda.current_device()] if device.startswith("cuda") else None)
        if world > 1 else raw)
    optimizer = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1 if args.lr_schedule == "constant" else max(0, 1 - step / args.lr_decay_iters))
    config = PPOConfig(**{field.name: getattr(args, field.name) for field in fields(PPOConfig)})
    directory = Path(args.run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "ckpt_latest.pt"
    start = 1
    deck_ema = None
    entropy_counts = None
    if args.resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"resume requires {checkpoint}")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck.get("format") != CHECKPOINT_FORMAT or ck.get("model_config") != asdict(model_config):
            raise ValueError(f"{checkpoint} uses an incompatible format. Use a new Stage One PPO directory.")
        changed = [k for k, v in ck["args"].items()
                   if k not in {"iters", "workers", "device", "torch_threads", "save_every", "init_legacy", "resume", "profile"}
                   and v != getattr(args, k)]
        if changed:
            raise ValueError(f"resume configuration changed: {', '.join(changed)}")
        raw.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        deck_ema = ck.get("deck_ema")
        entropy_counts = ck.get("entropy_counts")
        start = ck["iter"] + 1
        del ck
    elif checkpoint.exists():
        raise FileExistsError(f"{checkpoint} already exists; pass --resume or choose a new --run-dir")
    elif args.init_legacy:
        legacy = torch.load(args.init_legacy, map_location="cpu", weights_only=True)
        report = raw.initialize_from_legacy(legacy.get("model", legacy))
        if rank == 0:
            print(json.dumps(dict(legacy_checkpoint=args.init_legacy, **report)), flush=True)
    if start > args.iters:
        return

    with ExitStack() as stack:
        collector = None
        exchange = [None]
        if rank == 0:
            pool = load_stage1_training_pool(args.deck_mode, [Path(p) for p in args.deck_source],
                                             snapshot=directory / "deck_pool.json", include_metadata=True)
            if not pool or max(card for deck in pool for card in deck["cards"]) >= args.num_cards:
                raise ValueError("deck pool is empty or has card IDs outside the configured vocabulary")
            sampling = SamplingConfig(**{field.name: getattr(args, field.name) for field in fields(SamplingConfig)})
            sampler = DeckSampler(pool, sampling, random_decks=args.deck_mode == "random", ema=deck_ema,
                                  entropy_counts=entropy_counts)
            active_entropy = {}
            print(json.dumps(dict(parameters=sum(p.numel() for p in raw.parameters()), deck_count=len(pool),
                                  device=device, world=world)), flush=True)
            opponents = None
            if args.self_play == "historical":
                opponents = HistoricalPool(directory / "checkpoints", args.opponent_pool_size,
                                           args.opponent_weights, model_config, device,
                                           cache_size=args.opponent_gpu_cache, through=start - 1,
                                           interval=args.opponent_save_every)
            panel, evaluation_opponents = None, None
            if args.eval_panel:
                panel = freeze_panel(args.eval_panel, directory / "evaluation_pool")
                evaluation_opponents = load_opponents(panel, device)
            collector = RolloutCollector(args.workers, args.max_decisions, args.seed + start - 1,
                                         sampler, args.history_events, opponents, profile=args.profile)
            stack.callback(collector.close)
            if world > 1:
                exchange[0] = stack.enter_context(tempfile.TemporaryDirectory(prefix="ptcg-stage1-"))
        if world > 1:
            torch.distributed.broadcast_object_list(exchange, src=0)
            handoff = Path(exchange[0]) / "rollout.bin"
        for iteration in range(start, args.iters + 1):
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(device)
            if rank == 0:
                t0 = time.perf_counter()
                raw.eval()
                sampler.prepare(iteration)
                samples, finishes, bootstrap = collector.collect(raw, device, args.samples_per_iter)
                compute_gae(samples, {f["gid"]: f for f in finishes}, bootstrap, config)
                all_decisions = len(samples)
                samples = [sample for sample in samples if sample["on_policy"]]
                rows = RolloutRows(samples)
                rollout_secs = time.perf_counter() - t0
                if world > 1:
                    rows.write(handoff)
            if world > 1:
                torch.distributed.barrier()
                if rank != 0:
                    rows = RolloutRows(path=handoff)
            t1 = time.perf_counter()
            network.train()
            try:
                stats, per_deck = ppo_update(raw, network, optimizer, rows, device, rank=rank, world=world,
                                             epochs=args.epochs, minibatch=args.minibatch, config=config,
                                             seed=args.seed + iteration, profile=args.profile)
            finally:
                rows.close()
            update_secs = time.perf_counter() - t1
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            peak = torch.tensor(torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0,
                                device=device)
            if world > 1:
                torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
            memory = None
            if args.profile and device.startswith("cuda"):
                local_memory = torch.tensor([torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device),
                                             torch.cuda.max_memory_allocated(device),
                                             torch.cuda.max_memory_reserved(device)], dtype=torch.long, device=device)
                memory_rows = [torch.empty_like(local_memory) for _ in range(world)]
                if world > 1:
                    torch.distributed.all_gather(memory_rows, local_memory)
                else:
                    memory_rows[0] = local_memory
                memory = [dict(zip(("allocated_after_update", "reserved_after_update", "peak_allocated", "peak_reserved"), row.tolist()))
                          for row in memory_rows]
            if rank == 0:
                probabilities = sampler.probabilities()
                deck_stats, entropy, entropy_summary, matchup_rates = training_metrics(
                    samples, finishes, probabilities, per_deck, active_entropy)
                sampler.update(entropy)
                for deck, metrics in deck_stats.items():
                    metrics["normalized_policy_entropy_ema"] = sampler.ema.get(deck)
                    metrics["cumulative_entropy_decisions"] = sampler.entropy_counts[deck]
                worker = collector.diagnostics
                record = dict(iter=iteration, training_games=len(finishes), training_decisions=len(samples),
                              completed_games=sum(f["terminated"] for f in finishes),
                              rollout_decisions_per_sec=all_decisions / rollout_secs,
                              rollout_decisions=all_decisions,
                              historical_opponent_games=sum(f.get("historical_opponent", False) for f in finishes),
                              sampling_probability=sum(p[0] for p in probabilities.values()) if probabilities else None,
                              sampling_probability_distribution=sampling_summary(probabilities),
                              technical_failures=sum(f["reason"] not in ("terminal", "decision_limit") for f in finishes),
                              truncation_rate=sum(not f["terminated"] for f in finishes) / len(finishes) if finishes else None,
                              worker_exception_rate=worker["worker_exchange_failures"] / worker["worker_commands"],
                              rollout_seconds=rollout_secs, update_seconds=update_secs,
                              update_samples_per_sec=len(samples) * args.epochs / update_secs,
                              cuda_peak_allocated_bytes=peak.item() if device.startswith("cuda") else None,
                              cuda_memory_by_rank=memory,
                              average_game_length=sum(f["decisions"] for f in finishes) / len(finishes) if finishes else None,
                              stall_rate=sum(f["reason"] == "decision_limit" for f in finishes) / len(finishes) if finishes else None,
                              historical_cache_entries=len(opponents.cache) if opponents else 0,
                              lr=lr, **stats, **entropy_summary, **worker)
                with (directory / "deck_metrics.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(iter=iteration, decks=deck_stats, matchup_win_rates=matchup_rates),
                                         separators=(",", ":")) + "\n")
                policy = dict(format=CHECKPOINT_FORMAT, algorithm="ppo", model=raw.state_dict(), model_config=asdict(model_config),
                              iter=iteration, history_events=args.history_events)
                filename = f"iter_{iteration:08d}.pt"
                opponent_due = opponents is not None and iteration % args.opponent_save_every == 0
                save_due = iteration % args.save_every == 0 or iteration == args.iters
                if save_due or opponent_due:
                    archive = directory / "checkpoints"
                    archive.mkdir(exist_ok=True)
                    path = archive / filename
                    _save(torch, path, policy)
                    if opponent_due:
                        opponents.add(path)
                if save_due:
                    _save(torch, checkpoint, dict(policy, optimizer=optimizer.state_dict(),
                                                  scheduler=scheduler.state_dict(), args=vars(args), deck_ema=sampler.ema,
                                                  entropy_counts=dict(sampler.entropy_counts)))
                if panel is not None and (iteration % args.eval_every == 0 or iteration == args.iters):
                    raw.eval()
                    report = evaluate(EvaluationPolicy(raw, device, args.history_events), panel, evaluation_opponents,
                                      log_path=directory / f"evaluation_{iteration:08d}_games.csv")
                    with (directory / "evaluation.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps(dict(iter=iteration, **report)) + "\n")
                record["iteration_seconds"] = time.perf_counter() - t0
                record["end_to_end_decisions_per_sec"] = len(samples) / record["iteration_seconds"]
                print(json.dumps(record), flush=True)
                with (directory / "log.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
                del samples
            del rows
            if world > 1:
                torch.distributed.barrier()


def main():
    from datetime import timedelta

    import torch

    from ptcg.ppo import PPOConfig
    from ptcg.stage1_model import ModelConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--samples-per-iter", type=int, default=131072)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "linear"), default="constant")
    parser.add_argument("--lr-decay-iters", type=int, default=10000)
    for field in fields(PPOConfig):
        kwargs = {"choices": ("gae", "discounted")} if field.name == "advantage" else {"type": float}
        parser.add_argument("--" + field.name.replace("_", "-"), default=field.default, **kwargs)
    for field in fields(ModelConfig):
        parser.add_argument("--" + field.name.replace("_", "-"), type=int, default=field.default)
    parser.add_argument("--history-events", type=int, default=128)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-legacy", help="explicit partial initialization from a legacy PPO checkpoint")
    initialization.add_argument("--resume", action="store_true", help="explicitly restore model and optimizer from this run")
    parser.add_argument("--self-play", choices=("sync", "historical"), default="sync")
    parser.add_argument("--opponent-pool-size", type=int, default=24)
    parser.add_argument("--opponent-save-every", type=int, default=10)
    parser.add_argument("--opponent-gpu-cache", type=int, default=4)
    parser.add_argument("--opponent-weights", type=float, nargs=3, default=[0.5, 0.3, 0.2],
                        metavar=("LATEST", "RECENT", "OLDER"))
    parser.add_argument("--eval-panel")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--learner-sampling", choices=("uniform", "archetype", "matches", "entropy"), default="uniform")
    parser.add_argument("--opponent-sampling", choices=("uniform", "archetype", "matches"), default="uniform")
    parser.add_argument("--entropy-warmup", type=int, default=100)
    parser.add_argument("--entropy-alpha", type=float, default=0.5)
    parser.add_argument("--entropy-beta", type=float, default=1)
    parser.add_argument("--entropy-eps", type=float, default=0.01)
    parser.add_argument("--entropy-ema-decay", type=float, default=0.9)
    parser.add_argument("--entropy-min-decisions", type=int, default=32)
    parser.add_argument("--deck-mode", choices=("pool", "ladder", "sample", "random"), default="pool")
    parser.add_argument("--deck-source", action="append", default=[])
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--run-dir", default="runs/stage1-ppo-v2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--profile", action="store_true", help="record token padding and sampled CUDA memory counters")
    args = parser.parse_args()
    for key in ("workers", "torch_threads", "samples_per_iter", "iters", "epochs", "minibatch",
                "lr", "lr_decay_iters", "max_decisions", "save_every", "gradient_clip", "opponent_pool_size",
                "opponent_gpu_cache", "opponent_save_every", "eval_every", "entropy_min_decisions",
                *(field.name for field in fields(ModelConfig))):
        if getattr(args, key) <= 0 or not math.isfinite(getattr(args, key)):
            parser.error(f"{key} must be positive")
    if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 < args.clip_epsilon < 1):
        parser.error("gamma and GAE lambda must be in [0, 1], and clip epsilon in (0, 1)")
    if args.seed < 0 or any(not 0 <= x < math.inf for x in (args.value_coef, args.entropy_coef, args.weight_decay)):
        parser.error("seed, value/entropy coefficients and weight decay must be nonnegative")
    if args.hidden_dim % args.attention_heads or args.history_events < 0:
        parser.error("hidden dimension must be divisible by attention heads and history-events must be nonnegative")
    if (args.opponent_pool_size > 32 or not all(math.isfinite(w) and w >= 0 for w in args.opponent_weights)
            or not 0 < sum(args.opponent_weights) < math.inf):
        parser.error("opponent pool may contain up to 32 checkpoints and requires nonnegative weights with positive sum")
    if not (args.entropy_warmup >= 0 and 0 <= args.entropy_alpha < 1 and 0 <= args.entropy_ema_decay < 1
            and math.isfinite(args.entropy_beta) and args.entropy_beta >= 0 and 0 < args.entropy_eps < math.inf):
        parser.error("invalid entropy sampling configuration; alpha must leave a positive uniform floor")
    if args.deck_mode == "random" and (args.learner_sampling != "uniform" or args.opponent_sampling != "uniform"):
        parser.error("distribution weighting requires a fixed deck pool")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        if int(os.environ.get("LOCAL_WORLD_SIZE", str(world))) != world:
            parser.error("Stage One rollout exchange requires single-node torchrun")
        use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        if use_cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(minutes=60))
        try:
            run(args, rank, world)
        finally:
            torch.distributed.destroy_process_group()
    else:
        run(args)


if __name__ == "__main__":
    main()
