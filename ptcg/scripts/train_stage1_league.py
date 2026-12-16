"""Train and inspect Stage One League V2 on one node."""
import argparse
from contextlib import ExitStack, nullcontext
from datetime import timedelta
import json
import os
import shutil
import time
from pathlib import Path


def retain_checkpoint(directory, tick):
    """Preserve the last atomically saved league state before the next window."""
    source = directory / "league_latest.pt"
    target = directory / "checkpoints" / f"w{tick:06d}.pt"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        temp = target.with_suffix(".pt.tmp")
        shutil.copyfile(source, temp)
        temp.replace(target)
    return target


def train_league(args, device, world):
    # Spawned engine workers import the entry point. Avoid loading PyTorch in each.
    import torch
    from ptcg.decks import save_deck_snapshot
    from ptcg.stage1_league import run_writer
    from ptcg.stage1_league_config import LeagueConfig
    from ptcg.stage1_league_deck_log import FILENAME, append_record, start_session
    from ptcg.stage1_league_ddp import LeagueDDP
    from ptcg.stage1_league_train import LeagueTrainer

    config = LeagueConfig.read(args.config) if args.config else None
    with ExitStack() as stack:
        parallel = None
        if world > 1:
            if torch.device(device).type == "cuda":
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = f"cuda:{local_rank}"
            backend = "nccl" if torch.device(device).type == "cuda" else "gloo"
            torch.distributed.init_process_group(backend, timeout=timedelta(minutes=60))
            stack.callback(torch.distributed.destroy_process_group)
            parallel = LeagueDDP(stack, device)

            def prepare():
                stack.enter_context(run_writer(args.run_dir))
                if not args.resume:
                    with LeagueTrainer(args.run_dir, device, config) as initial:
                        initial.save()

            parallel.on_root(prepare)
        else:
            stack.enter_context(run_writer(args.run_dir))
        league = stack.enter_context(LeagueTrainer(args.run_dir, device, config,
                                                   resume=args.resume or parallel is not None, parallel=parallel,
                                                   deck_sampling=args.deck_sampling))
        league.check_training_topology()
        if args.opponent_cache_size is not None:
            league.store.cache_size = args.opponent_cache_size
        if league.rank == 0:
            print(json.dumps(dict(event="league_runtime", opponent_cache_size=league.store.cache_size,
                                  ranks=league.world, start_window=league.tick,
                                  train_both_seats=league.config.train_both_seats,
                                  mirror_probability=league.config.mirror_probability,
                                  learner_sampling=league.config.sampling.learner_sampling,
                                  opponent_sampling=league.config.sampling.opponent_sampling)), flush=True)
            deck_log = stack.enter_context((args.run_dir / FILENAME).open("a+b"))
            pool = [] if league.main.sampler.random_decks else league.main.sampler.pool
            if pool:
                save_deck_snapshot(pool, args.run_dir / "deck_pool.json")
            start_session(deck_log, league.tick, pool)
        if not args.resume:
            league.save()
        profile = getattr(args, "profile_windows", False)
        profile_cuda = profile and torch.device(device).type == "cuda"
        keep = set(getattr(args, "keep_windows", ()))
        for index in range(args.windows):
            if profile_cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            update = league.update()
            if profile:
                if profile_cuda:
                    torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device) / 2**20 if profile_cuda else 0.
                local = (time.perf_counter() - started, peak)
                metrics = parallel.gather(local) if parallel else [local]
                update.update(seconds=max(m[0] for m in metrics), peak_allocated_mib=max(m[1] for m in metrics))
            if league.rank == 0:
                append_record(deck_log, league.last_deck_metrics)
                print(json.dumps(update, allow_nan=False), flush=True)
            schedule = league.config.report_every
            due = (schedule and update["learner"] == league.main.id and update["ppo"] is not None
                   and league.main.updates % schedule == 0)
            if due or league.tick in keep or league.tick % args.save_every == 0 or index + 1 == args.windows:
                league.save()
            if league.tick in keep:
                if parallel:
                    parallel.on_root(lambda: str(retain_checkpoint(args.run_dir, league.tick)))
                else:
                    retain_checkpoint(args.run_dir, league.tick)
            if due:
                result = parallel.on_root(lambda: league.report()) if parallel else league.report()
                if league.rank == 0:
                    print(result, flush=True)


def main():
    import torch
    from ptcg.stage1_league import run_writer, save_checkpoint
    from ptcg.stage1_league_deck_log import FILENAME, export_standings
    from ptcg.stage1_league_train import LeagueTrainer

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--config", type=Path)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--windows", type=int, required=True, help="number of additional rollout windows")
    train.add_argument("--save-every", type=int, default=10)
    train.add_argument("--keep-windows", type=int, nargs="+", default=(),
                       help="also keep separate full checkpoints at these absolute window numbers")
    train.add_argument("--profile-windows", action="store_true", help="log slowest rank time and max CUDA allocation")
    train.add_argument("--opponent-cache-size", type=int, help="frozen policies per rank, including on resume")
    train.add_argument("--deck-sampling", choices=("uniform", "archetype", "matches"),
                       help="override both deck sampling modes when resuming")
    report = subparsers.add_parser("report")
    report.add_argument("--games", type=int)
    report.add_argument("--round-robin", action="store_true", help="evaluate all historical pairs on test decks")
    export = subparsers.add_parser("export")
    export.add_argument("--learner", help="learner ID (defaults to Main)")
    export.add_argument("--output", required=True, type=Path)
    decks = subparsers.add_parser("deck-stats", help="export live training deck standings")
    decks.add_argument("--run-dir", required=True, type=Path)
    decks.add_argument("--output", type=Path)
    decks.add_argument("--learner", default="main")
    decks.add_argument("--last-windows", type=int, help="most recent windows for the selected learner")
    decks.add_argument("--min-games", type=int, default=0, help="minimum completed games per deck")
    for subparser in (train, report, export):
        subparser.add_argument("--run-dir", required=True, type=Path)
        subparser.add_argument("--device", default="auto")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if args.command == "deck-stats":
        if world > 1:
            parser.error("deck-stats runs in one process")
        if (args.last_windows is not None and args.last_windows < 1) or args.min_games < 0:
            parser.error("--last-windows must be positive and --min-games nonnegative")
        if not (args.run_dir / FILENAME).is_file():
            parser.error(f"missing {args.run_dir / FILENAME}")
        output = args.output or args.run_dir / "deck_stats.csv"
        if output.resolve() == (args.run_dir / FILENAME).resolve():
            parser.error("--output must differ from the window log")
        windows, count = export_standings(args.run_dir, output, args.learner, last_windows=args.last_windows,
                                          min_games=args.min_games)
        print(f"{windows} {args.learner} windows, {count} decks -> {output}")
        return
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.command != "train":
        if world > 1:
            parser.error("report and export run in one process")
        lock = run_writer(args.run_dir) if args.command == "report" else nullcontext()
        with lock, LeagueTrainer(args.run_dir, device, resume=True) as league:
            if args.command == "report":
                print(league.report(games=args.games, round_robin=args.round_robin))
            else:
                learner = next((item for item in league.learners if item.id == args.learner), None)
                if args.learner is None:
                    learner = league.main
                if learner is None:
                    parser.error(f"unknown learner {args.learner}")
                if args.output.exists():
                    parser.error(f"output already exists: {args.output}")
                args.output.parent.mkdir(parents=True, exist_ok=True)
                save_checkpoint(args.output, learner.payload())
                print(args.output)
        return
    if args.windows < 1 or args.save_every < 1:
        parser.error("--windows and --save-every must be positive")
    if args.opponent_cache_size is not None and args.opponent_cache_size < 1:
        parser.error("--opponent-cache-size must be positive")
    if args.deck_sampling is not None and not args.resume:
        parser.error("--deck-sampling requires --resume. For a new run, use the sampling section of --config")
    if args.config is None and not args.resume:
        parser.error("a new run requires --config")
    if world > 1 and int(os.environ.get("LOCAL_WORLD_SIZE", str(world))) != world:
        parser.error("league rollout exchange requires single-node torchrun")
    train_league(args, device, world)


if __name__ == "__main__":
    main()
