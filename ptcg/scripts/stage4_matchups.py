"""Adapt both policies for each fixed Stage 3 candidate and Stage 2 meta matchup."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ptcg.decks import top_ladder_decks
from ptcg.league import League, runner_budget
from ptcg.scripts.stage3_pilot import atomic_checkpoint, integer_list, write_csv
from ptcg.scripts.train_league import infer_actions, ppo_update


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def candidate_checkpoint(stage3_dir, entry):
    checkpoint = Path(entry["checkpoint"])
    local = stage3_dir / "trials" / entry["deck"] / checkpoint.name
    if local.is_file():
        return str(local.resolve())
    return str((stage3_dir / checkpoint).resolve())


def manifest(args, pool, config_path):
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        candidates = saved["candidates"]
        if args.candidate and args.candidate != [row["deck"] for row in candidates]:
            raise ValueError("candidate selection differs from the saved run")
        candidates = [dict(row, checkpoint=candidate_checkpoint(args.stage3_dir, row))
                      for row in candidates]
    else:
        ranked = read_csv(args.stage3_dir / "leaderboard.csv")
        by_key = {row["deck"]: row for row in ranked}
        if not args.candidate:
            raise ValueError("specify at least one Stage 3 deck ID with --candidate")
        candidates = []
        for key in args.candidate:
            if key not in by_key:
                raise ValueError(f"{key} is missing from the Stage 3 leaderboard")
            row = by_key[key]
            deck_path = args.stage3_dir / "decks" / f"{key}.csv"
            cards = [int(card) for card in deck_path.read_text(encoding="utf-8-sig").replace(",", " ").split()]
            if len(cards) != 60 or min(cards) < 1:
                raise ValueError(f"invalid deck at {deck_path}")
            candidates.append(dict(deck=key, family=row["family"], origin=row["origin"],
                                   cards=cards, checkpoint=candidate_checkpoint(args.stage3_dir, row),
                                   stage3_budget=int(row["budget"]), stage3_win_rate=float(row["meta_win_rate"])))
    opponents = []
    for i in args.opponents:
        checkpoint = args.stage3_dir / "inputs" / f"policy_{i:02d}_r{args.opponent_round}.pt"
        opponents.append(dict(policy=i, cards=pool[i]["cards"], archetype=pool[i]["archetype"],
                              weight=max(1, pool[i]["matches"]), checkpoint=str(checkpoint.resolve())))
    settings = {key: getattr(args, key) for key in (
        "opponent_round", "seed", "train_games", "eval_games", "samples_per_update",
        "minibatch", "epochs", "max_decisions",
    )}
    config = dict(candidates=candidates, opponents=opponents, settings=settings)
    if config_path.exists():
        def without_paths(entries):
            return [{key: value for key, value in entry.items() if key != "checkpoint"} for entry in entries]

        if (settings != saved["settings"]
                or without_paths(opponents) != without_paths(saved["opponents"])):
            raise ValueError("meta panel or training settings differ from the saved run")
        if config == saved:
            return config
    for entry in candidates + opponents:
        if not Path(entry["checkpoint"]).is_file():
            raise ValueError(f"missing checkpoint: {entry['checkpoint']}")
    tmp = config_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(config_path)
    return config


def outcomes(result):
    return {
        f"{role}_{key}": value
        for role, index in (("candidate", 0), ("opponent", 1))
        for key, value in result.policies[index].summary().items()
    }


def train_matchup(args, candidate, opponent, folder):
    import numpy as np
    import torch

    from ptcg.model import PolicyValueNet

    folder.mkdir(parents=True, exist_ok=True)
    progress_path = folder / "progress.pt"
    device = args.device
    seed = args.seed + opponent["policy"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_rng = np.random.default_rng(seed)
    subsample = random.Random(seed)
    nets = [PolicyValueNet().to(device) for _ in range(2)]
    optimizers = [torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4) for net in nets]
    history = {"curve": [], "updates": []}
    trained = 0
    prior_secs = 0.0
    if progress_path.exists():
        saved = torch.load(progress_path, map_location="cpu", weights_only=True)
        for net, optimizer, model_state, opt_state in zip(nets, optimizers, saved["models"], saved["optimizers"]):
            net.load_state_dict(model_state)
            optimizer.load_state_dict(opt_state)
        trained, history, prior_secs = saved["trained"], saved["history"], saved["elapsed_secs"]
        train_rng.bit_generator.state = saved["train_rng"]
        subsample.setstate(saved["subsample"])
        algo, keys, pos, gauss, cached = saved["numpy"]
        np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, gauss, cached))
        torch.set_rng_state(saved["torch"])
        if device.startswith("cuda") and saved["cuda"] is not None:
            torch.cuda.set_rng_state(saved["cuda"], device)
        for name, rows in history.items():
            write_csv(folder / f"{name}.csv", rows)
        del saved
    else:
        for i, entry in enumerate((candidate, opponent)):
            weights = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
            if i == 0 and weights.get("learner_decisions") != entry["stage3_budget"]:
                raise ValueError(f"Stage 3 checkpoint budget mismatch: {entry['checkpoint']}")
            if i == 1 and (weights.get("policy_idx"), weights.get("round")) != (entry["policy"], args.opponent_round):
                raise ValueError(f"Stage 2 checkpoint metadata mismatch: {entry['checkpoint']}")
            nets[i].load_state_dict(weights["model"])
    missing = [budget for budget in args.budgets if budget not in {r["decisions_per_side"] for r in history["curve"]}]
    if not missing:
        return
    if missing[0] < trained:
        raise ValueError("new evaluation milestones must be at or after the saved training budget")

    started = time.perf_counter() - prior_secs

    def save(*names):
        algo, keys, pos, gauss, cached = np.random.get_state()
        atomic_checkpoint(torch, progress_path, dict(
            models=[net.state_dict() for net in nets], optimizers=[opt.state_dict() for opt in optimizers],
            trained=trained, history=history, elapsed_secs=time.perf_counter() - started,
            train_rng=train_rng.bit_generator.state, subsample=subsample.getstate(),
            numpy=(algo, keys.tolist(), pos, gauss, cached), torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
        ))
        for name in names:
            write_csv(folder / f"{name}.csv", history[name])

    print(f"MATCH {candidate['family']} [{candidate['deck']}] vs {opponent['policy']:02d} "
          f"{opponent['archetype']} | {device} | {args.runners} runners | resume at {trained:,}", flush=True)
    with League([candidate["cards"], opponent["cards"]], [device], args.runners,
                max(args.train_games, args.eval_games), args.max_decisions, .5) as league, \
            ThreadPoolExecutor(max_workers=1) as executor:
        def collect(games, rng):
            for net in nets:
                net.eval()
            result, = league.collect(executor, lambda _, requests: infer_actions(nets, device, requests, rng),
                                     lambda _: None, games_per_matchup=games)
            if result.games != games or result.requests != result.decisions or set(result.policies) != {0, 1}:
                raise RuntimeError("incomplete matchup rollout")
            return result

        for budget in missing:
            while trained < budget:
                if (args.run_dir / "STOP").exists():
                    return
                rollout = collect(args.train_games, train_rng)
                sizes = [len(rollout.samples.get(i, [])) for i in range(2)]
                take = min(*sizes, args.samples_per_update, budget - trained)
                if take == 0:
                    raise RuntimeError("a matchup side supplied no learner decisions")
                stats = {}
                for i, role in enumerate(("candidate", "opponent")):
                    samples = rollout.samples[i]
                    if len(samples) > take:
                        samples = subsample.sample(samples, take)
                    result = ppo_update(nets[i].train(), optimizers[i], samples, device, args.epochs, args.minibatch)
                    if not result["steps"] or result["skipped_minibatches"]:
                        raise RuntimeError(f"unusable {role} PPO update: {result}")
                    stats[f"{role}_collected"] = sizes[i]
                    stats.update({f"{role}_{key}": value for key, value in result.items()})
                    del samples
                trained += take
                update = len(history["updates"]) + 1
                history["updates"].append(dict(update=update, decisions_per_side=trained, trained_per_side=take,
                                               **outcomes(rollout), **stats))
                save("updates")
                if update == 1 or update % 10 == 0 or trained == budget:
                    print(f"  PPO {update} | {trained:,}/{args.budgets[-1]:,} per side "
                          f"| reward {history['updates'][-1]['candidate_reward_mean']:+.3f}", flush=True)
                del rollout
            if (args.run_dir / "STOP").exists():
                return
            eval_rng = np.random.default_rng(np.random.SeedSequence([seed, budget, 1]))
            result = collect(args.eval_games, eval_rng)
            row = dict(decisions_per_side=trained, updates=len(history["updates"]),
                       elapsed_secs=round(time.perf_counter() - started, 2), **outcomes(result))
            history["curve"].append(row)
            save("curve")
            print(f"  EVAL at {trained:,} per side | {row['candidate_wins']}/{row['candidate_games']} wins "
                  f"({row['candidate_win_rate']:.1%}) | stalls {row['candidate_stalls']}", flush=True)
            del result


def pair_dir(args, candidate, opponent):
    return args.run_dir / "matches" / candidate["deck"] / f"{opponent['policy']:02d}"


def missing_budgets(args, folder):
    done = {int(row["decisions_per_side"]) for row in read_csv(folder / "curve.csv")}
    return set(args.budgets) - done


def run_pair(run_dir, deck, policy, device, runners, budgets):
    import fcntl

    root = Path(run_dir)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    args = argparse.Namespace(run_dir=root, device=device, runners=int(runners),
                              budgets=integer_list(budgets), **config["settings"])
    candidate = next(row for row in config["candidates"] if row["deck"] == deck)
    opponent = next(row for row in config["opponents"] if row["policy"] == int(policy))
    folder = pair_dir(args, candidate, opponent)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (root / "STOP").exists() and missing_budgets(args, folder):
            import torch

            torch.set_num_threads(1)
            if device.startswith("cuda:"):
                torch.cuda.set_device(device)
            train_matchup(args, candidate, opponent, folder)


def stop_children(processes):
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 5
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def run_schedule(args, config, devices):
    pairs = [(c, o) for o in config["opponents"] for c in config["candidates"]]
    pending = deque((c, o, 1) for c, o in pairs if missing_budgets(args, pair_dir(args, c, o)))
    finished = len(pairs) - len(pending)
    publish(args, config)
    if not pending:
        print(f"Stage 4 complete | {finished}/{len(pairs)} matchups", flush=True)
        return 0
    devices = devices[:min(len(devices), len(pending))]
    total_runners = args.runners or max(runner_budget(), len(devices))
    width, extra = divmod(total_runners, len(devices))
    slots = {device: min(width + (i < extra), max(args.train_games, args.eval_games))
             for i, device in enumerate(devices)}
    print(f"Stage 4 | {finished}/{len(pairs)} complete | "
          + ", ".join(f"{d}={n} runners" for d, n in slots.items()), flush=True)
    active = {}
    failures = 0
    budgets = ",".join(map(str, args.budgets))
    stop = args.run_dir / "STOP"
    try:
        while pending or active:
            stopping = stop.exists()
            for device, (process, c, o, attempt) in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                del active[device]
                folder = pair_dir(args, c, o)
                if not missing_budgets(args, folder):
                    finished += 1
                    publish(args, config)
                    print(f"DONE {device} {c['deck']} vs {o['policy']:02d} | "
                          f"{finished}/{len(pairs)} complete", flush=True)
                elif not stopping:
                    retry = attempt <= args.retries
                    print(f"{'RETRY' if retry else 'FAILED'} {device} {c['deck']} vs {o['policy']:02d} | "
                          f"exit {status}, attempt {attempt} | {folder / 'console.log'}", flush=True)
                    if retry:
                        pending.append((c, o, attempt + 1))
                    else:
                        failures += 1
            if stopping:
                if not active:
                    break
            else:
                for device, runners in slots.items():
                    if device in active or not pending:
                        continue
                    c, o, attempt = pending.popleft()
                    folder = pair_dir(args, c, o)
                    folder.mkdir(parents=True, exist_ok=True)
                    log = folder / "console.log"
                    command = [
                        sys.executable, "-u", "-m", "ptcg.scripts.stage4_matchups", "--run-pair",
                        str(args.run_dir), c["deck"], str(o["policy"]), device, str(runners), budgets,
                    ]
                    with log.open("a", encoding="utf-8") as output:
                        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                                   start_new_session=True)
                    active[device] = (process, c, o, attempt)
                    print(f"START {device} {c['family']} [{c['deck']}] vs {o['policy']:02d} "
                          f"{o['archetype']} | {log}", flush=True)
            if active:
                time.sleep(1)
    finally:
        stop_children([item[0] for item in active.values()])
        publish(args, config)
    return int(failures > 0)


def select_devices(value, cuda_count):
    if value == "auto":
        return [f"cuda:{i}" for i in range(cuda_count)] or ["cpu"]
    devices = []
    for item in value.split(","):
        item = item.strip()
        if item == "cpu":
            devices.append(item)
            continue
        index = item.removeprefix("cuda:")
        if not index.isdecimal() or int(index) >= cuda_count:
            raise ValueError(f"device {item!r} unavailable with {cuda_count} visible CUDA devices")
        devices.append(f"cuda:{int(index)}")
    if len(set(devices)) != len(devices):
        raise ValueError("provide each device once")
    return devices


def publish(args, config):
    total_weight = sum(opponent["weight"] for opponent in config["opponents"])
    target = args.budgets[-1]
    matchups, progress = [], []
    for candidate in config["candidates"]:
        completed = []
        for opponent in config["opponents"]:
            rows = read_csv(pair_dir(args, candidate, opponent) / "curve.csv")
            final = next((row for row in rows if int(row["decisions_per_side"]) == target), None)
            if final:
                completed.append(dict(deck=candidate["deck"], family=candidate["family"],
                                      opponent=opponent["policy"], archetype=opponent["archetype"],
                                      weight=opponent["weight"], **final))
        matchups.extend(completed)
        if not completed:
            continue
        covered = sum(row["weight"] for row in completed)
        before = 0.0
        for row in completed:
            folder = args.run_dir / "matches" / candidate["deck"] / f"{row['opponent']:02d}"
            initial = read_csv(folder / "curve.csv")[0]
            before += row["weight"] * float(initial["candidate_win_rate"])
        after = sum(row["weight"] * float(row["candidate_win_rate"]) for row in completed)
        progress.append(dict(deck=candidate["deck"], family=candidate["family"], origin=candidate["origin"],
                             decisions_per_side=target, completed=len(completed), target=len(config["opponents"]),
                             meta_weight_covered=covered / total_weight,
                             initial_win_rate=before / covered, adapted_win_rate=after / covered,
                             eval_games=sum(int(row["candidate_games"]) for row in completed)))
    complete = [row for row in progress if row["completed"] == row["target"]]
    for name, rows in (("matchups", matchups), ("progress", progress),
                       ("ranking", sorted(complete, key=lambda row: -row["adapted_win_rate"]))):
        path = args.run_dir / f"{name}.csv"
        if rows:
            write_csv(path, rows)
        else:
            path.unlink(missing_ok=True)


def main():
    import fcntl
    import torch

    if sys.argv[1:2] == ["--run-pair"]:
        run_pair(*sys.argv[2:])
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate", action="append", help="Stage 3 leaderboard deck ID, repeatable")
    parser.add_argument("--opponents", type=integer_list, help="policy IDs (default: saved order, or the full meta)")
    parser.add_argument("--opponent-round", type=int, default=100)
    parser.add_argument("--budgets", type=integer_list, default=[65536, 196608, 491520, 983040])
    parser.add_argument("--train-games", type=int, default=48)
    parser.add_argument("--eval-games", type=int, default=96)
    parser.add_argument("--samples-per-update", type=int, default=4096)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=26120704)
    parser.add_argument("--runners", type=int, help="total across devices (default: automatic CPU budget)")
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument("--devices", default="auto", help="auto, cpu, or comma-separated visible CUDA indices")
    hardware.add_argument("--device", help="single device, e.g. cuda:0 or cpu")
    parser.add_argument("--retries", type=int, default=2, help="retries per failed matchup")
    args = parser.parse_args()
    if min(args.train_games, args.eval_games, args.samples_per_update, args.minibatch,
           args.epochs, args.max_decisions, args.opponent_round) < 1 or args.seed < 0 or args.retries < 0:
        parser.error("training counts must be positive and seed and retries must be nonnegative")
    if args.train_games % 2 or args.eval_games % 2:
        parser.error("game counts must be even to balance seats")
    args.budgets = sorted(set(args.budgets) | {0})
    if args.budgets[0] < 0:
        parser.error("budgets must be nonnegative")
    pool = top_ladder_decks()
    if args.candidate and len(set(args.candidate)) != len(args.candidate):
        parser.error("supply unique Stage 3 deck IDs")
    try:
        devices = select_devices(args.device or args.devices, torch.cuda.device_count())
    except ValueError as exc:
        parser.error(str(exc))
    if args.device == "auto":
        devices = devices[:1]
    elif args.device and len(devices) != 1:
        parser.error("use --devices for multiple devices")
    if args.runners is not None and args.runners < len(devices):
        parser.error("--runners must allow at least one runner per selected device")
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.run_dir / "config.json"
        if args.opponents is None:
            if config_path.is_file():
                saved = json.loads(config_path.read_text(encoding="utf-8"))
                args.opponents = [row["policy"] for row in saved["opponents"]]
            else:
                args.opponents = list(range(len(pool)))
        if not args.opponents or len(set(args.opponents)) != len(args.opponents) or any(
            i < 0 or i >= len(pool) for i in args.opponents
        ):
            parser.error("supply unique, valid opponent IDs")
        config = manifest(args, pool, config_path)
        def interrupted(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupted)
        try:
            return run_schedule(args, config, devices)
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    sys.exit(main())
