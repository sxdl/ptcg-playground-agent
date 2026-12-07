"""Stage 2 entry point for parallel round-robin league training."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ptcg.league import League, Outcomes, RunnerTuner, available_cpus, runner_budget
from ptcg.league_metrics import write_policy_csv

# Spawned engine runners import the entry point. Load Torch only in the parent.

def action_batch(net, samples, device):
    import torch

    batch = net.collate(samples)
    batch["min_count"] = torch.tensor([int(s["min_count"]) for s in samples])
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def action_logits(logits, batch):
    import torch

    valid = batch["opt_valid"]
    options = logits.float().masked_fill(~valid, -1e9)
    # A stop option allows the policy to learn when to pick fewer than maxCount.
    return torch.cat((options, torch.zeros_like(options[:, :1])), dim=1)


def sample_actions(logits, samples, rng):
    import numpy as np

    actions = []
    logps = []
    for row, sample in zip(logits, samples):
        n_opt = int(sample["n_opt"])
        minimum = int(sample["min_count"])
        maximum = int(sample["max_count"])
        if not np.isfinite(row[:n_opt]).all():
            raise FloatingPointError("non-finite rollout action logits")
        # The final entry is the stop action. Sample ordered choices without
        # replacement and accumulate the same conditional logp used in PPO.
        scores = np.empty(n_opt + 1, dtype=np.float64)
        scores[:n_opt] = row[:n_opt]
        action = []
        logp = 0.0
        for step in range(maximum):
            scores[n_opt] = 0.0 if step >= minimum else -np.inf
            choice = int((scores + rng.gumbel(size=scores.shape)).argmax())
            logp += scores[choice] - np.logaddexp.reduce(scores)
            if choice == n_opt:
                break
            action.append(choice)
            scores[choice] = -np.inf
        actions.append(action)
        logps.append(float(logp))
    return actions, logps


def action_logp(scores, picks, batch):
    import torch
    import torch.nn.functional as F

    stop = scores.shape[1] - 1
    lengths = picks.ge(0).sum(dim=1)
    # Include the probability of choosing stop when fewer than maxCount were picked.
    picks = F.pad(picks, (0, 1), value=-1)
    steps = torch.arange(picks.shape[1], device=picks.device)[None, :]
    chosen_stop = (steps == lengths[:, None]) & (steps < batch["max_count"][:, None])
    picks = picks.masked_fill(chosen_stop, stop)
    active = picks.ge(0)
    indices = picks.clamp(min=0)
    chosen = F.one_hot(indices, num_classes=stop + 1).bool() & active[:, :, None]
    available = (chosen.cumsum(dim=1) - chosen.long()) == 0
    available[:, :, stop] &= steps >= batch["min_count"][:, None]
    logps = scores[:, None, :].masked_fill(~available, -1e9).log_softmax(dim=-1)
    joint = (logps.gather(2, indices[:, :, None]).squeeze(2) * active).sum(dim=1)
    entropy = -(logps.exp() * logps).sum(dim=-1)
    return joint, (entropy * active).sum(dim=1) / active.sum(dim=1).clamp(min=1)


def infer_actions(nets, device, requests, rng):
    import torch

    start = time.perf_counter()
    outputs = []
    collate_secs = 0.0
    with torch.inference_mode():
        for policy, samples in requests.items():
            # Preserve legal empty actions and check the engine's selection bounds.
            for sample in samples:
                sample["max_count"] = min(int(sample["max_count"]), int(sample["n_opt"]))
                if sample["min_count"] > sample["max_count"]:
                    raise ValueError(f"cannot encode {sample['min_count']} required selections "
                                     f"among {sample['n_opt']} encoded options")
            net = nets[policy]
            collate_start = time.perf_counter()
            batch = net.collate_inputs(samples)
            collate_secs += time.perf_counter() - collate_start
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            logits, values, _ = net(batch)
            outputs.append((logits.float(), values.float()[:, None]))
        # Enqueue all available policy batches before synchronizing this device.
        width = max(logits.shape[1] for logits, _ in outputs)
        rows = []
        for logits, values in outputs:
            if logits.shape[1] < width:
                logits = torch.nn.functional.pad(logits, (0, width - logits.shape[1]), value=-1e9)
            rows.append(torch.cat((logits, values), dim=1))
        merged = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
        output = merged.cpu().numpy()
    forward_done = time.perf_counter()
    results = {}
    offset = 0
    for policy, samples in requests.items():
        rows = output[offset:offset + len(samples)]
        actions, logps = sample_actions(rows[:, :-1], samples, rng)
        results[policy] = actions, rows[:, -1].tolist(), logps
        offset += len(samples)
    return results, forward_done - start, collate_secs


def ppo_update(net, optimizer, samples, device, epochs, minibatch):
    import numpy as np
    import torch

    from ptcg.ppo import CLIP, ENT_COEF, VF_COEF

    stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, approx_kl=0.0, clip_fraction=0.0)
    steps = skipped = 0
    if samples:
        advantages = np.array([s["adv"] for s in samples], dtype=np.float32)
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        totals = torch.zeros(len(stats), device=device)
        for _ in range(epochs):
            order = np.random.permutation(len(samples))
            for start in range(0, len(samples), minibatch):
                indices = order[start:start + minibatch]
                subset = [samples[i] for i in indices]
                batch = action_batch(net, subset, device)
                logits, value, _ = net(batch)
                logp, entropy = action_logp(action_logits(logits, batch), batch["action_idx"], batch)
                old = torch.tensor([s["old_logp"] for s in subset], device=device)
                adv = torch.as_tensor(normalized[indices], device=device)
                ret = torch.tensor([s["ret"] for s in subset], device=device)
                delta = (logp - old).clamp(-40, 40)
                ratio = delta.exp()
                clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
                pi_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
                v_loss = 0.5 * (value - ret).square().mean()
                entropy = entropy.mean()
                loss = pi_loss + VF_COEF * v_loss - ENT_COEF * entropy
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    skipped += 1
                    continue
                optimizer.step()
                with torch.no_grad():
                    totals += torch.stack((pi_loss, v_loss, entropy,
                                           (ratio - 1 - delta).mean(),
                                           ((ratio - 1).abs() > CLIP).float().mean()))
                steps += 1
        if steps:
            stats = dict(zip(stats, (totals / steps).cpu().tolist()))
    return dict(stats, steps=steps, skipped_minibatches=skipped)


def log_text(path, message, *, details=()):
    print(message, flush=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(message + "\n")
        for line in details:
            log.write(line + "\n")


def round_details(summary, policies):
    yield "  Device   Games  Policy batches  Batch avg/max  Dec/wave  Collate(s)  Forward+copy(s)  Pipe wait/I/O(s)"
    for device, info in summary["inference"].items():
        per_wave = info["requests"] / max(info["inference_waves"], 1)
        forward = info["forward_and_transfer_secs"] - info["collate_secs"]
        yield (f"  {device:7} {info['games']:6,} {info['batches']:15,}  "
               f"{info['mean_batch_size']:8.2f}/{info['max_batch_size']:<3} {per_wave:9.2f}  "
               f"{info['collate_secs']:10.2f} {forward:16.2f}  "
               f"{info['pipe_wait_secs']:8.2f}/{info['pipe_io_secs']:.2f}")
    yield "  ID  Wins Loss Draw Stall Other   Reward  Return  Samples   Pi loss    V loss       KL  Archetype"
    for p in policies:
        yield (f"  {p['policy']:02d}  {p['wins']:4} {p['losses']:4} {p['draws']:4} {p['stalls']:5} "
               f"{p['unresolved']:5} {p['reward_mean']:+8.3f} {p['mean_return']:+7.3f}  "
               f"{p['samples']:7,}  {p['pi_loss']:+8.4f}  {p['v_loss']:8.4f}  "
               f"{p['approx_kl']:7.4f}  {p['archetype'] or ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-ckpt", required=True)
    parser.add_argument("--n-policies", type=int, default=30)
    parser.add_argument("--games-per-matchup", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--run-dir", default="runs/league")
    parser.add_argument("--runners", default="auto", help="auto or a fixed total runner count")
    parser.add_argument("--devices", default="auto", help="auto, cpu, or comma-separated CUDA indices")
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--batch-wait-ms", type=float, default=0.5)
    args = parser.parse_args()
    positive = ("games_per_matchup", "rounds", "epochs", "minibatch", "max_decisions")
    if args.n_policies < 2 or any(getattr(args, key) < 1 for key in positive):
        parser.error("need at least two policies and positive game, training and runner counts")
    if not 0 <= args.batch_wait_ms < float("inf"):
        parser.error("--batch-wait-ms must be finite and nonnegative")
    automatic = args.runners == "auto"
    if automatic:
        capacity = runner_budget()
    else:
        try:
            capacity = int(args.runners)
        except ValueError:
            parser.error("--runners expects auto or a positive integer")
    if capacity < 1:
        parser.error("runner count must be positive")

    import numpy as np
    import torch

    from ptcg.decks import top_ladder_decks
    from ptcg.model import PolicyValueNet

    n_cuda = torch.cuda.device_count()
    if args.devices == "cpu" or (args.devices == "auto" and not n_cuda):
        devices = ["cpu"]
    elif args.devices == "auto":
        devices = [f"cuda:{i}" for i in range(n_cuda)]
    else:
        try:
            indices = [int(s) for s in args.devices.split(",")]
        except ValueError:
            parser.error("--devices expects auto, cpu, or CUDA indices, e.g. 0,1")
        if len(set(indices)) != len(indices) or any(not 0 <= i < n_cuda for i in indices):
            parser.error("CUDA device indices must be unique and visible to Torch")
        devices = [f"cuda:{i}" for i in indices]
    torch.set_num_threads(1)

    decks = top_ladder_decks(args.n_policies)
    n = len(decks)
    if n != args.n_policies:
        parser.error(f"requested {args.n_policies} policies but the deck pool provides {n}")
    matchup_count = n * (n - 1) // 2
    if automatic:
        capacity = max(capacity, min(len(devices), matchup_count))
    runner_limit = matchup_count * args.games_per_matchup
    capacity = min(capacity, runner_limit)
    device_count = min(len(devices), capacity, matchup_count)
    if os.name == "nt":
        # Windows multiprocessing waits on all of a device's pipe handles at once.
        windows_capacity = 60 * device_count
        if automatic:
            runner_limit = min(runner_limit, windows_capacity)
            capacity = min(capacity, runner_limit)
        elif capacity > windows_capacity:
            parser.error("Windows supports up to 60 runner pipes per device")
    if automatic:
        capacity = capacity // device_count * device_count
        runner_limit = runner_limit // device_count * device_count
    league = League([d["cards"] for d in decks], devices, capacity, args.games_per_matchup,
                    args.max_decisions, args.batch_wait_ms,
                    runner_limit=runner_limit if automatic else capacity)
    devices = league.devices
    tuner = RunnerTuner(capacity, len(devices), limit=runner_limit) if automatic else None
    if tuner:
        league.set_active_runners(tuner.target)
    state = torch.load(args.init_ckpt, map_location="cpu")["model"]
    replicas = [[PolicyValueNet().to(device) for _ in decks] for device in devices]
    for nets in replicas:
        for net in nets:
            net.load_state_dict(state)
    del state
    homes = [i % len(devices) for i in range(n)]
    optimizers = [
        torch.optim.AdamW(replicas[home][i].parameters(), lr=args.lr, weight_decay=1e-4)
        for i, home in enumerate(homes)
    ]
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    text_path = run_dir / "train.log"
    policy_dir = run_dir / "policies"
    if any(run_dir.glob("policy_*_r*.pt")) or any(policy_dir.glob("policy_*.csv")):
        parser.error(f"{run_dir} contains league checkpoints or policy metrics. Choose a fresh --run-dir.")
    try:
        log_path.touch(exist_ok=False)
    except FileExistsError:
        parser.error(f"{log_path} already exists. Choose a fresh --run-dir.")
    expected_games = len(league.matchups) * args.games_per_matchup
    rngs = [np.random.default_rng() for _ in devices]

    def infer(device_idx, requests):
        return infer_actions(replicas[device_idx], devices[device_idx], requests, rngs[device_idx])

    run_config = dict(args=vars(args), devices=devices, runners=sum(league.targets),
                      runner_pool=sum(league.targets), runners_per_device=list(league.targets),
                      runner_candidates=list(tuner.candidates) if tuner else [],
                      policy_count=n, matchup_count=len(league.matchups), games_per_round=expected_games,
                      cpu_affinity_count=available_cpus())
    groups = ", ".join(f"{device}={count}" for device, count in
                       zip(devices, run_config["runners_per_device"]))
    log_text(text_path, f"Stage 2 | {n} policies | {sum(league.targets)} initial runners ({groups}) | "
                        f"{len(league.matchups)} matchups | {expected_games:,} games/round | {args.rounds} rounds",
             details=(f"  Checkpoint: {args.init_ckpt}",
                      f"  Policy metrics: {policy_dir / 'policy_*.csv'}",
                      f"  CPU affinity: {run_config['cpu_affinity_count']} logical CPUs; "
                      f"batch wait: {args.batch_wait_ms:g} ms; minibatch: {args.minibatch}; epochs: {args.epochs}"))

    training_start = time.perf_counter()
    with league, ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for rnd in range(1, args.rounds + 1):
            start = time.perf_counter()
            if tuner:
                tuner.begin(rnd)
                league.set_active_runners(tuner.target)
                if tuner.tuning:
                    log_text(text_path, f"R{rnd:03d}/{args.rounds} runner tuning | "
                             f"testing {tuner.target} runners first | "
                             f"candidates: {', '.join(map(str, tuner.remaining))}")
            for nets in replicas:
                for net in nets:
                    net.eval()

            def progress(rollouts):
                elapsed = time.perf_counter() - start
                games = sum(r.games for r in rollouts)
                decisions = sum(r.requests for r in rollouts)
                batches = sum(r.batches for r in rollouts)
                waves = sum(r.inference_waves for r in rollouts)
                active = sum(r.active_runners for r in rollouts)
                log_text(text_path, f"R{rnd:03d}/{args.rounds} rollout | {games:,}/{expected_games:,} games "
                         f"({games / expected_games:.1%}) | {games / elapsed:.1f} games/s | "
                         f"{decisions / elapsed:,.0f} decisions/s | "
                         f"{decisions / max(batches, 1):.2f} decisions/policy batch | "
                         f"{decisions / max(waves, 1):.2f} decisions/wave | "
                         f"runners {active}/{sum(league.targets)} | {elapsed:.1f}s")

            def tuning_update(message):
                log_text(text_path, f"R{rnd:03d}/{args.rounds} runner tuning | {message}")

            rollouts = league.collect(pool, infer, progress, tuner, tuning_update)
            rollout_done = time.perf_counter()
            if tuner:
                if tuner.tuning:
                    tuner.finish()
                    tuning_update(f"selected {tuner.selected} runners at round end")
                league.set_active_runners(tuner.selected)
            games = sum(r.games for r in rollouts)
            decisions = sum(r.decisions for r in rollouts)
            if games != expected_games or decisions != sum(r.requests for r in rollouts):
                raise RuntimeError(f"incomplete rollout: {games}/{expected_games} games, {decisions} decisions")
            progress(rollouts)

            per_policy = {i: [] for i in range(n)}
            matchup_records = []
            policy_records = []
            for rollout in rollouts:
                for i, samples in rollout.samples.items():
                    per_policy[i].extend(samples)
                rollout.samples.clear()
                for pair, result in rollout.matchups.items():
                    matchup_records.append(dict(policies=pair, **result.summary()))
            for i, deck in enumerate(decks):
                result = Outcomes()
                for rollout in rollouts:
                    part = rollout.policies.get(i)
                    if part:
                        result.merge(part)
                samples = per_policy[i]
                policy_records.append(dict(policy=i, archetype=deck.get("archetype"),
                                           device=devices[homes[i]], samples=len(samples),
                                           mean_return=sum(s["ret"] for s in samples) / max(len(samples), 1),
                                           mean_value=sum(s["value"] for s in samples) / max(len(samples), 1),
                                           **result.summary()))

            def update(device_idx):
                stats = {}
                device = devices[device_idx]
                for i in range(device_idx, n, len(devices)):
                    net = replicas[device_idx][i].train()
                    update_start = time.perf_counter()
                    stats[i] = ppo_update(net, optimizers[i], per_policy[i],
                                          device, args.epochs, args.minibatch)
                    stats[i]["ppo_secs"] = round(time.perf_counter() - update_start, 3)
                return stats

            log_text(text_path, f"R{rnd:03d}/{args.rounds} PPO | {n} policies, {decisions:,} samples")
            ppo_start = time.perf_counter()
            for results in pool.map(update, range(len(devices))):
                for i, stats in results.items():
                    policy_records[i].update(stats)
            per_policy.clear()
            del samples
            ppo_done = time.perf_counter()

            if rnd < args.rounds:
                for i, home in enumerate(homes):
                    updated = replicas[home][i].state_dict()
                    for device_idx, nets in enumerate(replicas):
                        if device_idx != home:
                            nets[i].load_state_dict(updated)
                for device in devices:
                    if device != "cpu":
                        torch.cuda.synchronize(device)
            sync_done = time.perf_counter()

            elapsed = rollout_done - start
            summary = dict(round=rnd, prepare_secs=round(ppo_start - rollout_done, 3),
                           rollout_secs=round(elapsed, 3), ppo_secs=round(ppo_done - ppo_start, 3),
                           sync_secs=round(sync_done - ppo_done, 3), games=games, decisions=decisions,
                           games_per_sec=games / elapsed, samples_per_sec=decisions / elapsed,
                           draws=sum(r.draws for r in rollouts), stalls=sum(r.stalls for r in rollouts),
                           unresolved=sum(r.unresolved for r in rollouts),
                           selected_runners=sum(league.targets),
                           runner_pool=len(league.runners),
                           runner_trials={r: round(rate, 1) for r, rate in tuner.measurements.items()}
                           if tuner else {},
                           inference={device: r.inference_summary() for device, r in zip(devices, rollouts)})
            if rnd % 5 == 0 or rnd == args.rounds:
                for i, home in enumerate(homes):
                    path = run_dir / f"policy_{i:02d}_r{rnd}.pt"
                    temporary_path = path.with_suffix(".tmp")
                    torch.save(dict(model=replicas[home][i].state_dict(), round=rnd, policy_idx=i),
                               temporary_path)
                    temporary_path.replace(path)
            finished = time.perf_counter()
            round_secs = finished - start
            elapsed_secs = round(finished - training_start, 3)
            summary.update(secs=round(round_secs, 3), elapsed_secs=elapsed_secs,
                           round_games_per_sec=games / round_secs,
                           round_samples_per_sec=decisions / round_secs,
                           checkpoint_secs=round(finished - sync_done, 3))
            with log_path.open("a", encoding="utf-8") as log:
                record = dict(summary, policies=policy_records,
                              matchups=sorted(matchup_records, key=lambda record: record["policies"]))
                if rnd == 1:
                    record["run_config"] = run_config
                log.write(json.dumps(record, allow_nan=False) + "\n")
            for policy in policy_records:
                row = dict(policy, round=rnd, elapsed_secs=elapsed_secs)
                write_policy_csv(policy_dir, [row], append=True)
            log_text(text_path, f"R{rnd:03d}/{args.rounds} complete | {games:,} games, {decisions:,} decisions | "
                     f"rollout {elapsed:.1f}s, PPO {summary['ppo_secs']:.1f}s, total {round_secs:.1f}s | "
                     f"{summary['round_samples_per_sec']:,.0f} decisions/s end-to-end | "
                     f"runners {summary['selected_runners']} | "
                     f"draws {summary['draws']}, stalls {summary['stalls']}, unresolved {summary['unresolved']}",
                     details=round_details(summary, policy_records))


if __name__ == "__main__":
    main()
