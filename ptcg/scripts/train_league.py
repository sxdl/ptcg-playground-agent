"""Stage 2 entry point for parallel round-robin league training."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ptcg.league import League, Outcomes, available_cpus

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


def sample_actions(scores, batch):
    import torch

    stop = scores.shape[1] - 1
    steps = torch.arange(stop, device=scores.device)[None, :]
    minimum = batch["min_count"][:, None]
    maximum = batch["max_count"][:, None]

    # A Gumbel sort draws the ordered prefix without replacement. Stop becomes
    # eligible after the mandatory prefix, using a fresh draw for the suffix.
    options = scores[:, :stop]
    prefix = (options - torch.empty_like(options).exponential_().log()).argsort(dim=1, descending=True)
    selected = torch.zeros_like(options, dtype=torch.bool).scatter_(1, prefix, steps < minimum)
    suffix_scores = scores.clone()
    suffix_scores[:, :stop].masked_fill_(selected, -1e9)
    suffix = (suffix_scores - torch.empty_like(scores).exponential_().log()).argsort(dim=1, descending=True)
    picks = torch.where(steps < minimum, prefix, suffix.gather(1, (steps - minimum).clamp(min=0)))
    before_stop = (picks != stop).cumprod(dim=1).bool()
    return picks.masked_fill(~before_stop | (steps >= maximum), -1)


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


def infer_actions(net, device, samples):
    import torch

    # Match the model's option cap and preserve empty actions allowed by the engine.
    for sample in samples:
        sample["max_count"] = min(int(sample["max_count"]), int(sample["n_opt"]))
        if sample["min_count"] > sample["max_count"]:
            raise ValueError(f"cannot encode {sample['min_count']} required selections "
                             f"among {sample['n_opt']} encoded options")
    with torch.no_grad():
        batch = action_batch(net, samples, device)
        logits, values, _ = net(batch)
        scores = action_logits(logits, batch)
        picks = sample_actions(scores, batch)
        width = max(s["max_count"] for s in samples)
        picks = picks[:, :width]
        logps, _ = action_logp(scores, picks, batch)
        actions = [[x for x in row if x >= 0] for row in picks.cpu().tolist()]
        values, logps = torch.stack((values, logps)).cpu().tolist()
    return actions, values, logps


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
    parser.add_argument("--runners", type=int, default=min(88, max(1, available_cpus() - 4)))
    parser.add_argument("--devices", default="auto", help="auto, cpu, or comma-separated CUDA indices")
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--batch-wait-ms", type=float, default=0.5)
    args = parser.parse_args()
    positive = ("games_per_matchup", "rounds", "epochs", "minibatch", "runners", "max_decisions")
    if args.n_policies < 2 or any(getattr(args, key) < 1 for key in positive):
        parser.error("need at least two policies and positive game, training and runner counts")
    if not 0 <= args.batch_wait_ms < float("inf"):
        parser.error("--batch-wait-ms must be finite and nonnegative")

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
    league = League([d["cards"] for d in decks], devices, args.runners, args.games_per_matchup,
                    args.max_decisions, args.batch_wait_ms)
    devices = league.devices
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
    if any(run_dir.glob("policy_*_r*.pt")):
        parser.error(f"{run_dir} contains league checkpoints. Choose a fresh --run-dir.")
    try:
        log_path.touch(exist_ok=False)
    except FileExistsError:
        parser.error(f"{log_path} already exists. Choose a fresh --run-dir.")
    expected_games = len(league.matchups) * args.games_per_matchup

    def infer(device_idx, policy, samples):
        return infer_actions(replicas[device_idx][policy], devices[device_idx], samples)

    run_config = dict(args=vars(args), devices=devices, runners=league.runner_count,
                      runners_per_device=[league.runner_groups.count(i) for i in range(len(devices))],
                      policy_count=n, matchup_count=len(league.matchups), games_per_round=expected_games)
    print(json.dumps(dict(event="start", **run_config)), flush=True)

    with league, ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for rnd in range(1, args.rounds + 1):
            start = time.perf_counter()

            def progress(games, decisions):
                print(json.dumps(dict(event="rollout", round=rnd, games=games,
                                      expected_games=expected_games, decisions=decisions,
                                      secs=round(time.perf_counter() - start, 1))), flush=True)

            rollouts = league.collect(pool, infer, progress)
            rollout_done = time.perf_counter()
            games = sum(r.games for r in rollouts)
            decisions = sum(r.decisions for r in rollouts)
            if games != expected_games or decisions != sum(r.requests for r in rollouts):
                raise RuntimeError(f"incomplete rollout: {games}/{expected_games} games, {decisions} decisions")
            progress(games, decisions)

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
                    stats[i] = ppo_update(replicas[device_idx][i], optimizers[i], per_policy[i],
                                          device, args.epochs, args.minibatch)
                return stats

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
            summary.update(secs=round(round_secs, 3), round_games_per_sec=games / round_secs,
                           round_samples_per_sec=decisions / round_secs,
                           checkpoint_secs=round(finished - sync_done, 3))
            with log_path.open("a", encoding="utf-8") as log:
                record = dict(summary, policies=policy_records,
                              matchups=sorted(matchup_records, key=lambda record: record["policies"]))
                if rnd == 1:
                    record["run_config"] = run_config
                log.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(dict(event="round", **summary)), flush=True)


if __name__ == "__main__":
    main()
