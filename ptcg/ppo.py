"""Signed returns and sample-weighted Stage One PPO."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .stage1_metrics import TokenProfile

# Also used by the legacy league trainer.
GAMMA, CLIP, VF_COEF, ENT_COEF = 0.999, 0.2, 0.5, 1e-4


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = GAMMA
    gae_lambda: float = 0.99
    advantage: str = "gae"
    clip_epsilon: float = CLIP
    value_coef: float = VF_COEF
    entropy_coef: float = ENT_COEF
    gradient_clip: float = 1.0


def compute_gae(samples, finishes, bootstrap, config=PPOConfig()):
    """Use the next decision state's seat to transport zero-sum values."""
    trajectories = defaultdict(list)
    for sample in samples:
        trajectories[sample["gid"]].append(sample)
    for gid, trajectory in trajectories.items():
        finish = finishes.get(gid)
        terminated = finish is not None and finish["terminated"]
        last = trajectory[-1]
        reward = 0.0
        if terminated:
            result = finish["result"]
            if result not in (0, 1, 2):
                raise ValueError(f"invalid terminal result {result}")
            reward = 0.0 if result == 2 else (1.0 if result == last["seat"] else -1.0)
            next_seat, next_value = last["seat"], 0.0
        else:
            next_seat, next_value = bootstrap[gid]
        advantage, discounted = 0.0, next_value
        for sample in reversed(trajectory):
            value = sample["value"]
            sign = 1 if next_seat == sample["seat"] else -1
            discount = sign * config.gamma
            if config.advantage == "gae":
                delta = reward + discount * next_value - value
                advantage = delta + discount * config.gae_lambda * advantage
                target = value + advantage
            else:
                discounted = reward + discount * discounted
                target = discounted
                advantage = target - value
            sample.update(adv=advantage, ret=target)
            next_seat, next_value = sample["seat"], value
            reward = 0.0


def ppo_update(raw, network, optimizer, samples, device, *, rank=0, world=1,
               epochs=2, minibatch=2048, config=PPOConfig(), seed=0, profile=False):
    columns = samples.columns
    if not len(columns) or not np.isfinite(columns).all():
        raise FloatingPointError("PPO requires finite advantages, targets, values and rollout log probabilities")
    adv, targets, old_logp, old_values = columns.T
    normalized = (adv - adv.mean()) / max(adv.std(), 1e-8)
    targets_var = targets.var()
    explained = float(1 - (targets - old_values).var() / targets_var) if targets_var > 0 else None
    rng = np.random.default_rng(seed)
    deck_totals = torch.zeros((len(samples.decks), 7), dtype=torch.float64, device=device)
    first_ratio_error = torch.zeros((), dtype=torch.float64, device=device)
    tokens = TokenProfile() if profile else None
    steps = 0
    for _ in range(epochs):
        order = rng.permutation(len(samples))
        for start in range(0, len(order), minibatch):
            global_indices = order[start:start + minibatch]
            local = global_indices[rank::world]
            # A short tail still participates in DDP on every rank.
            actual = len(local)
            if not actual:
                local = global_indices[:1]
            selected = [samples[i] for i in local]
            if tokens is not None:
                tokens.observe(selected)
            batch = {key: value.to(device) for key, value in raw.collate(selected).items()}
            scores, values = network(batch)
            logp, entropy = raw.statistics(scores, batch)
            delta = logp - torch.as_tensor(old_logp[local], device=device)
            advantage = torch.as_tensor(normalized[local], device=device)
            target = torch.as_tensor(targets[local], device=device)
            ratio = delta.exp()
            clipped = ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon)
            policy = -torch.minimum(ratio * advantage, clipped * advantage)
            value_loss = (values - target).square()
            loss = (policy + config.value_coef * value_loss - config.entropy_coef * entropy)
            valid = (torch.isfinite(loss).all() & torch.isfinite(ratio).all()).to(torch.int32)
            if world > 1:
                torch.distributed.all_reduce(valid, op=torch.distributed.ReduceOp.MIN)
            if not valid.item():
                raise FloatingPointError("non-finite PPO objective")
            optimizer.zero_grad(set_to_none=True)
            (loss[:actual].sum() * (world / len(global_indices))).backward()
            grad = torch.nn.utils.clip_grad_norm_(network.parameters(), config.gradient_clip,
                                                 error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = delta.expm1() - delta
                clipped_mask = (ratio - 1).abs() > config.clip_epsilon
                metrics = torch.stack((policy, value_loss, entropy, kl, clipped_mask, grad.expand(len(local)), ratio), dim=1)
                indices = torch.as_tensor(samples.deck_indices[local[:actual]], dtype=torch.long, device=device)
                deck_totals.index_add_(0, indices, metrics[:actual])
                if steps == 0 and actual:
                    first_ratio_error = (ratio[:actual] - 1).abs().max()
            steps += 1
    if world > 1:
        torch.distributed.all_reduce(deck_totals)
        torch.distributed.all_reduce(first_ratio_error, op=torch.distributed.ReduceOp.MAX)
    profile_stats = {}
    if tokens is not None:
        token_counts = torch.tensor([tokens.valid, tokens.allocated], device=device, dtype=torch.long)
        if world > 1:
            torch.distributed.all_reduce(token_counts)
        valid, allocated = token_counts.tolist()
        profile_stats = dict(update_valid_tokens=valid, update_allocated_tokens=allocated,
                             update_padding_ratio=1 - valid / allocated)
    names = ("policy_loss", "value_loss", "entropy", "approximate_kl", "clip_fraction", "gradient_norm", "ratio_mean")
    totals = deck_totals.cpu().numpy()
    counts = np.bincount(samples.deck_indices)
    errors = targets - old_values
    per_deck = {}
    order = np.argsort(samples.deck_indices, kind="stable")
    groups = np.split(order, counts.cumsum()[:-1])
    for name, group, metrics in zip(samples.decks, groups, totals):
        variance = targets[group].var()
        per_deck[str(name)] = dict(zip(names, (metrics / (len(group) * epochs)).tolist()),
                                   explained_variance=float(1 - errors[group].var() / variance) if variance > 0 else None)
    return dict(zip(names, (totals.sum(axis=0) / (len(samples) * epochs)).tolist()),
                explained_variance=explained, steps=steps,
                first_minibatch_ratio_max_abs_error=first_ratio_error.item(), **profile_stats), per_deck
