"""PPO update: per-game GAE with seat sign-flips + clipped objective (single & DDP)."""
from __future__ import annotations

import numpy as np
import torch

GAMMA = 0.999
CLIP = 0.2
VF_COEF = 0.5
ENT_COEF = 1e-4


def compute_gae(samples, fins: dict[int, dict], bootstrap: dict[int, tuple]):
    """Attach 'adv'/'ret' to each sample (acting seat's perspective).

    samples: this window's decisions (arrival order, have gid/seat/value).
    fins: gid -> finish report for games ENDED in this window (result: 0/1/2).
    bootstrap: gid -> (seat, value) carried from previous window for running games.
    Returns new bootstrap for games still running.
    """
    by_game: dict[int, list] = {}
    for s in samples:
        by_game.setdefault(s["gid"], []).append(s)

    new_boot: dict[int, tuple] = {}
    for g, seq in by_game.items():
        fin = fins.get(g)
        last = seq[-1]
        rewards = [0.0] * len(seq)
        if fin is not None:
            res = fin["result"]
            rewards[-1] = 0.0 if res == 2 else (1.0 if res == last["seat"] else -1.0)
            G = 0.0                       # terminal: no bootstrap
        else:
            boot = bootstrap.get(g)
            if boot is None:
                G = 0.0
                G_seat = last["seat"]
            else:
                b_seat, b_val = boot
                G = b_val * (1.0 if b_seat == last["seat"] else -1.0)
                G_seat = last["seat"]

        # backward with seat flips
        seat_next = last["seat"]
        for t in range(len(seq) - 1, -1, -1):
            s = seq[t]
            flip = 1.0 if seat_next == s["seat"] else -1.0
            G = rewards[t] + GAMMA * G * flip
            s["ret"] = G
            s["adv"] = G - s["value"]
            seat_next = s["seat"]
        if fin is None:
            new_boot[g] = (last["seat"], last["value"])
    return new_boot


def compute_old_logp(net, samples, device, minibatch: int = 4096):
    with torch.no_grad():
        for start in range(0, len(samples), minibatch):
            mb = samples[start : start + minibatch]
            batch = net.collate(mb)
            batch = {k: v.to(device) for k, v in batch.items()}
            logp, _, _ = net.evaluate(batch)
            for j, s in enumerate(mb):
                s["old_logp"] = float(logp[j])


def ppo_update(collate_net, forward_net, opt, samples, device, rank: int = 0, world: int = 1,
               epochs: int = 2, minibatch: int = 2048):
    adv = np.array([s["adv"] for s in samples], dtype=np.float32)
    finite = np.isfinite(adv)
    n_bad = int((~finite).sum())
    if n_bad:
        print(f"[train] dropping {n_bad} samples with non-finite advantages", flush=True)
        samples = [s for s, f in zip(samples, finite) if f]
        adv = adv[finite]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for i, s in enumerate(samples):
        s["adv_n"] = float(adv[i])

    my_idx = [i for i in range(len(samples)) if i % world == rank]
    stats = dict(pi_loss=0.0, v_loss=0.0, ent=0.0, steps=0)
    for _ in range(epochs):
        perm = np.random.permutation(len(my_idx))
        mb_size = max(1, minibatch // world)
        chunks = [my_idx[i : i + mb_size] for i in range(0, len(my_idx), mb_size)]
        for ch in chunks:
            mb = [samples[i] for i in ch]
            batch = collate_net.collate(mb)
            batch = {k: v.to(device) for k, v in batch.items()}
            from .model import PolicyValueNet
            logits, value, mask = forward_net(batch)
            logp, ent, value = PolicyValueNet.losses_from_outputs(logits, value, mask, batch)
            old = torch.tensor([s["old_logp"] for s in mb], device=device)
            advn = torch.tensor([s["adv_n"] for s in mb], device=device)
            ret = torch.tensor([s["ret"] for s in mb], device=device)
            ratio = (logp - old).clamp(-40.0, 40.0).exp().clamp(1e-8, 10.0)  # bound A<0 ratio hole
            s1 = ratio * advn
            s2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * advn
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = 0.5 * (value - ret).pow(2).mean()
            loss = pi_loss + VF_COEF * v_loss - ENT_COEF * ent
            if not torch.isfinite(loss):
                print(f"[train] non-finite loss in minibatch -> skipped "
                      f"(pi={float(pi_loss):.3e} v={float(v_loss):.3e})", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(forward_net.parameters(), 1.0)
            opt.step()
            stats["pi_loss"] += float(pi_loss); stats["v_loss"] += float(v_loss)
            stats["ent"] += float(ent); stats["steps"] += 1
    n = max(stats["steps"], 1)
    return {k: stats[k] / n for k in ("pi_loss", "v_loss", "ent")} | dict(steps=n)
