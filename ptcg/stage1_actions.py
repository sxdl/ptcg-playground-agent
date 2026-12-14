"""Ordered selection from a dynamic engine menu."""
from __future__ import annotations

import numpy as np


def sample_selection(scores, minimum, maximum, rng, deterministic=False):
    """The last score is STOP. Engine indices are returned in draw order."""
    n = len(scores) - 1
    if not 0 <= minimum <= maximum <= n:
        raise ValueError(f"invalid engine menu: {minimum=}, {maximum=}, {n=}")
    available = np.array(scores, dtype=np.float64, copy=True)
    if not np.isfinite(available).all():
        raise FloatingPointError("non-finite selection scores")
    stop_score = available[n]
    picks, joint, entropy_sum, entropy_steps = [], 0.0, 0.0, 0
    for step in range(maximum):
        available[n] = stop_score if step >= minimum else -np.inf
        # Center before adding Gumbels and taking log-sum-exp. A large common
        # offset would otherwise erase both the noise and log-probability.
        centered = available - available.max()
        choice = int((centered if deterministic else centered + rng.gumbel(size=n + 1)).argmax())
        legal = centered[np.isfinite(available)]
        normalizer = np.logaddexp.reduce(legal)
        log_probs = legal - normalizer
        joint += centered[choice] - normalizer
        if len(legal) > 1:
            entropy_sum -= float(np.exp(log_probs) @ log_probs) / np.log(len(legal))
            entropy_steps += 1
        if choice == n:
            break
        picks.append(choice)
        available[choice] = -np.inf
    return picks, float(joint), float(entropy_sum), entropy_steps


def selection_statistics(scores, valid, picks, lengths, minimum, maximum):
    """Joint log probability and sum of conditional entropies per decision."""
    import torch

    stop = scores.shape[1] - 1
    available = valid
    joint = scores[:, stop] * 0
    entropy = joint
    scores = scores.to(torch.float64)
    for step in range(picks.shape[1] + 1):
        take = step < lengths
        active = (step <= lengths) & (step < maximum)
        if step == picks.shape[1]:
            choice = torch.full_like(lengths, stop)
        else:
            choice = torch.where(take, picks[:, step], stop)
        can_stop = (~active | (step >= minimum)).unsqueeze(1)
        legal = torch.cat((available & active.unsqueeze(1), can_stop), dim=1)
        log_probs = scores.masked_fill(~legal, -torch.inf).log_softmax(dim=1)
        joint = joint + torch.where(active, log_probs.gather(1, choice[:, None]).squeeze(1), 0)
        entropy = entropy - (log_probs.exp() * log_probs.masked_fill(~legal, 0)).sum(1)
        selected = torch.arange(stop, device=scores.device)[None, :] == choice[:, None]
        available = available & ~selected
    return joint, entropy
