"""Balanced fixed-version league evaluation and empirical game analysis."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import numpy as np

from .stage1_eval import play
from .stage1_league import score


def evaluate_pair(candidate, opponent, decks, *, games, seed, max_decisions, deterministic=False,
                  replay_sink=None):
    if not decks or games < 8 or games % 8:
        raise ValueError("balanced league evaluation requires decks and a positive multiple of eight games")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(decks))
    rows = []
    for block in range(games // 8):
        index = block % len(decks)
        a = decks[order[index]]
        # Cycle through non-mirror offsets before revisiting a pairing.
        offset = 1 + (block // len(decks)) % max(1, len(decks) - 1)
        b = decks[order[(index + offset) % len(decks)]]
        action_seed = int(rng.integers(2**32))
        for left, right in ((a, b), (b, a)):
            for seat, first in ((0, 0), (0, 1), (1, 0), (1, 1)):
                row = play(candidate, opponent, left["cards"], right["cards"], seat=seat, first=first,
                           seed=action_seed, deterministic=deterministic, max_decisions=max_decisions,
                           replay_sink=replay_sink, per_seat_history=True)
                rows.append(dict(row, block=block, candidate_deck=left["id"], opponent_deck=right["id"]))
    return summarize_pair(rows)


def summarize_pair(rows):
    blocks = defaultdict(list)
    wins = draws = 0
    for row in rows:
        points = score(row["result"], row["candidate_seat"])
        if points is not None:
            blocks[row["block"]].append(points)
            wins += points == 1
            draws += points == 0.5
    n = sum(map(len, blocks.values()))
    stalls = sum(row["result"] == -2 for row in rows)
    result = dict(games=len(rows), valid_games=n, wins=wins, draws=draws, stalls=stalls,
                  other_invalid=len(rows) - n - stalls,
                  decisions=sum(row.get("decisions", 0) for row in rows),
                  points=wins + 0.5 * draws, win_rate=wins / n if n else None, win_rate_ci95=None,
                  score_rate=None, score_ci95=None, valid_blocks=len(blocks))
    if n:
        rate = result["points"] / n
        # Hoeffding on bounded block totals, allowing dependence within each block.
        radius = math.sqrt(math.log(40) * sum(len(group) ** 2 for group in blocks.values()) / (2 * n**2))
        win = result["win_rate"]
        result.update(score_rate=rate, score_ci95=[max(0, rate - radius), min(1, rate + radius)],
                      win_rate_ci95=[max(0, win - radius), min(1, win + radius)])
    return result


def empirical_nash(ids, matrix, iterations=20_000):
    """Symmetric zero-sum approximation from the observed score matrix."""
    if not ids or np.isnan(matrix).any():
        return None
    advantage = matrix - 0.5
    count = np.ones(len(ids))
    response = advantage @ count
    for _ in range(iterations):
        i = int(response.argmax())
        count[i] += 1
        response += advantage[:, i]
    distribution = count / count.sum()
    return dict(distribution=dict(zip(ids, distribution.tolist())),
                max_empirical_advantage=float((advantage @ distribution).max()),
                iterations=iterations, scope="empirical zero-sum game of measured policies")


def matrix_report(versions, payoff):
    ids = [version.id for version in versions]
    matrix = np.full((len(ids), len(ids)), np.nan)
    samples = np.zeros(matrix.shape, dtype=int)
    np.fill_diagonal(matrix, 0.5)
    for i, j in combinations(range(len(ids)), 2):
        row, reverse = payoff.lookup(payoff.static, ids[i], ids[j])
        # Identical weights and encoder settings are equivalent policies.
        if versions[i].digest == versions[j].digest:
            matrix[i, j] = matrix[j, i] = 0.5
        elif row:
            value = row.points / row.games
            matrix[i, j] = 1 - value if reverse else value
            matrix[j, i] = 1 - matrix[i, j]
        if row:
            samples[i, j] = samples[j, i] = row.games
    return dict(ids=ids, score_matrix=[[None if np.isnan(x) else float(x) for x in row] for row in matrix],
                sample_counts=samples.tolist(), nash=empirical_nash(ids, matrix))
