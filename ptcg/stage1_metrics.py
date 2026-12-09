"""Decision-weighted training metrics and per-deck rollout accounting."""
from collections import Counter, defaultdict

import numpy as np


class TokenProfile:
    def __init__(self):
        self.lengths = Counter()
        self.valid = self.allocated = 0

    def observe(self, samples):
        states = [len(sample["token_feat"]) for sample in samples]
        menus = [int(sample["n_opt"]) for sample in samples]
        self.lengths.update(state + menu for state, menu in zip(states, menus))
        self.valid += sum(states) + sum(menus)
        self.allocated += len(samples) * (max(states) + max(menus))

    def merge(self, other):
        self.lengths.update(other.lengths)
        self.valid += other.valid
        self.allocated += other.allocated

    def summary(self):
        if not self.allocated:
            return {}
        lengths = np.array(sorted(self.lengths))
        ends = np.cumsum([self.lengths[length] for length in lengths])
        percentiles = {f"p{q}": int(lengths[np.searchsorted(ends, q / 100 * ends[-1])]) for q in (50, 95, 99)}
        return dict(token_length=dict(**percentiles, max=int(lengths[-1])), valid_tokens=self.valid,
                    allocated_tokens=self.allocated, padding_ratio=1 - self.valid / self.allocated)


def sampling_summary(probabilities):
    if not probabilities:
        return None
    quantiles = [0, 0.5, 0.95, 0.99, 1]
    values = np.quantile(list(probabilities.values()), quantiles, axis=0)
    keys = ("min", "p50", "p95", "p99", "max")
    return {role: dict(zip(keys, values[:, i].tolist())) for i, role in enumerate(("learner", "opponent"))}


def training_metrics(samples, finishes, probabilities, per_deck, active_entropy):
    decisions = Counter()
    entropy = defaultdict(lambda: [0.0, 0, 0])
    decision_entropy = defaultdict(float)
    game_entropy = defaultdict(list)
    all_game_entropy = []
    games = defaultdict(list)
    matchups = defaultdict(lambda: [0, 0])
    for sample in samples:
        deck = sample["deck_id"]
        decisions[deck] += 1
        steps = sample["entropy_steps"]
        if steps:
            total = sample["normalized_entropy_sum"]
            entropy[deck][0] += total
            entropy[deck][1] += steps
            entropy[deck][2] += 1
            mean = total / steps
            decision_entropy[deck] += mean
            deck_totals = active_entropy.setdefault(sample["gid"], {})
            accum = deck_totals.setdefault(deck, [0.0, 0])
            accum[0] += mean
            accum[1] += 1
    for finish in finishes:
        for deck in set(finish["learner_decks"]):
            games[deck].append(finish)
        ended_entropy = active_entropy.pop(finish["gid"], {})
        if finish["terminated"]:
            if ended_entropy:
                all_game_entropy.append(sum(total for total, _ in ended_entropy.values()) /
                                        sum(count for _, count in ended_entropy.values()))
                for deck, (total, count) in ended_entropy.items():
                    game_entropy[deck].append(total / count)
            seats = (finish["learner"],) if finish["historical_opponent"] else (0, 1)
            for seat in seats:
                deck, opponent = finish["deck_ids"][seat], finish["deck_ids"][1 - seat]
                tally = matchups[(deck, opponent)]
                tally[0] += int(finish["result"] == seat)
                tally[1] += 1
    result = {}
    for deck in sorted(probabilities.keys() | decisions.keys() | games.keys()):
        total, steps, eligible = entropy.get(deck, (0, 0, 0))
        finished = games.get(deck, ())
        entropy_games = game_entropy.get(deck, ())
        learner, opponent = probabilities.get(deck, (None, None))
        ppo = dict.fromkeys(("value_loss", "explained_variance", "approximate_kl", "clip_fraction", "gradient_norm"))
        result[deck] = dict(ppo | per_deck.get(deck, {}), training_games=len(finished),
                            completed_games=sum(f["terminated"] for f in finished),
                            training_decisions=decisions[deck], normalized_policy_entropy=total / steps if steps else None,
                            normalized_entropy_per_decision=decision_entropy[deck] / eligible if eligible else None,
                            normalized_entropy_per_game=sum(entropy_games) / len(entropy_games) if entropy_games else None,
                            entropy_steps=steps, entropy_decisions=eligible, entropy_games=len(entropy_games),
                            sampling_probability=learner, opponent_sampling_probability=opponent,
                            average_game_length=sum(f["decisions"] for f in finished) / len(finished) if finished else None,
                            stall_rate=sum(f["reason"] == "decision_limit" for f in finished) / len(finished) if finished else None)
    total = sum(entry[0] for entry in entropy.values())
    steps = sum(entry[1] for entry in entropy.values())
    eligible = sum(entry[2] for entry in entropy.values())
    summary = dict(normalized_policy_entropy=total / steps if steps else None,
                   normalized_entropy_per_decision=sum(decision_entropy.values()) / eligible if eligible else None,
                   normalized_entropy_per_game=sum(all_game_entropy) / len(all_game_entropy) if all_game_entropy else None,
                   entropy_steps=steps, entropy_decisions=eligible, entropy_games=len(all_game_entropy))
    rates = [dict(deck_id=deck, opponent_deck_id=opponent, games=games, win_rate=wins / games)
             for (deck, opponent), (wins, games) in sorted(matchups.items())]
    return result, entropy, summary, rates
