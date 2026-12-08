"""Decision-weighted training metrics and per-deck rollout accounting."""
from collections import Counter, defaultdict


def training_metrics(samples, finishes, probabilities, per_deck):
    decisions = Counter()
    entropy = defaultdict(lambda: [0.0, 0])
    games = defaultdict(list)
    matchups = defaultdict(lambda: [0, 0])
    for sample in samples:
        deck = sample["deck_id"]
        decisions[deck] += 1
        entropy[deck][0] += sample["normalized_entropy_sum"]
        entropy[deck][1] += sample["entropy_steps"]
    for finish in finishes:
        for deck in set(finish["learner_decks"]):
            games[deck].append(finish)
        if finish["terminated"]:
            seats = (finish["learner"],) if finish["historical_opponent"] else (0, 1)
            for seat in seats:
                deck, opponent = finish["deck_ids"][seat], finish["deck_ids"][1 - seat]
                tally = matchups[(deck, opponent)]
                tally[0] += int(finish["result"] == seat)
                tally[1] += 1
    result = {}
    for deck in sorted(probabilities.keys() | decisions.keys() | games.keys()):
        total, steps = entropy.get(deck, (0, 0))
        finished = games.get(deck, ())
        learner, opponent = probabilities.get(deck, (None, None))
        ppo = dict.fromkeys(("value_loss", "explained_variance", "approximate_kl", "clip_fraction", "gradient_norm"))
        result[deck] = dict(ppo | per_deck.get(deck, {}), training_games=len(finished),
                            training_decisions=decisions[deck], normalized_policy_entropy=total / steps if steps else None,
                            entropy_steps=steps, sampling_probability=learner, opponent_sampling_probability=opponent,
                            average_game_length=sum(f["decisions"] for f in finished) / len(finished) if finished else None,
                            stall_rate=sum(f["reason"] == "decision_limit" for f in finished) / len(finished) if finished else None)
    total = sum(entry[0] for entry in entropy.values())
    steps = sum(entry[1] for entry in entropy.values())
    rates = [dict(deck_id=deck, opponent_deck_id=opponent, games=games, win_rate=wins / games)
             for (deck, opponent), (wins, games) in sorted(matchups.items())]
    return result, entropy, total / steps if steps else None, rates
