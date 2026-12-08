"""Independent learner and opponent deck distributions."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .decks import generate_random_deck, stage1_deck_id


@dataclass(frozen=True)
class SamplingConfig:
    learner_sampling: str = "uniform"
    opponent_sampling: str = "uniform"
    entropy_warmup: int = 100
    entropy_alpha: float = 0.5
    entropy_beta: float = 1.0
    entropy_eps: float = 0.01
    entropy_ema_decay: float = 0.9
    entropy_min_decisions: int = 32


class DeckSampler:
    def __init__(self, pool, config, random_decks=False, ema=None, entropy_counts=None):
        self.config, self.random_decks = config, random_decks
        self.pool = [dict(deck, id=stage1_deck_id(deck["cards"])) for deck in pool]
        if not self.pool or len({deck["id"] for deck in self.pool}) != len(self.pool):
            raise ValueError("the Stage One sampling pool must contain unique deck builds")
        self.ema = {} if ema is None else dict(ema)
        self.entropy_counts = Counter(entropy_counts or {})
        self.opponent = self._fixed(config.opponent_sampling)
        self.learner = self._fixed(config.learner_sampling)

    def _fixed(self, mode):
        if mode == "archetype":
            groups = Counter(deck["archetype"] for deck in self.pool)
            weights = [1 / groups[deck["archetype"]] for deck in self.pool]
        elif mode == "matches":
            weights = [max(1, deck.get("matches", 0)) for deck in self.pool]
        else:
            weights = np.ones(len(self.pool))
        weights = np.asarray(weights, dtype=np.float64)
        return weights / weights.sum()

    def prepare(self, iteration):
        config = self.config
        if config.learner_sampling == "entropy" and iteration > config.entropy_warmup:
            measured = {key: self.ema[key] for deck in self.pool if
                        (key := deck["id"]) in self.ema and self.entropy_counts[key] >= config.entropy_min_decisions}
            prior = sum(measured.values()) / len(measured) if measured else 1.0
            values = np.asarray([measured.get(deck["id"], prior) for deck in self.pool])
            logits = np.log(values + config.entropy_eps)
            weights = np.exp(config.entropy_beta * (logits - logits.max()))
            self.learner = (1 - config.entropy_alpha) / len(values) + config.entropy_alpha * weights / weights.sum()
        self.learner_cdf = self.learner.cumsum().tolist()
        self.opponent_cdf = self.opponent.cumsum().tolist()

    def draw(self, rng, learner):
        if self.random_decks:
            cards = generate_random_deck(rng)
            return dict(id=stage1_deck_id(cards), cards=cards)
        weights = self.learner_cdf if learner else self.opponent_cdf
        return rng.choices(self.pool, cum_weights=weights, k=1)[0]

    def probabilities(self):
        if self.random_decks:
            return {}
        return {deck["id"]: (float(learner), float(opponent))
                for deck, learner, opponent in zip(self.pool, self.learner, self.opponent)}

    def update(self, entropy):
        decay = self.config.entropy_ema_decay
        for deck, (total, steps, decisions) in entropy.items():
            if steps:
                observed = total / steps
                self.ema[deck] = min(1.0, max(0.0, float(decay * self.ema.get(deck, observed) + (1 - decay) * observed)))
                self.entropy_counts[deck] += decisions
