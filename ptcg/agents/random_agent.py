from __future__ import annotations
import random
from typing import Any

from .base import Agent


class RandomAgent(Agent):
    """Uniformly samples a legal action: picks maxCount distinct option indices.

    maxCount <= len(option) is guaranteed by the engine, so this is always legal.
    """

    def __init__(self, seed: int | None = None, name: str = "random"):
        self.rng = random.Random(seed)
        self.name = name

    def act(self, obs: dict[str, Any]) -> list[int]:
        sel = obs["select"]
        n = len(sel["option"])
        k = min(int(sel["maxCount"]), n)
        return self.rng.sample(range(n), k)
