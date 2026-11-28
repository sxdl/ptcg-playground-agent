from __future__ import annotations
from typing import Any


class Agent:
    """Interface: act(obs_dict) -> list[int] (option indices, len in [minCount, maxCount])."""

    name = "agent"

    def act(self, obs: dict[str, Any]) -> list[int]:
        raise NotImplementedError
