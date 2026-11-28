"""Game harness on top of the official cg engine (battle_start / battle_select / battle_finish).

The engine is NOT thread-safe within one process for concurrent battles
(single Battle pointer), so one CGGame == one in-flight game per process.
Batched/concurrent self-play comes later via multiprocessing.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from cg import game as cg  # noqa: E402

NO_RESULT = -1
STALL = -2  # our own stall-guard code (engine never returns this)


@dataclass
class StepResult:
    obs: dict[str, Any]
    done: bool
    winner: int  # 0/1/2(draw); NO_RESULT while running; STALL on guard
    current_player: int
    decisions: int


class CGGame:
    """One in-flight game. reset() -> obs; step(action) -> StepResult."""

    def __init__(self, deck0: list[int], deck1: list[int], max_decisions: int = 1000):
        self._decks = (list(deck0), list(deck1))
        self.max_decisions = max_decisions
        self._open = False
        self._decisions = 0

    # -- lifecycle --------------------------------------------------------
    def reset(self) -> dict[str, Any]:
        if self._open:
            self.close()
        obs, start = cg.battle_start(self._decks[0], self._decks[1])
        if obs is None:
            raise RuntimeError(
                f"engine rejected deck: player={start.errorPlayer} errorType={start.errorType}"
            )
        self._open = True
        self._decisions = 0
        return obs

    def close(self) -> None:
        if self._open:
            cg.battle_finish()
            self._open = False

    def __enter__(self) -> "CGGame":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- stepping ---------------------------------------------------------
    def step(self, action: list[int]) -> StepResult:
        obs = cg.battle_select([int(i) for i in action])
        self._decisions += 1
        cur = obs.get("current") or {}
        result = cur.get("result", NO_RESULT)
        done = obs.get("select") is None or result != NO_RESULT
        if not done and self._decisions >= self.max_decisions:
            # stall guard (champion's 1000-decision rule)
            done, result = True, STALL
        return StepResult(
            obs=obs,
            done=done,
            winner=result,
            current_player=cur.get("yourIndex", 0),
            decisions=self._decisions,
        )


def play_game(deck0: list[int], deck1: list[int], agent0, agent1, max_decisions: int = 1000):
    """Run one full game. Agents must expose act(obs_dict) -> list[int].

    Returns (winner, n_decisions, final_obs). winner: 0/1/2 draw/STALL(-2).
    """
    with CGGame(deck0, deck1, max_decisions=max_decisions) as game:
        obs = game.reset()
        while True:
            cur = obs.get("current") or {}
            if obs.get("select") is None or cur.get("result", NO_RESULT) != NO_RESULT:
                return cur.get("result", NO_RESULT), game._decisions, obs
            idx = cur.get("yourIndex", 0)
            agent = agent0 if idx == 0 else agent1
            res = game.step(agent.act(obs))
            obs = res.obs
            if res.done:
                return res.winner, res.decisions, res.obs
