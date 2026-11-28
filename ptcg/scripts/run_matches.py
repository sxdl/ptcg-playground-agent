"""Run N games between two agents and print stats.

Usage:
  python -m ptcg.scripts.run_matches --games 50 --seed 0
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from ptcg.agents import RandomAgent
from ptcg.envs import play_game

DEFAULT_DECK = Path(__file__).resolve().parents[2] / "decks" / "deck_sample.csv"


def load_deck(path: str | Path) -> list[int]:
    text = Path(path).read_text()
    ids = [int(x) for x in text.replace(",", "\n").split() if x.strip()]
    if len(ids) != 60:
        raise ValueError(f"deck must have 60 card ids, got {len(ids)} from {path}")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deck0", type=str, default=str(DEFAULT_DECK))
    ap.add_argument("--deck1", type=str, default=str(DEFAULT_DECK))
    ap.add_argument("--max-decisions", type=int, default=1000)
    args = ap.parse_args()

    d0, d1 = load_deck(args.deck0), load_deck(args.deck1)
    a0 = RandomAgent(seed=args.seed, name="random_p0")
    a1 = RandomAgent(seed=args.seed + 1, name="random_p1")

    wins = {0: 0, 1: 0, 2: 0, -2: 0}
    t0 = time.perf_counter()
    decisions_total = 0
    for i in range(args.games):
        w, dec, _ = play_game(d0, d1, a0, a1, max_decisions=args.max_decisions)
        wins[w] = wins.get(w, 0) + 1
        decisions_total += dec
    dt = time.perf_counter() - t0

    n = args.games
    print(f"games={n} time={dt:.1f}s  ({n / dt:.1f} games/s)")
    print(f"p0 wins : {wins[0]} ({100 * wins[0] / n:.1f}%)")
    print(f"p1 wins : {wins[1]} ({100 * wins[1] / n:.1f}%)")
    print(f"draws   : {wins[2]} ({100 * wins[2] / n:.1f}%)")
    print(f"stalls  : {wins[-2]} ({100 * wins[-2] / n:.1f}%)")
    print(f"avg decisions/game: {decisions_total / n:.1f}")


if __name__ == "__main__":
    main()

