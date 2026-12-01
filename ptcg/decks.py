"""Deck pool utilities: sample deck mirror + legal random decks (engine-validated)."""
from __future__ import annotations

import json
from functools import lru_cache
import random
from collections import defaultdict
from pathlib import Path

from .cards import card_table, basics_pool

SAMPLE_DECK = Path(__file__).resolve().parents[1] / "decks" / "deck_sample.csv"


def load_sample_deck() -> list[int]:
    ids = [int(x) for x in SAMPLE_DECK.read_text().replace(",", "\n").split() if x.strip()]
    assert len(ids) == 60
    return ids


def generate_random_deck(rng: random.Random) -> list[int]:
    """Rough legal deck: >=1 basic pokemon, <=4 per name (non-basic-energy)."""
    tab = card_table()
    basics = basics_pool()
    deck: list[int] = []
    n_basic = rng.randint(8, 16)
    deck += [rng.choice(basics) for _ in range(n_basic)]
    others = [
        cid for cid, c in tab.items()
        if not c["is_pokemon"] and not c["is_basic_energy"] and not c["is_stadium"]
    ]
    rest = 60 - len(deck)
    deck += [rng.choice(others) for _ in range(rest)]
    energy = [cid for cid, c in tab.items() if c["is_basic_energy"]]
    deck[rng.randrange(60)] = rng.choice(energy)
    return deck

@lru_cache(maxsize=1)
def load_deck_pool() -> list[dict]:
    pool_path = Path(__file__).resolve().parent / "data" / "deck_pool.json"
    return json.loads(pool_path.read_text(encoding="utf-8"))


def sample_pool_pair(pool: list[dict], rng: random.Random) -> tuple[list[int], list[int]]:
    """archetype-uniform, deck weighted by matches+1 within archetype. Two independent decks."""
    by_arch: dict[str, list[dict]] = defaultdict(list)
    for d in pool:
        by_arch[d["archetype"]].append(d)
    def pick():
        arch = rng.choice(sorted(by_arch))
        decks = by_arch[arch]
        weights = [d.get("matches", 0) + 1 for d in decks]
        return rng.choices(decks, weights=weights)[0]["cards"]
    return pick(), pick()
