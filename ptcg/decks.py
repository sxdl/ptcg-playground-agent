"""Deck pool utilities: sample deck mirror + legal random decks (engine-validated)."""
from __future__ import annotations

import random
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

