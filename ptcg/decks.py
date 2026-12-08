"""Deck pool utilities: sample deck mirror + legal random decks (engine-validated)."""
from __future__ import annotations

import json
import hashlib
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from .cards import card_table, basics_pool

SAMPLE_DECK = Path(__file__).resolve().parents[1] / "decks" / "deck_sample.csv"
STAGE1_DECK_ADDITIONS = Path(__file__).resolve().parent / "data" / "stage1_deck_additions.json"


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


def load_stage1_deck_pool(extra_sources: list[Path] | tuple[Path, ...] = (), *,
                          snapshot: Path | None = None, include_metadata: bool = False) -> list[dict]:
    """Merge Stage 1 sources, or reuse the exact pool saved for an existing run."""
    if snapshot is not None and snapshot.exists():
        return json.loads(snapshot.read_text(encoding="utf-8"))

    sources = (STAGE1_DECK_ADDITIONS, *extra_sources)
    decks = list(load_deck_pool())
    for source in sources:
        data = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(data, list):
            decks.extend(data)
        elif "candidates" in data:
            for deck_id, row in data["candidates"].items():
                if any(key.startswith("full_meta_") for key in row):
                    family = row["family"]
                    if 345 in row["cards"]:
                        family = family.replace("Dwebble", "Crustle")
                    decks.append(dict(id=deck_id, archetype=family, cards=row["cards"]))
        else:
            decks.extend(data["decks"])

    merged = {}
    archetypes = {}
    for deck in decks:
        cards = deck["cards"]
        archetype = deck["archetype"].strip()
        if len(cards) != 60 or any(type(card) is not int or card <= 0 for card in cards) or not archetype:
            raise ValueError(f"invalid Stage 1 deck: {deck.get('id', archetype)}")
        key = tuple(sorted(cards))
        matches = max(int(deck.get("matches") or 0), merged.get(key, {}).get("matches", 0)) if include_metadata else 0
        if key in merged and merged[key]["archetype"] != "Unknown":
            if include_metadata:
                merged[key]["matches"] = matches
            continue
        archetype_key = tuple(sorted(part.strip().replace("’", "'").casefold()
                                     for part in archetype.split("/")))
        label = archetypes.setdefault(archetype_key, archetype)
        merged[key] = {"archetype": label, "cards": cards}
        if include_metadata:
            merged[key].update(id=stage1_deck_id(cards), matches=matches)

    pool = list(merged.values())
    if snapshot is not None:
        save_deck_snapshot(pool, snapshot)
    return pool


def save_deck_snapshot(pool, snapshot: Path):
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=snapshot.parent,
                                prefix=snapshot.name, suffix=".tmp", delete=False) as file:
            temporary_path = Path(file.name)
            json.dump(pool, file, ensure_ascii=False)
            file.write("\n")
        temporary_path.replace(snapshot)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def stage1_deck_id(cards):
    canonical = ",".join(map(str, sorted(cards))).encode("ascii")
    return hashlib.sha256(canonical).hexdigest()[:20]


def load_stage1_training_pool(deck_mode: str, extra_sources=(), *, snapshot: Path | None = None,
                              include_metadata: bool = False) -> list[dict]:
    """Resolve the same candidate pool for each Stage 1 trainer."""
    if deck_mode not in ("sample", "ladder") or (snapshot is not None and snapshot.exists()):
        return load_stage1_deck_pool(extra_sources, snapshot=snapshot, include_metadata=include_metadata)

    pool = ([dict(archetype="Sample", cards=load_sample_deck())]
            if deck_mode == "sample" else top_ladder_decks())
    if include_metadata:
        pool = [dict(deck, id=stage1_deck_id(deck["cards"]), matches=int(deck.get("matches") or 0)) for deck in pool]
    if snapshot is not None:
        save_deck_snapshot(pool, snapshot)
    return pool


def sample_pool_pair(pool: list[dict], rng: random.Random) -> tuple[list[int], list[int]]:
    """Independently draw a uniform archetype, then a uniform deck for each seat."""
    by_arch: dict[str, list[dict]] = defaultdict(list)
    for d in pool:
        by_arch[d["archetype"]].append(d)
    archetypes = sorted(by_arch)

    def pick():
        return rng.choice(by_arch[rng.choice(archetypes)])["cards"]

    return pick(), pick()


def sample_stage1_pair(pool: list[dict], rng: random.Random, deck_mode: str) -> tuple[list[int], list[int]]:
    if deck_mode == "sample":
        cards = pool[0]["cards"]
        return cards, cards
    if deck_mode == "random":
        return generate_random_deck(rng), generate_random_deck(rng)
    return sample_pool_pair(pool, rng)

def top_ladder_decks(n: int = 30, max_per_arch: int = 2) -> list[dict]:
    """Meta-relevant subset: top ladder decks by usage, capped per archetype."""
    pool = load_deck_pool()
    ladder = sorted([d for d in pool if d["source"] == "ladder"],
                    key=lambda d: -d.get("matches", 0))
    chosen, arch_cnt = [], {}
    for d in ladder:
        a = d["archetype"]
        if arch_cnt.get(a, 0) < max_per_arch:
            chosen.append(d); arch_cnt[a] = arch_cnt.get(a, 0) + 1
        if len(chosen) >= n:
            break
    return chosen
