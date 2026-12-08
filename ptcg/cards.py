"""Card table: id -> index mapping + static features (from vendored official CSV)."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

CSV_PATH = Path(__file__).resolve().parent / "data" / "card_table.csv"

NUM_CARDS = 1600          # embedding size (ids start at 1; 0 reserved for padding)
PAD_IDX = 0


@lru_cache(maxsize=1)
def card_table() -> dict[int, dict]:
    """card_id -> {idx, name, category, stage, hp, is_pokemon, is_basic_pokemon,
                  is_basic_energy, is_special_energy, is_trainer, is_stadium}"""
    out: dict[int, dict] = {}
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = int(row["Card ID"])
            if cid in out:
                continue  # one row per move; keep first
            stage = (row.get("Stage (Pokémon)/Type (Energy and Trainer)") or "").strip()
            cat = (row.get("Category") or "").strip()
            try:
                hp = float(row.get("HP") or 0)
            except ValueError:
                hp = 0.0
            out[cid] = dict(
                idx=cid,  # id == index (ids are dense 1..N)
                name=row.get("Card Name", ""),
                category=cat,
                stage=stage,
                hp=hp,
                is_pokemon=("Pokémon" in stage),
                is_basic_pokemon=(stage == "Basic Pokémon"),
                is_basic_energy=(stage == "Basic Energy"),
                is_special_energy=(stage == "Special Energy"),
                is_trainer=stage in ("Item", "Pokémon Tool", "Supporter", "Stadium"),
                is_stadium=(stage == "Stadium"),
            )
    return out


@lru_cache(maxsize=1)
def basics_pool() -> list[int]:
    return [cid for cid, c in card_table().items() if c["is_basic_pokemon"]]


@lru_cache(maxsize=1)
def stage1_pool() -> dict[int, list[int]]:
    """pre-evolution name requirement is by name; we approximate: stage1 needs any basic.
    The engine itself validates legality, so this pool only needs to be *plausible*."""
    return {}
