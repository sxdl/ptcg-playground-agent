"""Tokenizer for the engine's seat-specific observation and visible event stream."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .cards import card_table

GLOBAL, PLAYER, POKEMON, CARD, ENERGY_UNIT, HISTORY, OPTION = range(7)
NONE, DECK, HAND, DISCARD, ACTIVE, BENCH, PRIZE, STADIUM, ENERGY, TOOL, EVOLUTION, SIDE, LOOKING, BUILD, EFFECT = range(15)
N_REGIONS = 32
F_GLOBAL, F_TOKEN, F_OPTION = 24, 16, 16
CONDITIONS = ("poisoned", "burned", "asleep", "paralyzed", "confused")
CARD_FIELDS = {
    4: ("cardId",), 5: ("cardId",), 6: ("cardId",), 7: ("cardId",),
    8: ("cardIdActive", "cardIdBench"), 9: ("cardIdBefore", "cardIdAfter"),
    11: ("cardId", "cardIdTarget"), 12: ("cardId", "cardIdTarget"), 13: ("cardId", "cardIdTarget"),
    14: ("cardId", "cardIdBefore", "cardIdAfter"),
    **{event: ("cardId",) for event in (10, 15, 16, 17, 18, 19, 20, 21)},
}
PUBLIC_AREAS = {DISCARD, ACTIVE, BENCH, STADIUM, ENERGY, TOOL, EVOLUTION}


def relative(owner, viewer):
    return 1 + int(owner != viewer) if owner in (0, 1) else 0


def number(row, field, default=0):
    value = row.get(field)
    return default if value is None else value


def cid(card):
    return int((card or {}).get("id") or 0)


@dataclass(frozen=True)
class Event:
    fields: tuple
    cards: tuple

    def merge(self, other):
        return Event(self.fields, tuple(tuple(a or b for a, b in zip(old, new))
                                        for old, new in zip(self.cards, other.cards)))


def project_log(log, viewer, turn):
    kind = log["type"]
    owner = log.get("playerIndex")
    source, destination = (number(log, "fromArea"), number(log, "toArea")) if kind in (6, 7) else (NONE, NONE)
    if kind in (4, 5):
        source, destination = DECK, HAND
    elif kind == 8:
        source, destination = ACTIVE, BENCH
    elif kind == 10:
        source = HAND
    elif kind in (11, 14):
        card = card_table().get(number(log, "cardId"), {})
        attachment = TOOL if card.get("stage") == "Pokémon Tool" else ENERGY
        destination = attachment
        if kind == 14:
            source = attachment
    elif kind in (12, 13):
        source, destination = ((HAND, EVOLUTION) if kind == 12 else (EVOLUTION, HAND))
    elif kind in (0, 15):
        source = DECK if kind == 0 else ACTIVE
    # Log is a union of event payloads. Read only fields defined for this
    # event, including the reverse variants that reveal no card identity.
    fields = (5 if kind == 4 else 7 if kind == 6 else kind, owner, source, destination,
              number(log, "value", 1) if kind == 16 else 1, number(log, "attackId") if kind == 15 else 0,
              log.get("hasBasicPokemon") if kind == 1 else None,
              log.get("putDamageCounter") if kind == 16 else None,
              log.get("isRecover") if 17 <= kind <= 21 else None,
              log.get("head") if kind == 22 else None,
              log.get("result") if kind == 23 else None, log.get("reason") if kind == 23 else None)
    ids = tuple(number(log, key) for key in CARD_FIELDS.get(kind, ()))
    public = kind not in (4, 5, 6, 7)
    if kind == 6:
        public = bool({source, destination} & PUBLIC_AREAS)
        # These slots can contain face-down Pokémon during setup.
        if turn == 0 and {source, destination} & {ACTIVE, BENCH}:
            public = False
    ids = (ids + (0, 0, 0))[:3] if kind not in (5, 7) else (0, 0, 0)
    return Event(fields, tuple(ids if public or (owner == viewer == seat) else (0, 0, 0)
                              for seat in (0, 1)))


class VisibleHistory:
    def __init__(self, recent_events=128):
        self.recent_events = recent_events
        self.turns = {}
        self.turn = 0
        self.offset = 0

    def observe(self, obs):
        state = obs["current"]
        turn, viewer = state["turn"], state["yourIndex"]
        logs = obs.get("logs") or []
        starts = sum(log["type"] == 2 for log in logs)
        event_turn = max(0, turn - starts) if starts else self.turn
        segments = []
        segment = []
        for log in logs:
            if log["type"] == 2:
                if segment:
                    segments.append((event_turn, segment))
                event_turn += 1
                segment = []
            segment.append(project_log(log, viewer, event_turn))
        if segment:
            segments.append((event_turn, segment))
        for event_turn, entries in segments:
            if event_turn < max(0, self.turn - 1):
                continue
            previous = self.turns.setdefault(event_turn, [])
            if previous and entries[0].fields[0] == 2:
                # The new viewer receives a replay anchored by TURN_START. Keep
                # identities previously visible to each seat for matching events.
                prefix = 0
                for old, new in zip(previous, entries):
                    if old.fields != new.fields:
                        break
                    previous[prefix] = old.merge(new)
                    prefix += 1
                previous.extend(entries[prefix:])
            elif previous and event_turn < self.turn:
                # An already closed turn can appear as a tail before the first
                # TURN_START in a replay. Recover any newly visible fields.
                overlap = 0
                for size in range(min(len(previous), len(entries)), 0, -1):
                    if all(old.fields == new.fields for old, new in zip(previous[-size:], entries[:size])):
                        overlap = size
                        break
                for i in range(overlap):
                    previous[i - overlap] = previous[i - overlap].merge(entries[i])
                previous.extend(entries[overlap:])
            else:
                previous.extend(entries)
        self.turn = turn
        # Retain one extra complete turn for a possible replay from the engine.
        remaining = sum(map(len, self.turns.values()))
        for key in sorted(self.turns):
            size = len(self.turns[key])
            if key >= turn - 1 or remaining - size < self.recent_events:
                break
            self.offset += size
            remaining -= size
            del self.turns[key]

    def events(self, viewer):
        entries = [(turn, event.fields, event.cards[viewer])
                   for turn in sorted(self.turns) for event in self.turns[turn]]
        current_length = len(self.turns.get(self.turn, ()))
        start = max(0, len(entries) - max(current_length, self.recent_events))
        return ((turn, self.offset + i + 1, len(entries) - i, fields, cards)
                for i, (turn, fields, cards) in enumerate(entries) if i >= start)


def _arrays(rows, width, prefix):
    return {prefix + "_feat": np.asarray([row[0] for row in rows], dtype=np.float32).reshape(-1, width),
            prefix + "_cards": np.asarray([row[1] for row in rows], dtype=np.int32).reshape(-1, 3),
            prefix + "_meta": np.asarray([row[2] for row in rows], dtype=np.int32).reshape(-1, 5)}


def encode_decision(obs, deck, history):
    cur, sel = obs["current"], obs["select"]
    viewer = cur["yourIndex"]
    players = cur["players"]
    global_features = [number(cur, "turn") / 40, number(cur, "turnActionCount") / 20,
                       relative(cur.get("firstPlayer"), viewer), number(cur, "round"), number(cur, "draw"),
                       *(float(bool(cur.get(key))) for key in ("supporterPlayed", "stadiumPlayed", "energyAttached", "retreated")),
                       number(sel, "type") / 16, number(sel, "context") / 64,
                       number(sel, "minCount") / 10, number(sel, "maxCount") / 10,
                       number(sel, "remainEnergyCost") / 10, number(sel, "remainDamageCounter") / 10,
                       len(sel["option"]) / 64, relative(cur.get("result"), viewer), number(cur, "result") == 2,
                       len(cur.get("looking") or ()) / 60, len(sel.get("deck") or ()) / 60]
    tokens = []

    def add(kind, region=NONE, side=0, *, features=(), cards=(), target=NONE, position=0):
        tokens.append(((*features, *(0,) * (F_TOKEN - len(features))),
                       (*cards, *(0,) * (3 - len(cards))), (kind, region, target, side, position)))

    add(GLOBAL)
    for seat in (viewer, 1 - viewer):
        player = players[seat]
        side = relative(seat, viewer)
        add(PLAYER, SIDE, side, features=(len(player.get("prize") or ()) / 6,
                                        number(player, "deckCount") / 60, number(player, "handCount") / 60,
                                        number(player, "benchMax") / 8, number(player, "win"),
                                        *(float(bool(player.get(key))) for key in CONDITIONS)))
        for area, zone in ((ACTIVE, "active"), (BENCH, "bench")):
            for slot, pokemon in enumerate(player.get(zone) or ()):
                if pokemon is None:
                    add(POKEMON, area, side, features=(slot / 8,))
                    continue
                add(POKEMON, area, side, cards=(cid(pokemon),),
                    features=(slot / 8, number(pokemon, "hp") / 320, number(pokemon, "maxHp") / 320,
                              float(bool(pokemon.get("appearThisTurn"))), relative(pokemon.get("playerIndex"), viewer)))
                for slot_index, energy in enumerate(pokemon.get("energies") or ()):
                    add(ENERGY_UNIT, ENERGY, side, target=area, features=(slot / 8, slot_index / 60, energy / 16))
                for region, field in ((ENERGY, "energyCards"), (TOOL, "tools"), (EVOLUTION, "preEvolution")):
                    for index, card in enumerate(pokemon.get(field) or ()):
                        add(CARD, region, side, target=area, cards=(cid(card),),
                            features=(slot / 8, index / 60, relative((card or {}).get("playerIndex"), viewer)))
        counts = Counter(cid(card) for card in player.get("discard") or ())
        for card_id, count in sorted(counts.items()):
            add(CARD, DISCARD, side, features=(count / 60,), cards=(card_id,))
        for index, card in enumerate(player.get("prize") or ()):
            if card is not None:
                add(CARD, PRIZE, side, features=(index / 6,), cards=(cid(card),))
    for index, card in enumerate(players[viewer].get("hand") or ()):
        add(CARD, HAND, 1, features=(index / 60,), cards=(cid(card),))
    for card_id, count in sorted(Counter(deck).items()):
        add(CARD, BUILD, 1, features=(count / 60,), cards=(card_id,))
    for card_id, count in sorted(Counter(cid(card) for card in sel.get("deck") or () if card is not None).items()):
        add(CARD, DECK, 1, features=(count / 60,), cards=(card_id,))
    for index, card in enumerate(cur.get("looking") or ()):
        add(CARD, LOOKING, 1, features=(index / 60,), cards=(cid(card),))
    for card in cur.get("stadium") or ():
        add(CARD, STADIUM, relative(card.get("playerIndex"), viewer), cards=(cid(card),))
    for index, key in enumerate(("contextCard", "effect")):
        card = sel.get(key)
        if card is not None:
            add(CARD, EFFECT, relative(card.get("playerIndex"), viewer), features=(index,), cards=(cid(card),))
    for turn, order, recency, fields, cards in history.events(viewer):
        kind, seat, source, destination, quantity, attack, basic, counter, recover, head, result, reason = fields
        add(HISTORY, source, relative(seat, viewer), target=destination, position=recency, cards=cards,
            features=(kind / 32, turn / 40, order / 1000, quantity / 100, attack / 2048,
                      *(float(flag) if flag is not None else -1 for flag in (basic, counter, recover, head)),
                      relative(result, viewer), result == 2, (reason or 0) / 8, turn == cur["turn"]))

    options = [_option(option, cur, sel, viewer) for option in sel["option"]]
    return {"global": np.pad(np.asarray(global_features, dtype=np.float32), (0, F_GLOBAL - len(global_features))),
            **_arrays(tokens, F_TOKEN, "token"), **_arrays(options, F_OPTION, "opt"),
            "n_opt": len(options), "min_count": sel["minCount"], "max_count": sel["maxCount"]}


def _at(zone, index):
    return zone[index] if zone is not None and 0 <= index < len(zone) else None


def _option(option, cur, select, viewer):
    kind = option["type"]
    area = number(option, "area", HAND if kind == 7 else ACTIVE if kind in (12, 13) else 0)
    target = number(option, "inPlayArea")
    index = number(option, "index", -1)
    target_index = number(option, "inPlayIndex", 0)
    seat = number(option, "playerIndex", viewer)
    player = cur["players"][seat]
    zones = {ACTIVE: player.get("active"), BENCH: player.get("bench"), STADIUM: cur.get("stadium"),
             DISCARD: player.get("discard"), PRIZE: player.get("prize")}
    if seat == viewer:
        zones.update({HAND: player.get("hand"), LOOKING: cur.get("looking"), DECK: select.get("deck")})
    source_card = _at(zones.get(area), max(index, 0) if kind in (12, 13) else index)
    target_card = _at(zones.get(target), target_index)
    host = target_card or source_card or {}
    tool_index, energy_index = number(option, "toolIndex", -1), number(option, "energyIndex", -1)
    attached = _at(host.get("tools"), tool_index) or _at(host.get("energyCards"), energy_index)
    hidden = ((area in (HAND, DECK, LOOKING) and seat != viewer)
              or (area in (DECK, LOOKING, PRIZE) and source_card is None))
    card_id = (cid(attached) or cid(source_card) or (number(option, "cardId") if kind == 15 else 0)) if not hidden else 0
    feats = (kind / 32, number(option, "number") / 60, index / 60 if area != DECK and not hidden else 0,
             number(option, "count") / 60, target_index / 8, number(option, "attackId") / 2048,
             number(option, "specialConditionType", -1) / 8, tool_index / 60, energy_index / 60,
             number(select, "maxCount") / 10, number(select, "minCount") / 10,
             number(host, "hp") / 320, number(host, "maxHp") / 320, 0, 0, 0)
    return feats, (card_id, cid(target_card), cid(source_card) if attached else 0), (OPTION, area, target, relative(seat, viewer), 0)
