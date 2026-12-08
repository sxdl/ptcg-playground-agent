"""Sample hidden zones using only the root player's information."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import random

from .envs import cg_env  # exposes the vendored cg package
from cg import api


@dataclass
class Knowledge:
    own_active: int | None = None
    opponent_cards: dict[int, int] = field(default_factory=dict)
    opponent_hand: dict[int, int] = field(default_factory=dict)

    def observe(self, obs):
        current = obs["current"]
        opponent = 1 - current["yourIndex"]
        for card in visible_cards(current, opponent, include_hand=False):
            self.opponent_cards[card["serial"]] = card["id"]
        for event in obs.get("logs", ()):
            if event.get("playerIndex") != opponent:
                continue
            serial, card = event.get("serial"), event.get("cardId")
            kind = event["type"]
            if kind == api.LogType.MOVE_CARD_REVERSE and event.get("fromArea") == api.AreaType.HAND:
                self.opponent_hand.clear()
            if serial is not None and card and kind not in (api.LogType.DRAW, api.LogType.DRAW_REVERSE):
                self.opponent_cards[serial] = card
                if kind == api.LogType.MOVE_CARD and event.get("toArea") == api.AreaType.HAND:
                    self.opponent_hand[serial] = card
                elif kind in (api.LogType.MOVE_CARD, api.LogType.PLAY, api.LogType.EVOLVE, api.LogType.ATTACH):
                    self.opponent_hand.pop(serial, None)
        if len(self.opponent_hand) > current["players"][opponent]["handCount"]:
            self.opponent_hand.clear()

    def played(self, obs, action):
        select = obs["select"]
        if select["context"] == api.SelectContext.SETUP_ACTIVE_POKEMON and action:
            hand = obs["current"]["players"][obs["current"]["yourIndex"]]["hand"]
            option = select["option"][action[0]]
            self.own_active = option.get("cardId") or hand[option["index"]]["id"]


def visible_cards(current, seat, *, include_hand):
    player = current["players"][seat]
    cards = list(player["discard"]) + [card for card in player["prize"] if card]
    if include_hand:
        cards.extend(player.get("hand") or [])
    for pokemon in player["active"] + player["bench"]:
        if pokemon:
            cards.append(pokemon)
            for zone in ("energyCards", "tools", "preEvolution"):
                cards.extend(pokemon[zone])
    cards.extend(card for card in current["stadium"] if card["playerIndex"] == seat)
    return cards


class DeckBeliefs:
    def __init__(self, pool):
        frequencies = Counter(deck["archetype"] for deck in pool)
        self.decks = [(Counter(deck["cards"]), 1 / frequencies[deck["archetype"]]) for deck in pool]
        self.basics = frozenset(card.cardId for card in api.all_card_data()
                                if card.cardType == api.CardType.POKEMON and card.basic)

    def candidates(self, required):
        # Keep the matchup prior, conditioned on what has been revealed. For an
        # out-of-pool list, repair the nearest decks to agree with those reveals.
        best_gap = 61
        candidates, weights = [], []
        for cards, probability in self.decks:
            missing = required - cards
            gap = missing.total()
            if gap < best_gap:
                candidates, weights, best_gap = [], [], gap
            if gap == best_gap:
                candidates.append((cards, missing))
                weights.append(probability)
        return candidates, weights


def missing_prizes(player):
    return sum(card is None for card in player["prize"])


def prizes(player, shuffled):
    return [card["id"] if card else shuffled.pop() for card in player["prize"]]


class RootWorlds:
    def __init__(self, obs, own_deck, knowledge, beliefs):
        self.obs, self.beliefs = obs, beliefs
        current = obs["current"]
        seat = current["yourIndex"]
        self.me, self.opponent = current["players"][seat], current["players"][1 - seat]
        own_visible = Counter(card["id"] for card in visible_cards(current, seat, include_hand=True))
        if self.me["active"] == [None] and knowledge.own_active:
            own_visible[knowledge.own_active] += 1
        self.own = Counter(own_deck) - own_visible
        # The engine already knows the precise deck during a deck selection.
        deck = obs["select"].get("deck")
        self.known_deck = [card["id"] for card in deck] if deck is not None else None
        if self.known_deck is not None:
            self.own -= Counter(self.known_deck)
        else:
            # Cards currently being examined may be outside the deck/hand zones.
            surplus = self.own.total() - self.me["deckCount"] - missing_prizes(self.me)
            looking = [card["id"] for card in (current.get("looking") or ())
                       if card and card["playerIndex"] == seat]
            for card in looking[:max(0, surplus)]:
                if self.own[card]:
                    self.own[card] -= 1

        seen = dict(knowledge.opponent_cards)
        opponent_visible = visible_cards(current, 1 - seat, include_hand=False)
        seen.update((card["serial"], card["id"]) for card in opponent_visible)
        self.opponent_visible = Counter(card["id"] for card in opponent_visible)
        self.known_hand = list(knowledge.opponent_hand.values())
        self.required = Counter(seen.values()) | self.opponent_visible
        self.candidates, self.weights = beliefs.candidates(self.required)

    def sample(self, rng: random.Random):
        mine = list(self.own.elements())
        need = missing_prizes(self.me) + (self.me["deckCount"] if self.known_deck is None else 0)
        if len(mine) < need:
            return None
        rng.shuffle(mine)
        own_prizes = prizes(self.me, mine)
        own_deck = self.known_deck if self.known_deck is not None else mine[:self.me["deckCount"]]

        cards, missing = rng.choices(self.candidates, weights=self.weights)[0]
        available = cards + missing - self.opponent_visible
        if missing:
            # Replace unobserved cards with the missing revealed copies.
            # Preserve the evidenced copies even if they later left the board.
            removable = list((cards - self.required).elements())
            rng.shuffle(removable)
            for card in removable[:missing.total()]:
                available[card] -= 1
        known_hand = Counter(self.known_hand) & available
        available -= known_hand
        active = []
        if self.opponent["active"] == [None]:
            basics = [card for card in available.elements() if card in self.beliefs.basics]
            if not basics:
                return None
            active = [rng.choice(basics)]
            available[active[0]] -= 1
        remaining = list(available.elements())
        count = self.opponent["deckCount"]
        hand = self.opponent["handCount"] - known_hand.total()
        if len(remaining) < count + hand + missing_prizes(self.opponent):
            return None
        rng.shuffle(remaining)
        opponent_prizes = prizes(self.opponent, remaining)
        opponent_hand = list(known_hand.elements()) + remaining[count:count + hand]
        rng.shuffle(opponent_hand)
        return own_deck, own_prizes, remaining[:count], opponent_prizes, opponent_hand, active
