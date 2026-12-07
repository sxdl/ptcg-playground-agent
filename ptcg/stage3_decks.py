"""Legal deck proposals for the Stage 3 search."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict


def deck_key(cards):
    return hashlib.sha256(",".join(map(str, sorted(cards))).encode("ascii")).hexdigest()[:20]


class DeckProposals:
    def __init__(self, ladder, rng):
        from ptcg.envs.cg_env import CGGame
        from cg.api import CardType, all_card_data

        self.game = CGGame
        self.rng = rng
        self.cards = {card.cardId: card for card in all_card_data()}
        self.pokemon = CardType.POKEMON
        self.basic_energy = CardType.BASIC_ENERGY
        self.parent = {card.name: card.evolvesFrom for card in self.cards.values() if card.evolvesFrom}
        self.ladder = [d["cards"] for d in ladder if len(d["cards"]) == 60
                       and all(cid in self.cards for cid in d["cards"])]
        self.usage = Counter()
        for deck in self.ladder:
            self.usage.update(self.lines(deck).keys())
        fields = defaultdict(Counter)
        for deck in self.ladder:
            for cid in set(deck):
                card = self.cards[cid]
                if self._trainer(cid):
                    fields[card.cardType][cid] += 1
        self.trainers = {role: tuple(counts.most_common()) for role, counts in fields.items()}

    def _trainer(self, cid):
        return self.cards[cid].cardType in (1, 2, 3, 4)

    def lines(self, deck):
        lines = defaultdict(list)
        for cid in deck:
            card = self.cards[cid]
            if card.cardType != self.pokemon:
                continue
            root = card.name
            visited = {root}
            while root in self.parent and self.parent[root] not in visited:
                root = self.parent[root]
                visited.add(root)
            lines[root].append(cid)
        return lines

    def family(self, deck):
        lines = self.lines(deck)
        roots = sorted(lines, key=lambda root: (
            -len(lines[root]), self.usage[root], root,
        ))
        return " / ".join(sorted(roots[:2]))

    def validate(self, deck):
        if len(deck) != 60 or any(cid not in self.cards for cid in deck):
            return False
        cards = [self.cards[cid] for cid in deck]
        if not any(card.basic and card.cardType == self.pokemon for card in cards):
            return False
        if sum(card.aceSpec for card in cards) > 1:
            return False
        if max(Counter(card.name for card in cards if card.cardType != self.basic_energy).values()) > 4:
            return False
        try:
            with self.game(deck, self.ladder[0]) as game:
                game.reset()
        except (RuntimeError, ValueError):
            return False
        return True

    def local(self, parent):
        candidate = list(parent)
        slots = [i for i, cid in enumerate(candidate) if self._trainer(cid)]
        for i in self.rng.sample(slots, min(len(slots), self.rng.randint(1, 3))):
            cid = candidate[i]
            role = self.cards[cid].cardType
            alternatives = [(other, count) for other, count in self.trainers[role] if other != cid]
            if alternatives:
                cards, usage = zip(*alternatives)
                candidate[i] = self.rng.choices(cards, weights=[n ** 0.5 for n in usage])[0]
        return candidate

    def cross(self, parent, donor):
        base_lines = self.lines(parent)
        incoming = [line for root, line in self.lines(donor).items()
                    if root not in base_lines and any(self.cards[cid].basic for cid in line)]
        if not incoming:
            return []
        discarded = self.rng.choice(list(base_lines.values()))
        replacement = self.rng.choice(incoming)
        candidate = list((Counter(parent) - Counter(discarded)).elements()) + replacement

        # Where relevant, transfer a few basic Energies from the donor too.
        donor_energy = sorted({cid for cid in donor if self.cards[cid].cardType == self.basic_energy})
        donor_types = {self.cards[cid].energyType for cid in replacement}
        compatible = [cid for cid in donor_energy if self.cards[cid].energyType in donor_types]
        old = [i for i, cid in enumerate(candidate)
               if self.cards[cid].cardType == self.basic_energy and cid not in compatible]
        if compatible and not any(cid in compatible for cid in candidate):
            for index in self.rng.sample(old, min(3, len(old))):
                candidate[index] = self.rng.choice(compatible)

        slots = [i for i, cid in enumerate(candidate) if self._trainer(cid)]
        if len(candidate) > 60:
            count = len(candidate) - 60
            if count > len(slots):
                return []
            trim = set(self.rng.sample(slots, count))
            candidate = [cid for i, cid in enumerate(candidate) if i not in trim]
        elif len(candidate) < 60:
            additions = [cid for cid in donor + parent if self._trainer(cid)]
            if not additions:
                return []
            candidate.extend(self.rng.choices(additions, k=60 - len(candidate)))
        return candidate
