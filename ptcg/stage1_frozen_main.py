"""League training variant with a single, unchanging opponent."""
from .stage1_league import budget_choice
from .stage1_league_train import LeagueTrainer, MatchWindow


class FrozenMainWindow(MatchWindow):
    def choose(self, rng):
        self.choices["frozen_main", self.latest.id] += 1
        return self.latest.id


class FrozenMainTrainer(LeagueTrainer):
    def initialize(self, initial):
        super().initialize(initial)
        self.main.updates = initial[self.main.id]["iter"]
        self.published[self.main.id] = self.snapshot(self.main, "published")

    def select_learner(self):
        shares = {learner.id: 1 / len(self.active) for learner in self.active}
        return budget_choice(self.active, shares, self.config.interactions_per_update)

    def match_window(self, learner):
        return FrozenMainWindow(self, learner)

    def advance(self, learner):
        # Keep each Exploiter on a single uninterrupted learning curve.
        pass
