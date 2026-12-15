"""Configuration for the single-device Stage One league."""
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from .ppo import PPOConfig
from .stage1_league import LEAGUE_EXPLOITER, MAIN, MAIN_EXPLOITER
from .stage1_model import ModelConfig
from .stage1_sampling import SamplingConfig


@dataclass(frozen=True)
class LearnerConfig:
    id: str
    role: str
    share: float
    checkpoint: str | None = None
    reset: str = "fixed_initial"
    reset_probability: float | None = None
    hybrid: dict = field(default_factory=lambda: {"fixed_initial": 0.5, "recent_main": 0.5})


DEFAULT_LEARNERS = (
    LearnerConfig("main", MAIN, 0.4),
    LearnerConfig("main_exploiter", MAIN_EXPLOITER, 0.3),
    LearnerConfig("league_exploiter_a", LEAGUE_EXPLOITER, 0.15),
    LearnerConfig("league_exploiter_b", LEAGUE_EXPLOITER, 0.15),
)
RESET_MODES = {"fixed_initial", "recent_main", "historical", "random"}


@dataclass(frozen=True)
class LeagueConfig:
    learners: tuple = DEFAULT_LEARNERS
    model: ModelConfig | None = None
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    historical: tuple = ()
    held_out: tuple = ()
    round_robin: str | None = None
    test_decks: str | None = None
    deck_sources: tuple = ()
    excluded_families: tuple = ()
    deck_mode: str = "pool"
    history_events: int | None = None
    seed: int = 0
    eval_seed: int = 20261211
    workers: int = 16
    torch_threads: int = 2
    interactions_per_update: int = 16384
    max_decisions: int = 1000
    epochs: int = 2
    minibatch: int = 2048
    lr: float = 1e-4
    weight_decay: float = 1e-4
    cache_size: int = 4
    main_self_play: float = 0.35
    train_both_seats: bool = False
    mirror_probability: float = 0.0
    main_historical: float = 0.50
    verification_strong: float = 0.5
    verification_forgotten: float = 0.7
    verification_drop: float = 0.15
    exploiter_weak: float = 0.2
    smoothing: float = 0.01
    exploration: float = 0.1
    payoff_half_life: float = 50
    payoff_prior: float = 4
    min_effective: float = 4
    publish_every: int = 10
    main_snapshot_every: int = 50
    min_cycle: int = 50
    max_cycle: int = 200
    qualification_every: int = 25
    qualification_games: int = 64
    qualification_rate: float = 0.7
    qualification_valid_fraction: float = 0.75
    report_games: int = 256
    report_every: int = 0
    rollout_replays: bool = False

    def validate(self):
        roles = [learner.role for learner in self.learners]
        if roles != [MAIN] and (
                roles.count(MAIN) != 1 or roles.count(MAIN_EXPLOITER) != 1 or not roles.count(LEAGUE_EXPLOITER)
                or any(role not in (MAIN, MAIN_EXPLOITER, LEAGUE_EXPLOITER) for role in roles)):
            raise ValueError("configure Main alone or Main, one Main Exploiter and at least one League Exploiter")
        if type(self.train_both_seats) is not bool or not 0 <= self.mirror_probability <= 1:
            raise ValueError("train_both_seats must be boolean and mirror_probability must be in [0, 1]")
        ids = [learner.id for learner in self.learners]
        if len(ids) != len(set(ids)) or any(not token or ":" in token for token in ids):
            raise ValueError("learner IDs must be unique, nonempty, and contain no colon")
        for spec in self.learners:
            if not math.isfinite(spec.share) or spec.share <= 0:
                raise ValueError("learner shares must be positive and finite")
            if spec.reset not in RESET_MODES | {"hybrid"}:
                raise ValueError(f"unknown reset mode {spec.reset}")
            if spec.reset_probability is not None and not 0 <= spec.reset_probability <= 1:
                raise ValueError("reset probability must be in [0, 1]")
            if spec.reset == "hybrid" and (not spec.hybrid or set(spec.hybrid) - RESET_MODES
                    or not all(0 <= w < math.inf for w in spec.hybrid.values())
                    or not 0 < sum(spec.hybrid.values()) < math.inf):
                raise ValueError("hybrid reset needs finite nonnegative weights for its reset modes")
        probabilities = (self.main_self_play, self.main_historical, self.verification_strong,
                         self.verification_forgotten, self.verification_drop, self.exploiter_weak,
                         self.exploration, self.qualification_rate, self.qualification_valid_fraction)
        if not all(0 <= value <= 1 for value in probabilities) or self.main_self_play + self.main_historical > 1:
            raise ValueError("invalid matchmaking or qualification probabilities")
        positive_ints = (self.workers, self.interactions_per_update, self.max_decisions, self.epochs,
                         self.minibatch, self.cache_size, self.torch_threads, self.publish_every,
                         self.main_snapshot_every, self.min_cycle, self.max_cycle, self.qualification_every)
        if any(type(x) is not int or x < 1 for x in positive_ints) or self.min_cycle > self.max_cycle:
            raise ValueError("worker, budget, PPO, and lifecycle counts must be positive and min_cycle <= max_cycle")
        for games in (self.report_games, self.qualification_games):
            if type(games) is not int or games < 8 or games % 8:
                raise ValueError("evaluation game counts must be positive multiples of eight")
        if any(type(x) is not int or x < 0 for x in (self.seed, self.eval_seed, self.report_every)):
            raise ValueError("seeds and report_every must be nonnegative integers")
        if self.history_events is not None and (type(self.history_events) is not int or self.history_events < 0):
            raise ValueError("history_events must be a nonnegative integer")
        if any(not 0 < x < math.inf for x in (self.lr, self.payoff_half_life, self.payoff_prior, self.min_effective)):
            raise ValueError("learning rate and payoff parameters must be positive and finite")
        if any(not 0 <= x < math.inf for x in (self.smoothing, self.weight_decay)):
            raise ValueError("smoothing and weight_decay must be finite and nonnegative")
        if self.deck_mode not in {"pool", "sample", "ladder", "random"}:
            raise ValueError(f"unknown deck mode {self.deck_mode}")
        if self.excluded_families and self.deck_mode != "pool":
            raise ValueError("family exclusions require a fixed pool")
        sampling = self.sampling
        if (sampling.learner_sampling not in {"uniform", "archetype", "matches", "entropy"}
                or sampling.opponent_sampling not in {"uniform", "archetype", "matches"}
                or (self.deck_mode == "random" and (sampling.learner_sampling != "uniform"
                                                   or sampling.opponent_sampling != "uniform"))
                or not (0 <= sampling.entropy_warmup and sampling.entropy_min_decisions > 0
                        and 0 <= sampling.entropy_alpha < 1 and 0 <= sampling.entropy_ema_decay < 1
                        and 0 <= sampling.entropy_beta < math.inf and 0 < sampling.entropy_eps < math.inf)):
            raise ValueError("invalid Stage One deck sampling configuration")
        ppo = self.ppo
        if (ppo.advantage not in {"gae", "discounted"} or not 0 <= ppo.gamma <= 1
                or not 0 <= ppo.gae_lambda <= 1 or not 0 < ppo.clip_epsilon < 1
                or not 0 < ppo.gradient_clip < math.inf
                or any(not 0 <= x < math.inf for x in (ppo.value_coef, ppo.entropy_coef))):
            raise ValueError("invalid Stage One PPO configuration")
        if self.report_every and not self.test_decks:
            raise ValueError("periodic reports require independent test_decks")

    @classmethod
    def from_dict(cls, raw, base=None):
        raw = deepcopy(raw)
        if base is not None:
            def resolve(path):
                return str((base / path).resolve()) if path else None

            for field_name in ("round_robin", "test_decks"):
                if field_name in raw:
                    raw[field_name] = resolve(raw[field_name])
            if "deck_sources" in raw:
                raw["deck_sources"] = [resolve(path) for path in raw["deck_sources"]]
            if "history_manifest" in raw:
                path = Path(resolve(raw.pop("history_manifest")))
                manifest = json.loads(path.read_text(encoding="utf-8"))
                directory = Path(resolve(raw.pop("history_directory", None)) or path.parent / "checkpoints")
                checksums = ("sha256", "policy_sha256")
                if any(not any(item.get(field) for field in checksums) for item in manifest.values()):
                    raise ValueError(f"each entry in {path} requires a checkpoint or policy checksum")
                raw["historical"] = [*raw.get("historical", []), *(
                    dict(id=str(key), checkpoint=str(directory / item["file"]), role=MAIN,
                         **{field: item[field] for field in checksums if field in item})
                    for key, item in manifest.items())]
            for field_name in ("learners", "historical", "held_out"):
                for row in raw.get(field_name, ()):
                    if "checkpoint" in row:
                        row["checkpoint"] = resolve(row["checkpoint"])
        if "learners" in raw:
            raw["learners"] = tuple(LearnerConfig(**row) for row in raw["learners"])
        for key in ("historical", "held_out", "deck_sources", "excluded_families"):
            if key in raw:
                raw[key] = tuple(raw[key])
        for key, config_type in (("model", ModelConfig), ("ppo", PPOConfig), ("sampling", SamplingConfig)):
            if raw.get(key) is not None:
                raw[key] = config_type(**raw[key])
        config = cls(**raw)
        config.validate()
        return config

    @classmethod
    def read(cls, path):
        path = Path(path).resolve()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), path.parent)
