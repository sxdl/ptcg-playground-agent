"""League orchestration over the Stage One PPO pipeline."""
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np
import torch

from .decks import load_stage1_training_pool, stage1_deck_id
from .ppo import compute_gae, ppo_update
from .rollout import RolloutCollector
from .stage1_data import RolloutRows
from .stage1_eval import EvaluationPolicy, _validate_decks, fingerprint
from .stage1_league import (
    MAIN, MAIN_EXPLOITER, Payoff, SnapshotStore, Version, budget_choice, choose_opponent,
    import_round_robin, policy_digest, read_policy, save_checkpoint, score,
)
from .stage1_league_config import LeagueConfig
from .stage1_league_deck_log import deck_result
from .stage1_league_eval import evaluate_pair, matrix_report
from .stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet
from .stage1_sampling import DeckSampler


FORMAT = "stage1-league-v2"


def live_main_payload(state):
    """Extract Main as of the last saved window, even between publications."""
    if state.get("format") != FORMAT:
        raise ValueError("expected a Stage One League V2 checkpoint")
    ids = [spec["id"] for spec in state["config"]["learners"] if spec["role"] == MAIN]
    if len(ids) != 1 or ids[0] not in state["learners"]:
        raise ValueError("league checkpoint must contain exactly one Main learner")
    main = state["learners"][ids[0]]
    return dict(format=CHECKPOINT_FORMAT, model_config=state["model_config"], model=main["model"],
                history_events=state["history_events"], iter=main["updates"])


class Learner:
    def __init__(self, spec, config, model_config, history_events, pool, device, seed):
        self.id, self.role, self.spec = spec.id, spec.role, spec
        self.config, self.model_config = config, model_config
        self.history_events, self.device = history_events, device
        deck, match, action, opponent, model, ppo, reset = np.random.SeedSequence(seed).generate_state(7).tolist()
        self.deck_rng, self.match_rng, self.reset_rng = map(random.Random, (deck, match, reset))
        self.action_rng, self.opponent_rng, self.model_rng, self.ppo_rng = map(
            np.random.default_rng, (action, opponent, model, ppo))
        self.sampler = DeckSampler(pool, config.sampling, random_decks=config.deck_mode == "random")
        self.net = self.new_net()
        self.optimizer = self.new_optimizer()
        self.buffer = None
        self.updates = self.generation = self.cycle_start = self.interactions = self.transitions = 0
        self.next_gid = self.offset = self.windows = 0
        self.origin = None
        self.samples = Counter()

    def initialize_rank(self, seed, rank):
        deck, match, action, opponent = seed.generate_state(4).tolist()
        self.deck_rng, self.match_rng = map(random.Random, (deck, match))
        self.action_rng, self.opponent_rng = map(np.random.default_rng, (action, opponent))
        self.next_gid, self.offset = rank, 0

    def rollout_state(self):
        return dict(deck_rng=self.deck_rng.getstate(), match_rng=self.match_rng.getstate(),
                    action_rng=self.action_rng.bit_generator.state, opponent_rng=self.opponent_rng.bit_generator.state,
                    next_gid=self.next_gid, offset=self.offset)

    def restore_rollout(self, state):
        for key in ("deck_rng", "match_rng"):
            getattr(self, key).setstate(state[key])
        for key in ("action_rng", "opponent_rng"):
            getattr(self, key).bit_generator.state = state[key]
        self.next_gid, self.offset = state["next_gid"], state["offset"]

    def new_net(self):
        # The network initializes on CPU. No global CPU/CUDA RNG state escapes this scope.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(self.model_rng.integers(2**63)))
            return StageOneNet(self.model_config).to(self.device)

    def new_optimizer(self):
        return torch.optim.AdamW(self.net.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)

    def version(self, kind="live"):
        return Version(f"{kind}:{self.id}:{self.generation}:{self.updates}", kind, self.role, self.id,
                       self.generation, self.updates, None)

    def payload(self):
        return dict(format=CHECKPOINT_FORMAT, model_config=asdict(self.model_config),
                    model={key: value.detach().cpu() for key, value in self.net.state_dict().items()},
                    history_events=self.history_events, iter=self.updates)

    def state(self):
        state = {key: getattr(self, key) for key in (
            "updates", "generation", "cycle_start", "interactions", "transitions", "windows", "origin")}
        return dict(state, samples=dict(self.samples), model=self.net.state_dict(), optimizer=self.optimizer.state_dict(),
                    deck_ema=self.sampler.ema, entropy_counts=dict(self.sampler.entropy_counts),
                    reset_rng=self.reset_rng.getstate(), model_rng=self.model_rng.bit_generator.state,
                    ppo_rng=self.ppo_rng.bit_generator.state, **self.rollout_state())

    def restore(self, state):
        self.net.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.sampler.ema = dict(state["deck_ema"])
        self.sampler.entropy_counts = Counter(state["entropy_counts"])
        self.samples = Counter(state["samples"])
        self.restore_rollout(state)
        self.reset_rng.setstate(state["reset_rng"])
        for key in ("model_rng", "ppo_rng"):
            getattr(self, key).bit_generator.state = state[key]
        for key in ("updates", "generation", "cycle_start", "interactions", "transitions", "windows", "origin"):
            setattr(self, key, state[key])


class MatchWindow:
    """Pin matchmaking metadata and the self-play policy for one rollout window."""

    def __init__(self, league, learner):
        self.league, self.learner = league, learner
        self.live = learner.version()
        self.self_play = learner.version("self_play")
        self.mirror = None
        self.latest = league.published[league.main.id]
        self.versions = {version.id: version for version in (*league.history, self.latest, self.self_play)}
        self.choices = Counter()

    def estimate(self, opponent):
        return self.league.estimate(self.learner, opponent)

    def choose(self, rng):
        league = self.league
        key, mode = choose_opponent(self.live, self.latest, league.history, self.estimate, league.best,
                                    rng, league.config, self_play=self.self_play)
        self.choices[(mode, key)] += 1
        return key

    def get(self, key):
        if key == self.self_play.id:
            if self.mirror is None:
                self.mirror = self.league.frozen_live(self.learner).model
            return self.mirror
        return self.league.store.get(self.versions[key])


class LeagueTrainer:
    def __init__(self, directory, device, config=None, *, resume=False, parallel=None, deck_sampling=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.parallel = parallel
        self.rank, self.world = (parallel.rank, parallel.world) if parallel else (0, 1)
        self.saved_world = self.world
        self.checkpoint = self.directory / "league_latest.pt"
        state = None
        if resume:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if state.get("format") != FORMAT:
                raise ValueError(f"unsupported league checkpoint {self.checkpoint}")
            saved_config = LeagueConfig.from_dict(state["config"])
            if config is not None and config != saved_config:
                raise ValueError("resume requires the original league configuration")
            config = saved_config
            if deck_sampling is not None:
                sampling = replace(config.sampling, learner_sampling=deck_sampling, opponent_sampling=deck_sampling)
                config = replace(config, sampling=sampling)
                config.validate()
        elif self.checkpoint.exists():
            raise FileExistsError(f"{self.checkpoint} exists; pass --resume or choose a new run directory")
        self.config = config
        participants = min(self.world, config.workers, config.interactions_per_update)
        self.workers = parallel.share(config.workers, participants) if parallel else config.workers
        self.budget = (parallel.share(config.interactions_per_update, participants)
                       if parallel else config.interactions_per_update)
        self.store = SnapshotStore(self.directory / "policies", device, config.cache_size)
        torch.set_num_threads(config.torch_threads)
        self.collector = None
        self.tick = self.interactions = 0
        self.qualification_interactions = 0
        self.best = {}
        self.promotions = []
        self.main_publications = []
        self.last_update = None
        self.last_deck_metrics = None
        self.payoff = Payoff(config.payoff_half_life, config.payoff_prior, config.min_effective,
                             state["payoff"] if state else None)
        initial = {}
        if state:
            self.model_config, self.history_events = ModelConfig(**state["model_config"]), state["history_events"]
            self.pool, self.test_decks = state["pool"], state["test_decks"]
        else:
            paths = {spec.checkpoint for spec in config.learners if spec.checkpoint}
            paths.update(row["checkpoint"] for row in (*config.historical, *config.held_out) if row.get("checkpoint"))
            missing = sorted(path for path in paths if not Path(path).is_file())
            if missing:
                raise FileNotFoundError("league initialization is missing checkpoints:\n" + "\n".join(missing))
            initial = {spec.id: read_policy(spec.checkpoint) for spec in config.learners if spec.checkpoint}
            main = next(spec for spec in config.learners if spec.role == MAIN)
            source = initial.get(main.id, next(iter(initial.values()), None))
            self.model_config = config.model or (ModelConfig(**source["model_config"]) if source else ModelConfig())
            self.history_events = (config.history_events if config.history_events is not None
                                   else source["history_events"] if source else 128)
            self.pool = load_stage1_training_pool(config.deck_mode, [Path(path) for path in config.deck_sources],
                                                 include_metadata=True)
            if config.excluded_families:
                exclude = set(config.excluded_families)
                if exclude - {d["archetype"] for d in self.pool}:
                    raise ValueError("unknown excluded deck family")
                self.pool = [d for d in self.pool if d["archetype"] not in exclude]
            if not self.pool or max(card for deck in self.pool for card in deck["cards"]) >= self.model_config.num_cards:
                raise ValueError("training deck pool is empty or exceeds the policy vocabulary")
            self.test_decks = self.load_test_decks()
        seeds = np.random.SeedSequence(config.seed).spawn(len(config.learners))
        self.learners = [
            Learner(spec, config, self.model_config, self.history_events, self.pool, device, seed.generate_state(4))
            for spec, seed in zip(config.learners, seeds)
        ]
        self.main = next(learner for learner in self.learners if learner.role == MAIN)
        self.main_exploiter = next((learner for learner in self.learners if learner.role == MAIN_EXPLOITER), None)
        total = sum(spec.share for spec in config.learners)
        self.shares = {spec.id: spec.share / total for spec in config.learners}
        if state:
            self.restore(state)
        else:
            self.initialize(initial)
        if self.world > 1 and self.tick == 0 and (not state or self.saved_world != self.world):
            for index, learner in enumerate(self.learners):
                learner.initialize_rank(np.random.SeedSequence([config.seed, index, self.rank, self.world]), self.rank)

    def check_training_topology(self):
        if self.tick and self.saved_world != self.world:
            raise ValueError(f"league resume requires {self.saved_world} ranks, got {self.world}")

    def load_test_decks(self):
        if not self.config.test_decks:
            return []
        decks = json.loads(Path(self.config.test_decks).read_text(encoding="utf-8"))
        if isinstance(decks, dict):
            decks = decks["decks"]
        _validate_decks(decks)
        ids = [stage1_deck_id(deck["cards"]) for deck in decks]
        if len(ids) != len(set(ids)) or set(ids) & {stage1_deck_id(deck["cards"]) for deck in self.pool}:
            raise ValueError("test deck builds must be unique and disjoint from the fixed training deck pool")
        if max(card for deck in decks for card in deck["cards"]) >= self.model_config.num_cards:
            raise ValueError("test deck exceeds the policy vocabulary")
        return decks

    def snapshot(self, learner, kind):
        version = learner.version(kind)
        metadata = asdict(version)
        del metadata["digest"]
        return self.store.register(learner.payload(), **metadata)

    def external_versions(self, definitions, kind):
        entries = {}
        for row in definitions:
            key = str(row["id"])
            if key in entries or not key or ":" in key:
                raise ValueError(f"invalid or repeated {kind} ID {key}")
            id = f"{kind}:import:{key}"
            if kind == "held_out" and row.get("builtin") == "random" and not row.get("checkpoint"):
                entries[key] = Version(id, kind, "external", "", 0, 0, None)
                continue
            path = Path(row["checkpoint"])
            if not path.is_file():
                raise FileNotFoundError(f"missing {kind} checkpoint {path}")
            file_hash, policy_hash = row.get("sha256"), row.get("policy_sha256")
            verified_file = bool(file_hash and fingerprint(path) == file_hash)
            if file_hash and not verified_file and not policy_hash:
                raise ValueError(f"checkpoint hash mismatch for {path}")
            data = read_policy(path)
            if policy_hash and not verified_file and policy_digest(data) != policy_hash:
                raise ValueError(f"checkpoint policy hash mismatch for {path}")
            if kind == "historical" and (data["history_events"] != self.history_events
                                       or data["model_config"]["num_cards"] < self.model_config.num_cards):
                raise ValueError(f"historical encoder history and vocabulary are incompatible: {path}")
            entries[key] = self.store.register(data, id=id, kind=kind, role=row.get("role", MAIN), update=data["iter"])
        return entries

    def initialize(self, initial):
        imports = self.external_versions(self.config.historical, "historical")
        self.history = list(imports.values())
        self.fixed_history = list(self.history)
        self.held_out = list(self.external_versions(self.config.held_out, "held_out").values())
        self.initial, self.published = {}, {}
        for learner in self.learners:
            if learner.id in initial:
                data = initial[learner.id]
                if data["model_config"] != asdict(self.model_config) or data["history_events"] != self.history_events:
                    raise ValueError(f"{learner.id} initializer uses incompatible model or history settings")
                learner.net.load_state_dict(data["model"])
            self.initial[learner.id] = self.snapshot(learner, "initial")
            self.published[learner.id] = self.snapshot(learner, "published")
            learner.origin = self.published[learner.id].digest
        excluded = {version.digest for version in self.held_out if version.digest}
        if excluded & {version.digest for version in (*self.history, *self.initial.values())}:
            raise ValueError("held-out policy weights overlap with training or initialization")
        if self.config.round_robin:
            import_round_robin(self.config.round_robin, imports, self.payoff)

    def restore(self, state):
        self.saved_world = state.get("rollout_world", 1)
        for key in ("tick", "interactions", "best", "promotions", "last_update"):
            setattr(self, key, state[key])
        self.qualification_interactions = state.get("qualification_interactions", 0)
        for key in ("history", "fixed_history", "held_out"):
            setattr(self, key, [Version(**row) for row in state[key]])
        for key in ("initial", "published"):
            setattr(self, key, {id: Version(**row) for id, row in state[key].items()})
        self.main_publications = [Version(**row) for row in state.get(
            "main_publications", [state["published"][self.main.id]])]
        versions = (*self.history, *self.held_out, *self.initial.values(), *self.published.values())
        missing = [str(self.store.path(version)) for version in versions
                   if version.digest and not self.store.path(version).is_file()]
        if missing:
            raise FileNotFoundError(f"league checkpoint is missing policy blobs: {', '.join(sorted(set(missing)))}")
        for learner in self.learners:
            learner.restore(state["learners"][learner.id])
            if self.world == self.saved_world and "rank_rollouts" in state:
                learner.restore_rollout(state["rank_rollouts"][self.rank][learner.id])

    def save(self):
        if self.parallel:
            rank_rollouts = self.parallel.gather({learner.id: learner.rollout_state() for learner in self.learners})
            self.parallel.on_root(lambda: self.write_checkpoint(rank_rollouts))
        else:
            self.write_checkpoint()

    def write_checkpoint(self, rank_rollouts=None):
        state = dict(format=FORMAT, config=asdict(self.config), model_config=asdict(self.model_config),
                     history_events=self.history_events, pool=self.pool, test_decks=self.test_decks,
                     qualification_interactions=self.qualification_interactions,
                     rollout_world=self.world,
                     payoff=self.payoff.state(), learners={learner.id: learner.state() for learner in self.learners})
        if rank_rollouts is not None:
            state["rank_rollouts"] = rank_rollouts
        for key in ("tick", "interactions", "best", "promotions", "last_update"):
            state[key] = getattr(self, key)
        for key in ("history", "fixed_history", "held_out", "main_publications"):
            state[key] = [asdict(version) for version in getattr(self, key)]
        for key in ("initial", "published"):
            state[key] = {id: asdict(version) for id, version in getattr(self, key).items()}
        save_checkpoint(self.checkpoint, state)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.collector is not None:
            self.collector.close()

    def historical_alias(self, digest):
        return next((version for version in self.history if version.digest == digest), None)

    def estimate(self, learner, opponent):
        origin = self.historical_alias(learner.origin) if learner.origin else None
        version = learner.version()
        rate, valid = self.payoff.estimate(version, opponent, self.tick, origin)
        if not valid and origin is not None and opponent.kind == "published":
            alias = self.historical_alias(opponent.digest)
            if alias is not None:
                return self.payoff.estimate(version, alias, self.tick, origin)
        return rate, valid

    def rollout(self, learner, window):
        config = self.config
        total = config.interactions_per_update
        learner.interactions += total
        self.interactions += total
        learner.windows += 1
        if not self.budget:
            learner.buffer = RolloutRows([])
            return []
        if self.collector is None:
            self.collector = RolloutCollector(self.workers, config.max_decisions, 0, learner.sampler,
                                              self.history_events, rank=self.rank, world=self.world, per_seat_history=True,
                                              capture_replay=config.rollout_replays,
                                              mirror_probability=config.mirror_probability)
        collector = self.collector
        collector.discard_games()
        collector.rng = learner.deck_rng
        for name in ("match_rng", "action_rng", "opponent_rng", "next_gid", "offset", "sampler"):
            setattr(collector, name, getattr(learner, name))
        collector.opponents = window
        learner.sampler.prepare(learner.updates + 1)
        learner.net.eval()
        replay_name = "rollout_anomalies.jsonl" if not self.parallel else f"rollout_anomalies_rank{self.rank:02d}.jsonl"

        def replay_sink(row):
            with (self.directory / replay_name).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(row, window=self.tick, learner_version=window.live.id)) + "\n")

        samples, finishes, bootstrap = collector.collect(
            learner.net, self.device, self.budget, interaction_budget=self.budget,
            replay_sink=replay_sink if config.rollout_replays else None, batch_opponent_values=True,
            self_play_id=window.self_play.id if config.train_both_seats else None)
        collector.discard_games()
        collector.opponents = None
        learner.next_gid, learner.offset = collector.next_gid, collector.offset
        if samples:
            compute_gae(samples, {finish["gid"]: finish for finish in finishes}, bootstrap, config.ppo)
        learner.buffer = RolloutRows([row for row in samples if row["on_policy"]])
        return finishes

    def summarize_rollout(self, learner, window, finishes):
        totals = defaultdict(lambda: [0, 0])
        deck_outcomes = defaultdict(Counter)
        terminals = 0
        for finish in finishes:
            self_play = finish["opponent_id"] == window.self_play.id
            seats = (0, 1) if self_play and self.config.train_both_seats else (finish["learner"],)
            terminals += int(finish["terminated"])
            for seat in seats:
                deck = finish["deck_ids"][seat]
                if not finish["terminated"]:
                    deck_outcomes[deck]["incomplete_games"] += 1
                    continue
                outcome = score(finish["result"], seat)
                label = {1: "wins", 0.5: "draws", 0: "losses"}[outcome]
                deck_outcomes[deck][label] += 1
                if not self_play:
                    entry = totals[finish["opponent_id"]]
                    entry[0] += outcome
                    entry[1] += 1
        entropy = defaultdict(lambda: [0, 0, 0])
        for row in learner.buffer:
            counts = entropy[row["deck_id"]]
            counts[0] += row["normalized_entropy_sum"]
            counts[1] += row["entropy_steps"]
            counts[2] += 1
        local = (terminals, len(learner.buffer), window.choices, dict(totals), dict(entropy), dict(deck_outcomes))
        reports = self.parallel.gather(local) if self.parallel else [local]
        terminal_games = sum(report[0] for report in reports)
        transitions = [report[1] for report in reports]
        choices = Counter()
        payoff = defaultdict(lambda: [0, 0])
        deck_entropy = defaultdict(lambda: [0, 0, 0])
        outcomes = defaultdict(Counter)
        for _, _, counts, results, decks, counts_by_deck in reports:
            choices.update(counts)
            for id, (points, games) in results.items():
                payoff[id][0] += points
                payoff[id][1] += games
            for id, (value, steps, decisions) in decks.items():
                deck_entropy[id][0] += value
                deck_entropy[id][1] += steps
                deck_entropy[id][2] += decisions
            for id, counts in counts_by_deck.items():
                outcomes[id].update(counts)
        historical_id = learner.version("historical").id
        archive = next((version for version in reversed(self.history) if version.id == historical_id), None)
        for id, (points, games) in payoff.items():
            opponent = window.versions[id]
            self.payoff.record(window.live, opponent, points, games, self.tick,
                               historical_alias=archive if opponent.kind == "historical" else None)
        if learner.role == MAIN:
            for opponent in self.history:
                rate, measured = self.estimate(learner, opponent)
                if measured:
                    self.best[opponent.id] = max(rate, self.best.get(opponent.id, 0))
        decks = {}
        for id in sorted(outcomes.keys() | deck_entropy.keys()):
            row = outcomes[id]
            row["training_decisions"] = deck_entropy.get(id, (0, 0, 0))[2]
            decks[id] = deck_result(row)
        self.last_deck_metrics = dict(window=self.tick, learner=learner.id, behavior_update=window.live.update,
                                      generation=window.live.generation, learner_version=window.live.id,
                                      decks=decks)
        return terminal_games, transitions, choices, deck_entropy

    def select_learner(self):
        return budget_choice(self.learners, self.shares, self.config.interactions_per_update)

    def match_window(self, learner):
        return MatchWindow(self, learner)

    def update(self):
        config = self.config
        learner = self.select_learner()
        self.tick += 1
        window = self.match_window(learner)
        finishes = self.rollout(learner, window)
        terminal_games, transitions, choices, entropy = self.summarize_rollout(learner, window, finishes)
        for (mode, id), count in choices.items():
            # Count self-play and published opponent families without retaining per-update self-play IDs.
            opponent = window.versions[id]
            bucket = opponent.id if opponent.kind == "historical" else f"{opponent.kind}:{opponent.learner}"
            learner.samples[(mode, bucket)] += count
        stats = None
        try:
            if sum(transitions):
                learner.net.train()
                exchange = self.parallel.rows(learner.buffer) if self.parallel else nullcontext(learner.buffer)
                with exchange as rows:
                    network = self.parallel.wrap(learner.net) if self.parallel else learner.net
                    stats, _ = ppo_update(learner.net, network, learner.optimizer, rows, self.device,
                                          config=config.ppo, epochs=config.epochs, minibatch=config.minibatch,
                                          rank=self.rank, world=self.world, seed=int(learner.ppo_rng.integers(2**63)))
                    del network
                learner.sampler.update(entropy)
                learner.transitions += sum(transitions)
                learner.updates += 1
                learner.origin = None
        finally:
            learner.optimizer.zero_grad(set_to_none=True)
            learner.buffer = None
        if stats is not None:
            if self.parallel:
                self.sync_lifecycle(learner)
            else:
                self.advance(learner)
        self.last_update = dict(window=self.tick, learner=learner.id, updates=learner.updates,
                                generation=learner.generation, interactions=self.interactions,
                                qualification_interactions=self.qualification_interactions,
                                terminal_games=terminal_games, transitions_by_rank=transitions,
                                matchup_versions=[dict(mode=mode, opponent=id, count=count)
                                                  for (mode, id), count in choices.items()], ppo=stats)
        return self.last_update

    def sync_lifecycle(self, learner):
        def advance():
            history_size, promotion_count = len(self.history), len(self.promotions)
            published = self.published[learner.id]
            self.advance(learner)
            new_history = self.history[history_size:]
            promotions = self.promotions[promotion_count:]
            if new_history or self.published[learner.id] != published:
                return dict(history=new_history, published=self.published[learner.id], promotions=promotions,
                            payoff=self.payoff.state(), qualification_interactions=self.qualification_interactions,
                            generation=learner.generation, cycle_start=learner.cycle_start, origin=learner.origin,
                            model_rng=learner.model_rng.bit_generator.state, reset_rng=learner.reset_rng.getstate())
            return None

        change = self.parallel.on_root(advance)
        if self.rank == 0 or change is None:
            return
        self.history.extend(change["history"])
        if learner.role == MAIN and self.published[learner.id] != change["published"]:
            self.main_publications.append(change["published"])
        self.published[learner.id] = change["published"]
        self.promotions.extend(change["promotions"])
        if any(row["reset"] is not None for row in change["promotions"]):
            learner.net.load_state_dict(self.store.get(change["published"]).state_dict())
            learner.optimizer = learner.new_optimizer()
        learner.model_rng.bit_generator.state = change["model_rng"]
        learner.reset_rng.setstate(change["reset_rng"])
        learner.generation, learner.cycle_start, learner.origin = (
            change["generation"], change["cycle_start"], change["origin"])
        config = self.config
        self.payoff = Payoff(config.payoff_half_life, config.payoff_prior, config.min_effective, change["payoff"])
        self.qualification_interactions = change["qualification_interactions"]

    def advance(self, learner):
        config = self.config
        if learner.role == MAIN:
            if learner.updates % config.main_snapshot_every == 0:
                self.history.append(self.snapshot(learner, "historical"))
            if learner.updates % config.publish_every == 0:
                self.published[learner.id] = self.snapshot(learner, "published")
                self.main_publications.append(self.published[learner.id])
            return
        age = learner.updates - learner.cycle_start
        reason = None
        if age >= config.max_cycle:
            reason = "cycle_limit"
        elif age >= config.min_cycle and (age - config.min_cycle) % config.qualification_every == 0:
            if self.qualifies(learner):
                reason = "win_rate"
        if reason:
            self.promote(learner, reason)
        elif learner.updates % config.publish_every == 0:
            self.published[learner.id] = self.snapshot(learner, "published")

    def policy(self, version):
        if version.digest is None and version.kind == "held_out":
            return EvaluationPolicy()
        model = self.store.get(version)
        return EvaluationPolicy(model, self.device, self.store.settings(version)[1])

    def frozen_live(self, learner):
        return EvaluationPolicy(deepcopy(learner.net).eval().requires_grad_(False), self.device, self.history_events)

    def qualifies(self, learner):
        config = self.config
        opponents = [self.published[self.main.id]] if learner.role == MAIN_EXPLOITER else self.history
        if not opponents:
            return False
        published = self.snapshot(learner, "published")
        self.published[learner.id] = published
        candidate = self.policy(published)
        version = learner.version()
        for opponent in opponents:
            summary = self.compare(version, candidate, opponent, self.pool, config.qualification_games)
            self.qualification_interactions += summary["decisions"]
            n = summary["valid_games"]
            self.payoff.record(version, opponent, summary["points"], n, self.tick, independent=True)
            if opponent.kind == "published":
                # This evaluation copy and the opponent are both fixed versions.
                self.payoff.record(published, opponent, summary["points"], n, self.tick, independent=True)
            if (n < config.qualification_games * config.qualification_valid_fraction
                    or summary["win_rate"] is None or summary["win_rate"] <= config.qualification_rate):
                return False
        return True

    def promote(self, learner, reason):
        snapshot = self.snapshot(learner, "historical")
        version = learner.version()
        latest = self.published[self.main.id]
        for opponent in self.history:
            row = self.payoff.independent.get((version.id, opponent.id))
            if row is None and opponent.digest == latest.digest and opponent == self.historical_alias(latest.digest):
                row = self.payoff.independent.get((version.id, latest.id))
            if row is not None:
                self.payoff.record(snapshot, opponent, row.points, row.games, self.tick)
        self.history.append(snapshot)
        probability = learner.spec.reset_probability
        if probability is None:
            probability = 1.0 if learner.role == MAIN_EXPLOITER else 0.25
        reset = self.reset_learner(learner, exclude=snapshot.id) if learner.reset_rng.random() < probability else None
        self.payoff.clear_generation(learner.id, learner.generation)
        learner.generation += 1
        learner.cycle_start = learner.updates
        self.published[learner.id] = self.snapshot(learner, "published")
        self.promotions.append(dict(window=self.tick, version=asdict(snapshot), reason=reason, reset=reset))

    def reset_learner(self, learner, *, exclude=None):
        mode = learner.spec.reset
        if mode == "hybrid":
            options = learner.spec.hybrid
            mode = learner.reset_rng.choices(list(options), weights=list(options.values()), k=1)[0]
        source = None
        if mode == "recent_main":
            source = self.published[self.main.id]
        elif mode == "historical":
            eligible = [version for version in self.history if version.id != exclude
                        and self.store.settings(version)[0] == self.model_config]
            source = learner.reset_rng.choice(eligible) if eligible else self.initial[learner.id]
        elif mode == "fixed_initial":
            source = self.initial[learner.id]
        if source is None:
            learner.net = learner.new_net()
        else:
            learner.net.load_state_dict(self.store.get(source).state_dict())
        learner.optimizer = learner.new_optimizer()
        learner.buffer = None
        learner.origin = source.digest if source else None
        return dict(mode=mode, source=source.id if source else None)

    @staticmethod
    def replay_sink(path, candidate, opponent):
        if path is None:
            return None

        def emit(row):
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(row, candidate_version=candidate.id, opponent_version=opponent.id)) + "\n")

        return emit

    def compare(self, version, candidate, opponent, decks, games, *, replay_path=None):
        return evaluate_pair(candidate, self.policy(opponent), decks, games=games, seed=self.config.eval_seed,
                             max_decisions=self.config.max_decisions,
                             replay_sink=self.replay_sink(replay_path, version, opponent))

    def report(self, *, games=None, round_robin=False):
        if not self.test_decks:
            raise ValueError("configure independent test_decks before creating a report")
        games = self.config.report_games if games is None else games
        directory = self.directory / "reports"
        directory.mkdir(exist_ok=True)
        path = directory / f"window_{self.tick:09d}.json"
        replay = directory / f"anomalies_{self.tick:09d}.jsonl"
        past = []
        for source in sorted(directory.glob("window_*.json")):
            if source.name < path.name:
                past.append(json.loads(source.read_text(encoding="utf-8")))
        replay_tmp = replay.with_suffix(".tmp")
        replay_tmp.write_text("", encoding="utf-8")
        version = self.main.version()
        main = self.frozen_live(self.main)
        tests = {opponent.id: self.compare(version, main, opponent, self.test_decks, games, replay_path=replay_tmp)
                 for opponent in (*self.fixed_history, *self.held_out)}
        rates = [entry["win_rate"] for entry in tests.values() if entry["win_rate"] is not None]
        forgetting = {}
        for opponent in self.fixed_history:
            key = opponent.id
            history = [dict(window=row["window"], main_update=row["main_update"],
                            win_rate=row["tests"][key]["win_rate"])
                       for row in past if row["games_per_matchup"] == games and key in row["tests"]]
            current = tests[key]["win_rate"]
            history.append(dict(window=self.tick, main_update=self.main.updates, win_rate=current))
            observed = [row["win_rate"] for row in history if row["win_rate"] is not None]
            forgetting[key] = dict(points=history, peak_drop=max(observed) - current if current is not None else None)
        exploiter = self.main_exploiter
        main_match = None
        if exploiter is not None:
            challenger = exploiter.version()
            main_match = evaluate_pair(self.frozen_live(exploiter), main, self.test_decks, games=games,
                                       seed=self.config.eval_seed, max_decisions=self.config.max_decisions,
                                       replay_sink=self.replay_sink(replay_tmp, challenger, version))
            main_match.update(candidate=challenger.id, opponent=version.id)
        empirical = None
        if round_robin:
            evaluation = Payoff()
            matches = []
            for a, b in combinations(self.history, 2):
                if a.digest != b.digest:
                    result = self.compare(a, self.policy(a), b, self.test_decks, games, replay_path=replay_tmp)
                    evaluation.record(a, b, result["points"], result["valid_games"], self.tick)
                    matches.append(dict(candidate=a.id, opponent=b.id, **result))
            empirical = matrix_report(self.history, evaluation) | {"matches": matches}
        training_matrix = matrix_report(self.history, self.payoff)
        training_matrix.pop("nash")
        report = dict(window=self.tick, main_update=self.main.updates, candidate=version.id, tests=tests,
                      games_per_matchup=games, average_win_rate=float(np.mean(rates)) if rates else None,
                      minimum_win_rate=min(rates) if rates else None, forgetting=forgetting,
                      main_exploiter_vs_main=main_match,
                      imported_matrix=matrix_report(self.fixed_history, self.payoff),
                      training_matrix=training_matrix, test_matrix=empirical,
                      interactions=self.interactions, qualification_interactions=self.qualification_interactions,
                      learners={learner.id: dict(role=learner.role, updates=learner.updates,
                                                generation=learner.generation, target_share=self.shares[learner.id],
                                                interactions=learner.interactions, transitions=learner.transitions,
                                                realized_share=learner.interactions / max(1, self.interactions),
                                                raw_samples=[dict(mode=mode, opponent=id, count=count)
                                                             for (mode, id), count in learner.samples.items()])
                                for learner in self.learners})
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        replay_tmp.replace(replay)
        temporary.replace(path)
        return path
