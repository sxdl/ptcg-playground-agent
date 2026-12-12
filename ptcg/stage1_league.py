"""Stage One league policy versions, matchmaking, and matchup statistics."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet


MAIN = "main"
MAIN_EXPLOITER = "main_exploiter"
LEAGUE_EXPLOITER = "league_exploiter"


@dataclass(frozen=True)
class Version:
    id: str
    kind: str
    role: str
    learner: str
    generation: int
    update: int
    digest: str | None

    @property
    def lineage(self):
        if self.kind in ("live", "published"):
            return f"{self.kind}:{self.learner}:{self.generation}"
        return self.id


@contextmanager
def run_writer(directory):
    """Exclude concurrent writers and release the lock even when a process exits."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "league.lock").open("a+b") as file:
        file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"another process is writing the league run at {directory}") from exc
        yield


def save_checkpoint(path, payload):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_policy(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"expected a {CHECKPOINT_FORMAT} checkpoint at {path}")
    return dict(format=CHECKPOINT_FORMAT, model_config=data["model_config"], model=data["model"],
                history_events=data.get("history_events", data.get("args", {}).get("history_events", 128)),
                iter=data.get("iter", 0))


def policy_digest(payload):
    signature = json.dumps([payload["model_config"], payload["history_events"]], sort_keys=True)
    digest = sha256(signature.encode("utf-8"))
    for key, tensor in sorted(payload["model"].items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(repr((key, tuple(tensor.shape), str(tensor.dtype))).encode("utf-8"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


class SnapshotStore:
    def __init__(self, directory, device, cache_size):
        self.directory = directory
        directory.mkdir(exist_ok=True, parents=True)
        self.device, self.cache_size = device, cache_size
        self.cache = OrderedDict()
        self.metadata = {}

    def path(self, version):
        return self.directory / f"{version.digest}.pt"

    def register(self, payload, *, id, kind, role, learner="", generation=0, update=0):
        version = Version(id, kind, role, learner, generation, update, policy_digest(payload))
        path = self.path(version)
        if not path.exists():
            save_checkpoint(path, payload)
        self.metadata[version.digest] = (ModelConfig(**payload["model_config"]), payload["history_events"])
        return version

    def settings(self, version):
        if version.digest not in self.metadata:
            data = read_policy(self.path(version))
            self.metadata[version.digest] = (ModelConfig(**data["model_config"]), data["history_events"])
        return self.metadata[version.digest]

    def get(self, version):
        key = version.digest
        if key is None:
            raise ValueError(f"{version.id} is not a stored policy")
        if key not in self.cache:
            data = read_policy(self.path(version))
            config = ModelConfig(**data["model_config"])
            self.metadata[key] = (config, data["history_events"])
            with torch.random.fork_rng(devices=[]):
                model = StageOneNet(config)
            model.load_state_dict(data["model"], strict=True)
            self.cache[key] = model.to(self.device).eval().requires_grad_(False)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


@dataclass
class MatchStats:
    points: float = 0
    effective_n: float = 0
    games: int = 0
    updated_at: int = 0
    last_versions: tuple = ()

    def add(self, points, games, tick, versions, half_life=None):
        factor = self.decay(tick, half_life)
        self.points = self.points * factor + points
        self.effective_n = self.effective_n * factor + games
        self.games += games
        self.updated_at = tick
        self.last_versions = versions

    def decay(self, tick, half_life):
        return 1.0 if half_life is None else 2 ** (-(tick - self.updated_at) / half_life)


class Payoff:
    """Keep immutable-policy results separate from decayed live observations."""

    def __init__(self, half_life=50, prior=4, min_effective=4, state=None):
        self.half_life, self.prior, self.min_effective = half_life, prior, min_effective
        for name in ("static", "dynamic", "independent"):
            rows = (state or {}).get(name, [])
            setattr(self, name, {tuple(key): MatchStats(**stats) for key, stats in rows})

    def state(self):
        return {name: [(key, asdict(stats)) for key, stats in getattr(self, name).items()]
                for name in ("static", "dynamic", "independent")}

    def record(self, a, b, points, games, tick, *, independent=False, historical_alias=None):
        if not games:
            return
        if not 0 <= points <= games:
            raise ValueError("match points must be between zero and the game count")
        if independent:
            self.independent[(a.id, b.id)] = MatchStats(points, games, games, tick, (a.id, b.id))
        if a.kind == b.kind == "historical" or historical_alias is not None:
            first = historical_alias or a
            self._add(self.static, first.id, b.id, points, games, tick, (first.id, b.id))
        if a.kind in ("live", "published") or b.kind in ("live", "published"):
            self._add(self.dynamic, a.lineage, b.lineage, points, games, tick, (a.id, b.id), self.half_life)

    @staticmethod
    def _add(table, a, b, points, games, tick, versions, half_life=None):
        if a == b:
            return
        if a > b:
            a, b, points, versions = b, a, games - points, versions[::-1]
        table.setdefault((a, b), MatchStats()).add(points, games, tick, versions, half_life)

    @staticmethod
    def lookup(table, a, b):
        row = table.get((min(a, b), max(a, b)))
        return row, a > b

    def estimate(self, a, b, tick, origin=None):
        row, reverse = self.lookup(self.dynamic, a.lineage, b.lineage)
        factor = row.decay(tick, self.half_life) if row else 0
        if row is None or row.effective_n * factor < self.min_effective:
            if origin is not None:
                frozen, swap = self.lookup(self.static, origin.id, b.id)
                if frozen is not None:
                    row, reverse, factor = frozen, swap, 1
        if row is None:
            return 0.5, False
        n = row.effective_n * factor
        if n < self.min_effective:
            return 0.5, False
        points = (row.effective_n - row.points if reverse else row.points) * factor
        return (points + 0.5 * self.prior) / (n + self.prior), True

    def clear_generation(self, learner, generation):
        lineages = {f"{kind}:{learner}:{generation}" for kind in ("live", "published")}
        self.dynamic = {key: row for key, row in self.dynamic.items() if lineages.isdisjoint(key)}


def pfsp_probabilities(rates, measured, mode, smoothing=0.01, exploration=0.1):
    if not len(rates):
        return np.empty(0)
    w = np.asarray(rates, dtype=float)
    known = np.asarray(measured, dtype=bool)
    w = np.where(known, w, 0.5)
    weights = {
        "squared": lambda: (1 - w) ** 2,
        "variance": lambda: w * (1 - w),
        "capped_linear": lambda: np.minimum(0.5, 1 - w),
        "uniform": lambda: np.ones_like(w),
    }[mode]() + smoothing
    probs = weights / weights.sum() if weights.any() else np.full(len(w), 1 / len(w))
    unknown = ~known
    if unknown.any():
        probs = (1 - exploration) * probs + exploration * unknown / unknown.sum()
    return probs


def choose_opponent(learner, latest, history, estimate, best, rng, config, *, self_play=None):
    def choose(pool, mode, label):
        if not pool:
            return fallback().id, label + "_fallback"
        rates, measured = zip(*(estimate(opponent) for opponent in pool))
        probs = pfsp_probabilities(rates, measured, mode, config.smoothing, config.exploration)
        return rng.choices(pool, weights=probs, k=1)[0].id, label

    def fallback():
        return self_play if learner.role == MAIN else latest

    mains = [op for op in history if op.role == MAIN]
    if learner.role == MAIN:
        draw = rng.random()
        if draw < config.main_self_play:
            return self_play.id, "self_play"
        if draw < config.main_self_play + config.main_historical:
            return choose(history, "squared", "historical")
        candidates = []
        for opponent in history:
            rate, measured = estimate(opponent)
            if measured and ((opponent.role == MAIN_EXPLOITER and rate < config.verification_strong)
                             or (opponent.role == MAIN and rate < config.verification_forgotten
                                 and best.get(opponent.id, 0) - rate >= config.verification_drop)):
                candidates.append(opponent)
        return choose(candidates, "squared", "verification")
    if learner.role == MAIN_EXPLOITER:
        rate, measured = estimate(latest)
        if measured and rate < config.exploiter_weak and rng.random() < 0.5:
            return choose(mains, "variance", "historical_main")
        return latest.id, "latest_main"
    return choose(history, "capped_linear", "league_history")


def score(result, seat):
    if result == 2:
        return 0.5
    return float(result == seat) if result in (0, 1) else None


def import_round_robin(path, aliases, payoff):
    """Import block JSONL or a compact export of completed matchup counts."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["matches"]:
            wins, draws, losses = (row[key] for key in ("wins", "draws", "losses"))
            if any(type(count) is not int or count < 0 for count in (wins, draws, losses)):
                raise ValueError(f"invalid Round Robin counts for {row['a']} vs {row['b']}")
            a, b = aliases.get(str(row["a"])), aliases.get(str(row["b"]))
            if a is not None and b is not None:
                payoff.record(a, b, wins + 0.5 * draws, wins + draws + losses, 0)
        return data["blocks"]
    blocks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            blocks[entry["block"]] = entry["games"]
    for games in blocks.values():
        for row in games:
            a, b = aliases.get(str(row["a"])), aliases.get(str(row["b"]))
            points = score(row["result"], row["candidate_seat"])
            if a is not None and b is not None and points is not None:
                payoff.record(a, b, points, 1, 0)
    return len(blocks)


def budget_choice(learners, shares, quantum):
    """Schedule the largest deficit against the budget after the next window."""
    next_total = sum(learner.interactions for learner in learners) + quantum
    return max(learners, key=lambda learner: next_total * shares[learner.id] - learner.interactions)
