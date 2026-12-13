"""Fixed-policy evaluation and head-to-head reporting for Stage One."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .stage1_encode import VisibleHistory, encode_decision


def fingerprint(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha256(source)


def _sha256(source):
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def freeze_panel(source, directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "panel.json"
    if target.exists():
        return read_panel(target, frozen=True)
    panel = read_panel(source)
    run = directory.parent.resolve()
    archive = run / "checkpoints"
    current_artifacts = [*archive.glob("iter_*.pt"), run / "ckpt_latest.pt"]
    checkpoints = [Path(opponent["checkpoint"]) for opponent in panel["opponents"] if "checkpoint" in opponent]
    sizes = {path.stat().st_size for path in checkpoints}
    current_hashes = {fingerprint(path) for path in current_artifacts if path.is_file() and path.stat().st_size in sizes}
    for path in checkpoints:
        if path.is_relative_to(archive) or path == run / "ckpt_latest.pt" or fingerprint(path) in current_hashes:
            raise ValueError(f"evaluation opponent is a checkpoint of the current training run: {path}")
    for index, opponent in enumerate(panel["opponents"]):
        if "checkpoint" in opponent:
            path = Path(opponent["checkpoint"])
            copy = directory / f"opponent_{index:03d}.pt"
            shutil.copyfile(path, copy)
            opponent.update(checkpoint=copy.name, sha256=fingerprint(copy))
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(panel, indent=2), encoding="utf-8")
    temporary.replace(target)
    return read_panel(target, frozen=True)


def read_panel(path, frozen=False):
    path = Path(path)
    panel = json.loads(path.read_text(encoding="utf-8"))
    panel.setdefault("seed", 0)
    panel.setdefault("inference", "greedy")
    panel.setdefault("blocks_per_deck", 1)
    panel.setdefault("max_decisions", 1000)
    if (panel["inference"] not in ("greedy", "stochastic") or panel["blocks_per_deck"] < 1
            or panel["max_decisions"] < 1 or panel["seed"] < 0):
        raise ValueError("invalid evaluation schedule")
    _validate_decks(panel["candidate_decks"])
    if not panel["opponents"] or len({op["id"] for op in panel["opponents"]}) != len(panel["opponents"]):
        raise ValueError("evaluation requires uniquely named opponents")
    for opponent in panel["opponents"]:
        _validate_decks(opponent["decks"])
        if "checkpoint" in opponent:
            checkpoint = (path.parent / opponent["checkpoint"]).resolve()
            if (frozen or "sha256" in opponent) and fingerprint(checkpoint) != opponent["sha256"]:
                raise ValueError(f"frozen evaluation checkpoint changed: {checkpoint}")
            opponent["checkpoint"] = str(checkpoint)
        elif opponent.get("builtin") != "random":
            raise ValueError(f"unknown evaluation policy: {opponent['id']}")
        if not math.isfinite(opponent.get("elo", 1500)):
            raise ValueError(f"invalid evaluation Elo: {opponent['id']}")
    return panel


def _validate_decks(decks):
    if not decks or len({d["id"] for d in decks}) != len(decks):
        raise ValueError("evaluation requires uniquely named decks")
    for deck in decks:
        if len(deck["cards"]) != 60 or any(type(i) is not int or i <= 0 for i in deck["cards"]):
            raise ValueError(f"invalid evaluation deck: {deck['id']}")
        if not math.isfinite(deck.get("weight", 1)) or deck.get("weight", 1) <= 0:
            raise ValueError(f"invalid evaluation deck weight: {deck['id']}")


class EvaluationPolicy:
    def __init__(self, model=None, device="cpu", history_events=128, legacy=False):
        self.model, self.device, self.history_events, self.legacy = model, device, history_events, legacy

    @classmethod
    def load(cls, path, device):
        import torch

        from .model import PolicyValueNet
        from .stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet

        payload = torch.load(path, map_location="cpu", weights_only=True)
        current = payload.get("format") == CHECKPOINT_FORMAT
        if "format" in payload and not current:
            raise ValueError(f"unsupported policy checkpoint format: {path}")
        model = StageOneNet(ModelConfig(**payload["model_config"])) if current else PolicyValueNet()
        model.load_state_dict(payload.get("model", payload), strict=True)
        history_events = payload.get("history_events", payload.get("args", {}).get("history_events", 128))
        return cls(model.to(device).eval().requires_grad_(False), device, history_events, legacy=not current)

    def act(self, obs, deck, history, rng, deterministic):
        sel = obs["select"]
        if self.model is None or self.legacy:
            from .stage1_actions import sample_selection
        if self.model is None:
            scores = np.zeros(len(sel["option"]) + 1)
            return sample_selection(scores, sel["minCount"], sel["maxCount"], rng)[0]
        if self.legacy:
            import torch

            from .encode import encode_decision as legacy_encode

            encoded = legacy_encode(obs)
            batch = {k: v.to(self.device) for k, v in self.model.collate_inputs([encoded]).items()}
            with torch.inference_mode():
                logits, _, _ = self.model(batch)
            # Frozen legacy weights use the same legal selection interface with a fixed STOP score.
            scores = np.append(logits[0, :int(encoded["n_opt"])].cpu().numpy(), 0)
            return sample_selection(scores, sel["minCount"], sel["maxCount"], rng, deterministic)[0]
        encoded = encode_decision(obs, deck, history)
        return self.model.infer([encoded], self.device, rng, deterministic)[0][0]


def decision_record(obs, action):
    return dict(seat=obs["current"]["yourIndex"], turn=obs["current"]["turn"],
                observation={key: obs[key] for key in ("current", "select", "logs") if key in obs},
                action=[int(i) for i in action])


def play(candidate, opponent, candidate_deck, opponent_deck, *, seat, first, seed, deterministic, max_decisions,
         replay_sink=None, per_seat_history=False):
    from .envs.cg_env import CGGame

    policies = (candidate, opponent) if seat == 0 else (opponent, candidate)
    decks = (candidate_deck, opponent_deck) if seat == 0 else (opponent_deck, candidate_deck)
    histories = [VisibleHistory(policy.history_events) for policy in policies]
    seeds = np.random.SeedSequence(seed).spawn(2)
    rngs = [np.random.default_rng(seeds[int(i != seat)]) for i in range(2)]
    trace = []

    def emit(reason, result):
        if replay_sink is not None:
            replay_sink(dict(reason=reason, result=result, candidate_seat=seat, first=first, seed=seed,
                             decks=decks, decisions=trace))

    def step(game, obs, action):
        if replay_sink is not None:
            trace.append(decision_record(obs, action))
        try:
            return game.step(action)
        except (IndexError, ValueError):
            emit("engine_rejected_action", None)
            raise

    with CGGame(*decks, max_decisions=max_decisions) as game:
        obs = game.reset()
        if obs["select"]["context"] != 41 or obs["current"]["yourIndex"] != 0:
            raise RuntimeError("unexpected engine opening choice; cannot balance first player")
        if per_seat_history:
            histories[0].observe(obs)
        outcome = step(game, obs, [first])
        if outcome.obs["current"]["firstPlayer"] != first:
            raise RuntimeError("engine did not honor requested first player")
        while not outcome.done:
            obs = outcome.obs
            actor = outcome.current_player
            for history in ([histories[actor]] if per_seat_history else histories):
                history.observe(obs)
            action = policies[actor].act(obs, decks[actor], histories[actor], rngs[actor], deterministic)
            outcome = step(game, obs, action)
        if outcome.winner not in (0, 1, 2):
            emit("decision_limit" if outcome.winner == -2 else "no_successor", outcome.winner)
        return dict(result=outcome.winner, decisions=outcome.decisions, candidate_seat=seat,
                    candidate_first=first == seat, seed=seed)


def evaluate(candidate, panel, opponents, *, log_path=None):
    rows = []
    deterministic = panel["inference"] == "greedy"
    for deck_index, deck in enumerate(panel["candidate_decks"]):
        for opponent_index, entry in enumerate(panel["opponents"]):
            weights = np.asarray([d.get("weight", 1) for d in entry["decks"]], dtype=float)
            for block in range(panel["blocks_per_deck"]):
                sequence = np.random.SeedSequence([panel["seed"], deck_index, opponent_index, block])
                rng = np.random.default_rng(sequence)
                other = entry["decks"][rng.choice(len(weights), p=weights / weights.sum())]
                seed = int(rng.integers(2**32))
                for seat, first in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    result = play(candidate, opponents[entry["id"]], deck["cards"], other["cards"], seat=seat,
                                  first=first, seed=seed, deterministic=deterministic, max_decisions=panel["max_decisions"])
                    rows.append(dict(result, deck_id=deck["id"], opponent_id=entry["id"], opponent_deck_id=other["id"]))
    if log_path is not None:
        with Path(log_path).open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    ratings = {entry["id"]: entry.get("elo", 1500) for entry in panel["opponents"]}
    sections = defaultdict(list)
    matchups = defaultdict(list)
    for row in rows:
        sections[row["deck_id"]].append(row)
        matchups[(row["deck_id"], row["opponent_deck_id"], row["opponent_id"])].append(row)
    return (summarize(rows, ratings) | dict(
        decks={key: summarize(group, ratings) for key, group in sections.items()},
        matchup_win_rates=[dict(deck_id=key[0], opponent_deck_id=key[1], opponent_id=key[2],
                                **summarize(group, ratings)) for key, group in sorted(matchups.items())]))


def summarize(rows, ratings):
    completed = [row for row in rows if row["result"] in (0, 1, 2)]
    wins = sum(row["result"] == row["candidate_seat"] for row in completed)
    draws = sum(row["result"] == 2 for row in completed)
    elo = None
    if completed:
        # A neutral two-game prior keeps ratings finite for perfect records.
        observed = wins + 0.5 * draws + 1
        opponents = [ratings[row["opponent_id"]] for row in completed] + [1500, 1500]
        lo, hi = min(opponents) - 4000, max(opponents) + 4000
        for _ in range(48):
            mid = (lo + hi) / 2
            expected = sum(1 / (1 + 10 ** max(-100, min(100, (rating - mid) / 400))) for rating in opponents)
            lo, hi = (mid, hi) if expected < observed else (lo, mid)
        elo = (lo + hi) / 2
    return dict(evaluation_games=len(rows), evaluation_completed_games=len(completed),
                evaluation_win_rate=wins / len(completed) if completed else None, evaluation_draws=draws,
                evaluation_wins=wins, evaluation_elo=elo,
                average_game_length=sum(row["decisions"] for row in rows) / len(rows),
                stall_rate=sum(row["result"] == -2 for row in rows) / len(rows))


def load_opponents(panel, device):
    return {entry["id"]: EvaluationPolicy.load(entry["checkpoint"], device) if "checkpoint" in entry
            else EvaluationPolicy() for entry in panel["opponents"]}
