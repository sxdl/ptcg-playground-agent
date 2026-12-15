"""Stage One rollout windows. Every transition has a known successor or outcome."""
from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import wait
import random
import time

import numpy as np

from .stage1_encode import VisibleHistory, encode_decision
from .stage1_metrics import TokenProfile


def _attention_cells(requests):
    tokens = max(len(request["token_feat"]) for request in requests)
    options = max(len(request["opt_feat"]) for request in requests)
    return len(requests) * (tokens + options) ** 2


def _worker(conn, max_decisions, history_events, per_seat_history=False, capture_replay=False):
    from .envs.cg_env import CGGame
    if capture_replay:
        from .stage1_eval import decision_record

    game = None
    try:
        while True:
            command, payload = conn.recv()
            if command == "close":
                break
            if command == "start":
                if game is not None:
                    game.close()
                game = CGGame(*payload, max_decisions=max_decisions)
                decks = payload
                histories = [VisibleHistory(history_events) for _ in range(2 if per_seat_history else 1)]
                trace = []
                try:
                    obs = game.reset()
                except RuntimeError as exc:
                    conn.send((None, {"reason": "deck_rejected", "error": str(exc)}))
                    continue
                result, decisions = -1, 0
            else:
                if capture_replay:
                    trace.append(decision_record(obs, payload))
                try:
                    step = game.step(payload)
                except (IndexError, ValueError) as exc:
                    finish = dict(reason="engine_rejected_action", error=repr(exc))
                    if capture_replay:
                        finish["replay"] = dict(decks=decks, decisions=trace)
                    conn.send((None, finish))
                    continue
                obs, result, decisions = step.obs, step.winner, step.decisions
            current = obs.get("current") or {}
            request = None
            if obs.get("select") is not None and result not in (0, 1, 2):
                history = histories[int(current["yourIndex"])] if per_seat_history else histories[0]
                history.observe(obs)
                request = encode_decision(obs, decks[current["yourIndex"]], history)
                request["seat"] = int(current["yourIndex"])
            finish = None
            if result in (0, 1, 2):
                finish = dict(terminated=True, result=result, decisions=decisions, reason="terminal")
            elif result == -2 or request is None:
                finish = dict(terminated=False, result=None, decisions=decisions,
                              reason="decision_limit" if result == -2 else "no_successor")
                if capture_replay:
                    finish["replay"] = dict(decks=decks, decisions=trace)
            conn.send((request, finish))
    except EOFError:
        pass
    finally:
        if game is not None:
            game.close()
        conn.close()


class RolloutCollector:
    WORKER_TIMEOUT = 120.0

    def __init__(self, n_workers, max_decisions, seed, sampler, history_events=128, opponents=None, profile=False,
                 *, rank=0, world=1, per_seat_history=False, capture_replay=False, mirror_probability=0.0):
        self.ctx = mp.get_context("spawn")
        self.rng = random.Random(seed)
        self.action_rng = np.random.default_rng(seed)
        self.max_decisions, self.sampler = max_decisions, sampler
        self.history_events = history_events
        self.per_seat_history = per_seat_history
        self.capture_replay = capture_replay
        self.mirror_probability = mirror_probability
        self.opponents = opponents
        self.profile = profile
        self.next_gid, self.gid_stride = rank, world
        self.offset = 0
        self.slots = [self._spawn() for _ in range(n_workers)]

    def _spawn(self):
        parent, child = self.ctx.Pipe()
        proc = self.ctx.Process(target=_worker, args=(child, self.max_decisions, self.history_events,
                                                      self.per_seat_history, self.capture_replay), daemon=True)
        proc.start()
        child.close()
        return dict(conn=parent, proc=proc, request=None, decisions=0)

    @staticmethod
    def _stop(slot):
        proc, conn = slot["proc"], slot["conn"]
        try:
            conn.send(("close", None))
        except OSError:
            pass
        conn.close()
        proc.join(timeout=0.3)
        if proc.is_alive():
            proc.terminate()
            proc.join()

    def close(self):
        for slot in self.slots:
            self._stop(slot)

    def _exchange(self, commands):
        if not commands:
            return {}
        started = time.perf_counter()
        pending = {self.slots[i]["conn"]: i for i in commands}
        responses = {}
        for conn, i in list(pending.items()):
            try:
                conn.send(commands[i])
            except OSError:
                responses[i] = (None, None)
                del pending[conn]
        deadline = time.monotonic() + self.WORKER_TIMEOUT
        while pending:
            ready = wait(list(pending), timeout=max(0, deadline - time.monotonic()))
            if not ready:
                break
            for conn in ready:
                i = pending.pop(conn)
                try:
                    responses[i] = conn.recv()
                except OSError:
                    responses[i] = (None, None)
                except EOFError:
                    responses[i] = (None, None)
        responses.update({i: (None, None) for i in pending.values()})
        self.diagnostics["worker_wait_seconds"] += time.perf_counter() - started
        self.diagnostics["worker_commands"] += len(commands)
        self.diagnostics["worker_exchange_failures"] += sum(request is None and finish is None
                                                           for request, finish in responses.values())
        return responses

    def _start(self, indices):
        pending = indices
        for _ in range(30):
            commands = {}
            for i in pending:
                opponent = (self.opponents.choose(getattr(self, "match_rng", self.rng))
                            if self.opponents is not None else None)
                learner = self.rng.randrange(2)
                if self.mirror_probability and self.rng.random() < self.mirror_probability:
                    pair = [self.sampler.draw(self.rng, True)] * 2
                else:
                    pair = [self.sampler.draw(self.rng, learner == seat) for seat in range(2)]
                self.slots[i].update(gid=self.next_gid, decisions=0, opponent=opponent, learner=learner,
                                     deck_ids=tuple(deck["id"] for deck in pair))
                self.next_gid += self.gid_stride
                commands[i] = ("start", tuple(deck["cards"] for deck in pair))
            pending = []
            for i, (request, finish) in self._exchange(commands).items():
                if finish is None and request is not None:
                    self.slots[i]["request"] = request
                else:
                    pending.append(i)
                    if finish is None:
                        self._stop(self.slots[i])
                        self.slots[i] = self._spawn()
                    else:
                        self.diagnostics["deck_rejections"] += finish["reason"] == "deck_rejected"
                        print(f"[rollout] start failed: {finish}", flush=True)
            if not pending:
                return
        raise RuntimeError("could not start legal Stage One games after 30 attempts")

    def discard_games(self):
        """Start fresh in every worker at the next window."""
        for slot in self.slots:
            slot["request"] = None

    def collect(self, net, device, target_samples, *, interaction_budget=None, replay_sink=None,
                batch_opponent_values=False, self_play_id=None):
        samples, finishes, tails = [], [], {}
        self.diagnostics = dict(worker_wait_seconds=0.0, worker_commands=0, worker_exchange_failures=0, deck_rejections=0)
        tokens = TokenProfile() if self.profile else None
        learned = 0
        self.interactions = 0
        failures = 0
        while learned < target_samples and (interaction_budget is None or self.interactions < interaction_budget):
            size = min(len(self.slots), target_samples - learned)
            if interaction_budget is not None:
                size = min(size, interaction_budget - self.interactions)
            indices = [(self.offset + j) % len(self.slots) for j in range(size)]
            self.offset = (self.offset + size) % len(self.slots)
            self._start([i for i in indices if self.slots[i]["request"] is None])
            groups = {}
            for i in indices:
                slot = self.slots[i]
                # This window's self-play snapshot equals net until the PPO update.
                # Only the exact self-play ID may contribute a second seat.
                key = slot["opponent"]
                if key == self_play_id or slot["learner"] == slot["request"]["seat"]:
                    key = None
                groups.setdefault(key, []).append(i)
            inferences, on_policy = {}, set(groups.get(None, ()))
            opponent_values = {}
            if batch_opponent_values and len(groups) - (None in groups) > 1:
                opponent_indices = [i for i in indices if i not in on_policy]
                requests = [self.slots[i]["request"] for i in opponent_indices]
                separate_cells = sum(_attention_cells([self.slots[i]["request"] for i in group])
                                     for key, group in groups.items() if key is not None)
                # Attention runs over padded tokens and options. Keep the
                # smaller batches when merging would add substantial padding.
                if _attention_cells(requests) <= 1.1 * separate_cells:
                    if tokens is not None:
                        tokens.observe(requests)
                    values = net.infer(requests, device, self.action_rng, values_only=True)
                    opponent_values = dict(zip(opponent_indices, values))
            for key, group in groups.items():
                requests = [self.slots[i]["request"] for i in group]
                if tokens is not None:
                    tokens.observe(requests)
                actor = net if key is None else self.opponents.get(key)
                rng = self.action_rng if key is None else getattr(self, "opponent_rng", self.action_rng)
                results = actor.infer(requests, device, rng)
                if key is not None:
                    # GAE crosses opponent actions using the main critic's legal observation.
                    if opponent_values:
                        values = [opponent_values[i] for i in group]
                    else:
                        if tokens is not None:
                            tokens.observe(requests)
                        values = net.infer(requests, device, self.action_rng, values_only=True)
                    results = [(action, value, logp, ent, steps)
                               for (action, _, logp, ent, steps), value in zip(results, values)]
                inferences.update(zip(group, results))
            responses = self._exchange({i: ("step", inferences[i][0]) for i in indices})
            self.interactions += len(indices)
            for i in indices:
                slot = self.slots[i]
                gid = slot["gid"]
                request, finish = responses[i]
                before = slot["request"]
                action, value, logp, ent, ent_steps = inferences[i]
                deck_ids = slot["deck_ids"]
                both = slot["opponent"] is None or slot["opponent"] == self_play_id
                learner_decks = deck_ids if both else (deck_ids[slot["learner"]],)
                context = dict(gid=gid, historical_opponent=not both, deck_ids=deck_ids,
                               learner_decks=learner_decks, learner=slot["learner"])
                if interaction_budget is not None:
                    context["opponent_id"] = slot["opponent"]
                if replay_sink is not None and finish is not None and "replay" in finish:
                    replay_sink(dict(finish.pop("replay"), **context, reason=finish["reason"],
                                     error=finish.get("error")))
                if finish is not None and finish["reason"] == "engine_rejected_action":
                    raise RuntimeError(f"engine rejected legal selection {action}: {finish['error']}")
                if request is None and (finish is None or not finish["terminated"]):
                    # No verified successor for this action. The last verified state
                    # can still bootstrap earlier decisions in this window.
                    tails[gid] = before
                    finishes.append(dict(context, terminated=False, result=None, decisions=slot["decisions"],
                                         reason="worker_failure" if finish is None else finish["reason"]))
                    self._stop(slot)
                    self.slots[i] = self._spawn()
                    failures += 1
                    if failures > max(8, 2 * len(self.slots)):
                        raise RuntimeError("repeated engine failures in Stage One rollout")
                    continue
                if i in on_policy:
                    samples.append(dict(before, gid=gid, action=action, selection_length=len(action), value=value,
                                        old_logp=logp, normalized_entropy_sum=ent, entropy_steps=ent_steps,
                                        on_policy=True, deck_id=deck_ids[before["seat"]]))
                else:
                    samples.append(dict(gid=gid, seat=before["seat"], value=value, on_policy=False))
                learned += i in on_policy
                slot["decisions"] += 1
                slot["request"] = request if finish is None else None
                if finish is not None:
                    finishes.append(dict(finish, **context))
                if request is None:
                    tails.pop(gid, None)
                else:
                    tails[gid] = request
        # Only trajectories collected in this window need values. The successor
        # requests remain waiting for the next rollout version to act on them.
        active = {sample["gid"] for sample in samples}
        tails = {gid: request for gid, request in tails.items() if gid in active}
        if tokens is not None and tails:
            tokens.observe(list(tails.values()))
        values = net.infer(list(tails.values()), device, self.action_rng, values_only=True) if tails else []
        bootstrap = {gid: (request["seat"], value) for (gid, request), value in zip(tails.items(), values)}
        self.token_profile = tokens
        return samples, finishes, bootstrap
