"""Persistent game runners and per-device Stage 2 rollout collection."""
from __future__ import annotations

import errno
import itertools
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections import Counter, deque
from concurrent.futures import FIRST_EXCEPTION, wait
from dataclasses import dataclass, field
from multiprocessing.connection import wait as wait_pipes
from pathlib import Path


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    count = getattr(os, "process_cpu_count", os.cpu_count)
    return count() or 1


def cgroup_directories():
    root = Path("/sys/fs/cgroup")
    try:
        path = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                    if line.startswith("0::"))
        group = (root / path.lstrip("/")).resolve()
        if not group.is_relative_to(root):
            group = root
    except (OSError, StopIteration):
        group = root
    for directory in (group, *group.parents):
        if not directory.is_relative_to(root):
            break
        yield directory


def runner_budget():
    """Seed the search from the CPU budget, accounting for a Linux CPU quota."""
    cpus = available_cpus()
    for directory in cgroup_directories():
        try:
            quota, period = (directory / "cpu.max").read_text().split()
        except OSError:
            continue
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    return max(1, cpus - (cpus + 15) // 16)


def select_devices(value, cuda_count):
    if value == "auto":
        return [f"cuda:{i}" for i in range(cuda_count)] or ["cpu"]
    devices = []
    for item in value.split(","):
        item = item.strip()
        if item == "cpu":
            devices.append(item)
            continue
        index = item.removeprefix("cuda:")
        if not index.isdecimal() or int(index) >= cuda_count:
            raise ValueError(f"device {item!r} unavailable with {cuda_count} visible CUDA devices")
        devices.append(f"cuda:{int(index)}")
    if len(set(devices)) != len(devices):
        raise ValueError("provide each device once")
    return devices


def growth_memory_available(runners, additional):
    """Compare projected worker RSS to available memory on Linux."""
    if not runners or not Path("/proc/meminfo").is_file():
        return True
    try:
        pid = runners[0][1].pid
        pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
        worker_bytes = pages * os.sysconf("SC_PAGE_SIZE")
        free = next(int(line.split()[1]) * 1024 for line in
                    Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    except (OSError, ValueError, IndexError, StopIteration):
        return True
    for directory in cgroup_directories():
        try:
            limit = (directory / "memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((directory / "memory.current").read_text()))
        except (OSError, ValueError):
            continue
    return free >= (additional + 1) * worker_bytes


class RunnerTuner:
    """Compare steady-state decision rates while all devices have work."""

    def __init__(self, capacity, devices, settle_secs=10, sample_secs=20, *, limit=None):
        maximum = capacity // devices
        levels = (max(1, 3 * maximum // 4), maximum, max(1, maximum // 2))
        self.devices = devices
        self.limit = capacity if limit is None else limit
        self.refinements = 0
        self.candidates = tuple(dict.fromkeys(level * devices for level in levels))
        self.selected = self.target = self.candidates[0]
        self.settle_secs = settle_secs
        self.sample_secs = sample_secs
        self.remaining = deque()
        self.measurements = {}
        self.ready_since = None
        self.sample_start = None

    @property
    def tuning(self):
        return bool(self.remaining)

    def begin(self, round_idx):
        self.measurements = {}
        self.refinements = 2
        if (round_idx - 1) % 5 == 0:
            self.remaining = deque((self.selected, *(r for r in self.candidates
                                                     if r != self.selected and r <= self.limit)))
            if len(self.remaining) > 1 or self.selected < self.limit:
                self._try_next()
            else:
                self.remaining.clear()

    def _try_next(self):
        self.target = self.remaining[0]
        self.ready_since = self.sample_start = None

    def _refine(self):
        best = max(self.measurements, key=self.measurements.__getitem__) // self.devices
        levels = sorted(value // self.devices for value in self.measurements)
        index = levels.index(best)
        neighbors = []
        if index > 0 and best - levels[index - 1] > 1:
            neighbors.append(levels[index - 1])
        if index + 1 < len(levels) and levels[index + 1] - best > 1:
            neighbors.append(levels[index + 1])
        if neighbors:
            neighbor = max(neighbors, key=lambda level: self.measurements[level * self.devices])
            candidate = (best + neighbor) // 2
        elif index == 0 and best > 1:
            candidate = max(1, best // 2)
        else:
            return
        self.remaining.append(candidate * self.devices)
        self.refinements -= 1

    def _grow(self):
        highest = max(self.measurements)
        rate = self.measurements[highest]
        others = [value for count, value in self.measurements.items() if count != highest]
        if highest < self.limit and rate > 0 and (not others or rate >= 1.02 * max(others)):
            width = highest // self.devices
            step = max(1, (width + 3) // 4) * self.devices
            self.remaining.append(min(highest + step, self.limit))

    def observe(self, now, decisions, saturated, near_end):
        if not self.tuning:
            return None
        if near_end:
            self.finish()
            return f"selected {self.selected} runners before the rollout tail"
        if not saturated:
            self.ready_since = self.sample_start = None
            return None
        if self.ready_since is None:
            self.ready_since = now
        if now - self.ready_since < self.settle_secs:
            return None
        if self.sample_start is None:
            self.sample_start = now, decisions
            return None
        start, first = self.sample_start
        elapsed = now - start
        if elapsed < self.sample_secs:
            return None
        measured = self.remaining.popleft()
        rate = (decisions - first) / elapsed
        self.measurements[measured] = rate
        if not self.remaining:
            self._grow()
            if not self.remaining and self.refinements:
                self._refine()
        if self.remaining:
            self._try_next()
            next_step = f"testing {self.target} runners"
        else:
            self.finish()
            next_step = f"selected {self.selected} runners"
        return f"{measured} runners: {rate:,.0f} decisions/s over {elapsed:.0f}s; {next_step}"

    def finish(self):
        if self.measurements:
            self.selected = max(self.measurements, key=self.measurements.__getitem__)
        self.target = self.selected
        self.remaining.clear()


def run_runner(conn, decks, max_decisions):
    # The engine holds one battle pointer per process. No Torch import here.
    try:
        from ptcg.encode import encode_decision
        from ptcg.envs.cg_env import CGGame, NO_RESULT

        while (job := conn.recv()) is not None:
            matchup, game_idx = job
            seats = matchup if game_idx % 2 == 0 else matchup[::-1]
            with CGGame(*(decks[i] for i in seats), max_decisions=max_decisions) as game:
                obs = game.reset()
                decisions = 0
                winner = (obs.get("current") or {}).get("result", NO_RESULT)
                while obs.get("select") is not None:
                    if winner != NO_RESULT:
                        break
                    seat = obs["current"]["yourIndex"]
                    feats = encode_decision(obs)
                    feats["action"] = []
                    conn.send(("decision", (seat, seats[seat], feats)))
                    action = conn.recv()
                    try:
                        result = game.step(action)
                    except (ValueError, IndexError) as exc:
                        raise RuntimeError(
                            f"matchup {matchup} game {game_idx + 1} seat {seat}: "
                            f"engine rejected {action!r} "
                            f"(min={feats['min_count']}, max={feats['max_count']}, "
                            f"options={feats['n_opt']})"
                        ) from exc
                    obs, decisions, winner = result.obs, result.decisions, result.winner
                    if result.done:
                        break
            conn.send(("game", (matchup, seats, winner, decisions)))
    except EOFError:
        pass
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except OSError:
            pass
    finally:
        conn.close()


@dataclass
class Outcomes:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    stalls: int = 0
    unresolved: int = 0

    def merge(self, other):
        self.wins += other.wins
        self.losses += other.losses
        self.draws += other.draws
        self.stalls += other.stalls
        self.unresolved += other.unresolved

    def record(self, winner, seat):
        from ptcg.envs.cg_env import STALL

        if winner == seat:
            self.wins += 1
        elif winner == 1 - seat:
            self.losses += 1
        elif winner == 2:
            self.draws += 1
        elif winner == STALL:
            self.stalls += 1
        else:
            self.unresolved += 1

    def summary(self):
        games = self.wins + self.losses + self.draws + self.stalls + self.unresolved
        return dict(vars(self), games=games, reward_sum=self.wins - self.losses,
                    reward_mean=(self.wins - self.losses) / max(games, 1),
                    win_rate=self.wins / max(games, 1))


@dataclass
class Rollout:
    samples: dict = field(default_factory=dict)
    policies: dict = field(default_factory=dict)
    matchups: dict = field(default_factory=dict)
    batch_sizes: Counter = field(default_factory=Counter)
    games: int = 0
    decisions: int = 0
    requests: int = 0
    batches: int = 0
    inference_waves: int = 0
    active_runners: int = 0
    queued_games: int = 0
    peak_runners: int = 0
    stalls: int = 0
    draws: int = 0
    unresolved: int = 0
    inference_secs: float = 0.0
    forward_secs: float = 0.0
    collate_secs: float = 0.0
    pipe_wait_secs: float = 0.0
    pipe_io_secs: float = 0.0

    def finish_game(self, trajectory, matchup, seats, winner, decisions):
        from ptcg.envs.cg_env import STALL
        from ptcg.ppo import GAMMA

        self.games += 1
        self.decisions += decisions
        self.draws += winner == 2
        self.stalls += winner == STALL
        self.unresolved += winner not in (0, 1, 2, STALL)
        seat_a = seats.index(matchup[0])
        self.matchups.setdefault(matchup, Outcomes()).record(winner, seat_a)
        for seat, policy in enumerate(seats):
            self.policies.setdefault(policy, Outcomes()).record(winner, seat)

        # Lambda=1 Monte Carlo advantage, discounted per engine decision.
        # Stalls and unresolved results count as zero-reward terminals.
        reward = 1.0 if winner in (0, 1) else 0.0
        for seat, policy, sample in reversed(trajectory):
            ret = reward if seat == winner else -reward
            sample["ret"] = ret
            sample["adv"] = ret - sample["value"]
            reward *= GAMMA
        for _, policy, sample in trajectory:
            self.samples.setdefault(policy, []).append(sample)

    def live_inference_summary(self):
        requests, batches = self.requests, self.batches
        return dict(games=self.games, requests=requests, batches=batches,
                    inference_waves=self.inference_waves,
                    active_runners=self.active_runners, peak_runners=self.peak_runners,
                    mean_batch_size=round(requests / max(batches, 1), 3),
                    inference_secs=round(self.inference_secs, 3),
                    forward_and_transfer_secs=round(self.forward_secs, 3),
                    collate_secs=round(self.collate_secs, 3),
                    pipe_wait_secs=round(self.pipe_wait_secs, 3),
                    pipe_io_secs=round(self.pipe_io_secs, 3))

    def inference_summary(self):
        return dict(self.live_inference_summary(),
                    max_batch_size=max(self.batch_sizes, default=0),
                    batch_sizes=dict(sorted(self.batch_sizes.items())))


class League:
    def __init__(self, decks, devices, runners, games_per_matchup, max_decisions, batch_wait_ms,
                 *, runner_limit=None):
        self.decks = decks
        self.matchups = list(itertools.combinations(range(len(decks)), 2))
        self.runner_count = min(runners, len(self.matchups) * games_per_matchup)
        self.devices = devices[:min(self.runner_count, len(self.matchups))]
        self.runner_limit = self.runner_count if runner_limit is None else runner_limit
        self.set_active_runners(self.runner_count)
        self.games_per_matchup = games_per_matchup
        self.max_decisions = max_decisions
        self.batch_wait = batch_wait_ms / 1000
        self.runners = []
        self.context = mp.get_context("spawn")

    def set_active_runners(self, count):
        if not len(self.devices) <= count <= self.runner_limit:
            raise ValueError(f"invalid runner target: {count}")
        per_device, extra = divmod(count, len(self.devices))
        self.targets = tuple(per_device + (i < extra) for i in range(len(self.devices)))

    def _spawn_runner(self):
        parent, child = self.context.Pipe()
        try:
            proc = self.context.Process(target=run_runner, args=(child, self.decks, self.max_decisions))
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.runners.append((parent, proc))
        return parent

    def __enter__(self):
        try:
            for _ in range(sum(self.targets)):
                self._spawn_runner()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        for conn, _ in self.runners:
            conn.close()
        for _, proc in self.runners:
            proc.join(timeout=1)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            proc.close()
        self.runners.clear()

    def assign(self):
        connections = [deque() for _ in self.devices]
        for index, (conn, _) in enumerate(self.runners):
            connections[index % len(self.devices)].append(conn)
        return connections

    def _apply_trial(self, tuner, connections, on_tuning):
        additional = tuner.target - len(self.runners)
        if additional > 0 and not growth_memory_available(self.runners, additional):
            tuner.limit = len(self.runners) // len(self.devices) * len(self.devices)
            tuner.finish()
            self.set_active_runners(tuner.target)
            on_tuning(f"insufficient memory to grow the pool; continuing with {tuner.selected} runners")
            return
        try:
            while len(self.runners) < tuner.target:
                group = len(self.runners) % len(self.devices)
                connections[group].append(self._spawn_runner())
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.ENOSPC):
                raise
            tuner.limit = len(self.runners) // len(self.devices) * len(self.devices)
            tuner.finish()
            on_tuning(f"could not grow the runner pool ({exc}); continuing with {tuner.selected} runners")
        self.set_active_runners(tuner.target)

    def collect(self, executor, infer, progress, tuner=None, on_tuning=None, *,
                matchups=None, games_per_matchup=None):
        stop = threading.Event()
        matchups = deque(self.matchups if matchups is None else matchups)
        games_per_matchup = self.games_per_matchup if games_per_matchup is None else games_per_matchup
        rollouts = [Rollout() for _ in self.devices]
        connections = self.assign()
        futures = [
            executor.submit(self._collect_device, conns, matchups, games_per_matchup, infer, i, rollout, stop)
            for i, (conns, rollout) in enumerate(zip(connections, rollouts))
        ]
        pending = set(futures)
        progress_due = time.perf_counter() + 10
        try:
            while pending:
                timeout = 1 if tuner and tuner.tuning else max(0, progress_due - time.perf_counter())
                finished, pending = wait(pending, timeout=timeout, return_when=FIRST_EXCEPTION)
                for future in finished:
                    future.result()
                now = time.perf_counter()
                if pending and tuner and tuner.tuning:
                    active = tuple(r.active_runners for r in rollouts)
                    queued = len(matchups) * games_per_matchup + sum(r.queued_games for r in rollouts)
                    near_end = queued < sum(self.targets)
                    event = tuner.observe(now, sum(r.requests for r in rollouts),
                                          active == self.targets, near_end)
                    if event:
                        on_tuning(event)
                        self._apply_trial(tuner, connections, on_tuning)
                if pending and now >= progress_due:
                    progress(rollouts)
                    progress_due = now + 10
        except BaseException:
            stop.set()
            wait(futures)
            raise
        return rollouts

    def _collect_device(self, idle, matchups, games_per_matchup, infer, device_idx, rollout, stop):
        active = set()
        jobs = deque()
        trajectories = {}

        def dispatch():
            limit = self.targets[device_idx]
            while len(active) < limit:
                if not jobs:
                    try:
                        matchup = matchups.popleft()
                    except IndexError:
                        break
                    # Claim entire matchups atomically. Faster devices pull more
                    # work while their runners still share the same policies.
                    jobs.extend((matchup, idx) for idx in range(games_per_matchup))
                conn = idle.popleft()
                conn.send(jobs.popleft())
                active.add(conn)
                trajectories[conn] = []
            rollout.active_runners = len(active)
            rollout.peak_runners = max(rollout.peak_runners, len(active))
            rollout.queued_games = len(jobs)

        while not stop.is_set():
            dispatch()
            if not active:
                break
            wait_start = time.perf_counter()
            ready = wait_pipes(active, timeout=0.2)
            if not ready:
                rollout.pipe_wait_secs += time.perf_counter() - wait_start
                continue
            pending = active.difference(ready)
            # Bound coalescing latency without waiting for a slow runner.
            deadline = time.perf_counter() + self.batch_wait
            while pending and self.batch_wait:
                remaining = deadline - time.perf_counter()
                more = wait_pipes(pending, timeout=max(remaining, 0))
                ready.extend(more)
                pending.difference_update(more)
                if not more or remaining <= 0:
                    break
            rollout.pipe_wait_secs += time.perf_counter() - wait_start
            requests = {}
            for conn in ready:
                io_start = time.perf_counter()
                try:
                    kind, payload = conn.recv()
                except EOFError as exc:
                    raise RuntimeError(f"runner exited during rollout on {self.devices[device_idx]}") from exc
                rollout.pipe_io_secs += time.perf_counter() - io_start
                if kind == "decision":
                    seat, policy, feats = payload
                    requests.setdefault(policy, []).append((conn, seat, feats))
                elif kind == "game":
                    rollout.finish_game(trajectories.pop(conn), *payload)
                    active.remove(conn)
                    idle.append(conn)
                else:
                    raise RuntimeError(f"runner failed on {self.devices[device_idx]}:\n{payload}")
            dispatch()
            if not requests:
                continue
            start = time.perf_counter()
            results, forward_secs, collate_secs = infer(
                device_idx, {policy: [feats for _, _, feats in group]
                             for policy, group in requests.items()}
            )
            rollout.inference_secs += time.perf_counter() - start
            rollout.forward_secs += forward_secs
            rollout.collate_secs += collate_secs
            rollout.inference_waves += 1
            for policy, group in requests.items():
                actions, values, logps = results[policy]
                rollout.batch_sizes[len(group)] += 1
                rollout.batches += 1
                rollout.requests += len(group)
                io_start = time.perf_counter()
                for (conn, seat, feats), action, value, logp in zip(group, actions, values, logps):
                    conn.send(action)
                    feats.update(action=action, value=value, old_logp=logp)
                    trajectories[conn].append((seat, policy, feats))
                rollout.pipe_io_secs += time.perf_counter() - io_start
