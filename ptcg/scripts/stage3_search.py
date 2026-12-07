"""Run a persistent, family-diverse Stage 3 search on one accelerator."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import json

from ptcg.decks import load_deck_pool, top_ladder_decks
from ptcg.stage3_decks import DeckProposals, deck_key


TRAIN = (0, 1, 2, 3, 5, 14, 17, 19)
SELECT = (6, 7, 8, 10, 13, 18, 22, 26)
HOLDOUT = (4, 9, 11, 12, 16, 20, 21, 29)
CALIBRATION = (2, 0, 19)
SCREEN = 65536
MID = 196608
FULL = 491520
OPERATORS = ("local", "cross", "explore")


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def weighted_score(rows, weights):
    total = sum(weights[int(row["opponent"])] for row in rows)
    score = variance = 0.0
    for row in rows:
        n = int(row["games"])
        w = weights[int(row["opponent"])] / total
        wins = int(row["wins"])
        score += w * wins / n
        p = (wins + .5) / (n + 1)
        variance += w * w * p * (1 - p) / n
    return score, math.sqrt(variance)


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Stopped(Exception):
    pass


class Search:
    def __init__(self, args, deck_ops, ladder):
        self.args = args
        self.root = args.run_dir.resolve()
        self.stop = self.root / "STOP"
        self.state_path = self.root / "search.json"
        self.deck_ops = deck_ops
        self.ladder = ladder
        self.weights = {i: max(1, d["matches"]) for i, d in enumerate(ladder)}
        spec = dict(opponent_round=args.opponent_round, init=str(args.init_ckpt.resolve()),
                    opponent_dir=str(args.opponent_dir.resolve()), train=TRAIN, select=SELECT,
                    holdout=HOLDOUT, screen=SCREEN, initial_full=FULL, seed=args.seed)
        spec = json.loads(json.dumps(spec))
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.state["config"] != spec:
                raise ValueError("search settings differ from the persisted run")
        else:
            self.state = dict(config=spec, generation=0, budget=FULL, seeds=[],
                              candidates={}, queue=[], promotions=[], finalists=[],
                              calibrated=False, champion=None, failures={})
            self.save()

    def save(self):
        atomic_json(self.state_path, self.state)

    def interrupted(self):
        if self.stop.exists():
            raise Stopped()

    def register(self, cards, origin, parents=(), *, persist=True):
        key = deck_key(cards)
        if key not in self.state["candidates"]:
            path = self.root / "decks" / f"{key}.csv"
            path.parent.mkdir(exist_ok=True)
            path.write_text(",".join(map(str, sorted(cards))) + "\n", encoding="utf-8")
            self.state["candidates"][key] = dict(family=self.deck_ops.family(cards), cards=sorted(cards),
                                                   origin=origin, parents=list(parents))
            if persist:
                self.save()
        return key

    def trial_dir(self, key):
        return self.root / "trials" / key

    def score(self, directory, budget, expected):
        rows = [row for row in read_rows(directory / "matchups.csv")
                if int(row["learner_decisions"]) == budget]
        ids = [int(row["opponent"]) for row in rows]
        if not rows or len(ids) != len(expected) or set(ids) != set(expected):
            return None
        rate, se = weighted_score(rows, self.weights)
        return dict(win_rate=rate, standard_error=se, games=sum(int(row["games"]) for row in rows),
                    unresolved=sum(int(row["unresolved"]) for row in rows),
                    stalls=sum(int(row["stalls"]) for row in rows))

    def run_pilot(self, key, directory, budgets, opponents=SELECT, checkpoint=None, games=24):
        self.interrupted()
        if self.score(directory, budgets[-1], opponents) and (directory / f"learner_{budgets[-1]}.pt").is_file():
            return
        directory.mkdir(parents=True, exist_ok=True)
        train = TRAIN if checkpoint is None else ()
        command = [
            sys.executable, "-m", "ptcg.scripts.stage3_pilot",
            "--init-ckpt", str(checkpoint or self.args.init_ckpt.resolve()),
            "--opponent-dir", str(self.args.opponent_dir.resolve()), "--opponent-round", str(self.args.opponent_round),
            "--deck-file", str(self.root / "decks" / f"{key}.csv"),
            "--train-opponents", ",".join(map(str, train)), "--eval-opponents", ",".join(map(str, opponents)),
            "--budgets", ",".join(map(str, budgets)), "--samples-per-update", "8192",
            "--train-games", "12", "--eval-games", str(games), "--seed", str(self.args.seed),
            "--device", self.args.device, "--runners", str(self.args.runners), "--run-dir", str(directory), "--resume",
        ]
        print(f"START {key} | budget {budgets[-1]:,} | {directory.name}", flush=True)
        log_path = directory / "console.log"
        with log_path.open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    self.interrupted()
                    time.sleep(4)
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
        if process.returncode:
            details = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-16:]
            error = "\n".join(details)
            if "engine rejected deck" in error or "engine rejected [" in error or "unusable PPO update" in error:
                self.state["failures"][key] = error
                self.save()
                print(f"FAILED candidate {key} | {details[-1] if details else process.returncode}", flush=True)
                return
            raise RuntimeError(f"pilot exit {process.returncode}: {error}")
        if not self.score(directory, budgets[-1], opponents):
            raise RuntimeError(f"pilot exited without complete evaluation: {directory}")
        print(f"DONE {key} | {self.score(directory, budgets[-1], opponents)['win_rate']:.2%}", flush=True)

    def calibrate(self):
        external = self.root / "calibration" / "policy_02"
        status = self.root / "calibration" / "02.exit"
        pid_path = status.with_suffix(".pid")
        if pid_path.exists() and not status.exists():
            print("Waiting for the R100 calibration already running on the GPU", flush=True)
            while not status.exists() and self.external_calibration_pid():
                self.interrupted()
                time.sleep(8)
        if pid_path.exists() and status.exists() and int(status.read_text()) != 0:
            print("External calibration did not finish; using a resumable replacement if needed", flush=True)
        for policy in CALIBRATION:
            key = self.register(self.ladder[policy]["cards"], "baseline")
            if key not in self.state["seeds"]:
                self.state["seeds"].append(key)
                self.save()
            existing = self.score(external, FULL, SELECT) if policy == 2 else None
            directory = external if existing else self.trial_dir(key)
            if not existing:
                self.run_pilot(key, directory, [SCREEN, MID, FULL])
            if key in self.state["failures"]:
                continue
            entry = self.state["candidates"][key]
            for budget in (SCREEN, MID, FULL):
                entry[str(budget)] = self.score(directory, budget, SELECT)
            if self.still_improving(entry.get(str(MID)), entry.get(str(FULL))):
                self.state["budget"] = max(self.state["budget"], FULL * 2)
            entry["training_dir"] = str(directory)
            self.save()
        self.state["calibrated"] = True
        self.save()
        print(f"Calibration complete | initial full budget {self.state['budget']:,} learner decisions", flush=True)

    def external_calibration_pid(self):
        try:
            pid = int((self.root / "calibration" / "02.pid").read_text())
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except (OSError, ValueError):
            return None
        return pid if b"calibration/02.sh" in command else None

    def stop_external_calibration(self):
        pid = self.external_calibration_pid()
        if not pid:
            return
        pending = [pid]
        descendants = []
        while pending:
            parent = pending.pop()
            descendants.append(parent)
            children = Path(f"/proc/{parent}/task/{parent}/children")
            try:
                pending.extend(map(int, children.read_text().split()))
            except OSError:
                pass
        for item in reversed(descendants):
            try:
                os.kill(item, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def wave(self):
        rng = random.Random(self.args.seed + self.state["generation"])
        self.deck_ops.rng = rng
        archive = self.state["candidates"]
        prior = self.state["seeds"]
        by_family = {}
        for key, entry in archive.items():
            if key in self.state["failures"]:
                continue
            if not entry.get(str(SCREEN)) and key not in prior:
                continue
            family = entry["family"]
            rate = (entry.get(str(SCREEN)) or {}).get("win_rate", 0.0)
            incumbent = by_family.get(family)
            if incumbent is None or rate > incumbent[0]:
                by_family[family] = rate, key
        if not by_family:
            raise RuntimeError("no usable calibration deck")
        family_use = Counter(entry["family"] for entry in archive.values())
        families = sorted(by_family)
        queue = ([dict(key=key, operator="baseline") for key in prior
                  if key not in self.state["failures"]] if self.state["generation"] == 0 else [])
        for operator in OPERATORS:
            made = 0
            for _ in range(500):
                if made == self.args.proposals_per_operator:
                    break
                family = rng.choices(families, weights=[1 / math.sqrt(family_use[f]) for f in families])[0]
                parent_key = by_family[family][1]
                parent = archive[parent_key]["cards"]
                if operator == "local":
                    cards = self.deck_ops.local(parent)
                    parents = (parent_key,)
                else:
                    donor = rng.choice(self.deck_ops.ladder)
                    if operator == "explore":
                        native = rng.choice(self.deck_ops.ladder[len(self.deck_ops.ladder) // 3:])
                        cards = self.deck_ops.cross(native, donor)
                        parents = (deck_key(native), deck_key(donor))
                    else:
                        cards = self.deck_ops.cross(parent, donor)
                        parents = (parent_key, deck_key(donor))
                key = deck_key(cards)
                if key in archive or not self.deck_ops.validate(cards):
                    continue
                family = self.deck_ops.family(cards)
                if operator == "explore" and family_use[family] > 2:
                    continue
                self.register(cards, operator, parents, persist=False)
                queue.append(dict(key=key, operator=operator))
                family_use[family] += 1
                made += 1
        if not queue:
            raise RuntimeError("no fresh legal proposals in this wave")
        self.state["queue"] = queue
        self.save()
        print(f"WAVE {self.state['generation']} | {len(self.state['queue'])} candidates", flush=True)

    def train_candidate(self, key, budget):
        entry = self.state["candidates"][key]
        existing_dir = Path(entry.get("training_dir") or self.trial_dir(key))
        if not self.score(existing_dir, budget, SELECT):
            directory = self.trial_dir(key)
            milestones = [b for b in (SCREEN, MID, FULL, budget // 2) if b <= budget]
            self.run_pilot(key, directory, sorted(set(milestones + [budget])))
            existing_dir = directory
        score = self.score(existing_dir, budget, SELECT)
        if score:
            entry[str(budget)] = score
            if budget > FULL:
                halfway = self.score(existing_dir, budget // 2, SELECT)
                if halfway:
                    entry[str(budget // 2)] = halfway
            entry["training_dir"] = str(existing_dir)
            self.save()
        return score

    def promote(self):
        archive = self.state["candidates"]
        families = set()
        promotions = []
        for operator in ("baseline", *OPERATORS):
            eligible = [row["key"] for row in self.state["queue"]
                        if row["operator"] == operator and archive[row["key"]].get(str(SCREEN))]
            if not eligible:
                continue
            def priority(key):
                entry = archive[key]
                windows = [int(name) for name in entry if name.isdigit() and entry[name]]
                checkpoint = entry[str(max(windows))] if operator == "baseline" else entry[str(SCREEN)]
                return entry["family"] in families, -(checkpoint["win_rate"] + checkpoint["standard_error"]), key

            eligible.sort(key=priority)
            key = eligible[0]
            families.add(archive[key]["family"])
            promotions.append(key)
        champion = self.state["champion"]
        if champion and champion not in promotions and not archive[champion].get(
            f"full_meta_{self.state['budget']}"
        ):
            promotions.append(champion)
        self.state["promotions"] = promotions
        self.save()

    def inspect_finalist(self, key, budget):
        score = self.train_candidate(key, budget)
        if score is None:
            return
        entry = self.state["candidates"][key]
        checkpoint = Path(entry["training_dir"]) / f"learner_{budget}.pt"
        folder = self.root / "confirmation" / key / str(budget)
        self.run_pilot(key, folder / "holdout", [0], HOLDOUT, checkpoint, games=48)
        self.run_pilot(key, folder / "full_meta", [0], tuple(range(30)), checkpoint, games=32)
        entry[f"holdout_{budget}"] = self.score(folder / "holdout", 0, HOLDOUT)
        entry[f"full_meta_{budget}"] = self.score(folder / "full_meta", 0, tuple(range(30)))
        if entry[f"full_meta_{budget}"] and key not in self.state["finalists"]:
            self.state["finalists"].append(key)
        self.save()

    def publish(self, budget):
        rows = []
        for key in self.state["finalists"]:
            entry = self.state["candidates"][key]
            score = entry.get(f"full_meta_{budget}")
            holdout = entry.get(f"holdout_{budget}")
            if score and holdout:
                rows.append(dict(deck=key, family=entry["family"], origin=entry["origin"],
                                 budget=budget, meta_win_rate=score["win_rate"],
                                 meta_standard_error=score["standard_error"], meta_games=score["games"],
                                 holdout_win_rate=holdout["win_rate"], holdout_games=holdout["games"],
                                 checkpoint=str(Path(entry["training_dir"]) / f"learner_{budget}.pt")))
        if not rows:
            print(f"WAVE {self.state['generation']} | no new result at budget {budget:,}", flush=True)
            return None
        rows.sort(key=lambda row: (-row["meta_win_rate"], row["deck"]))
        tmp = self.root / "leaderboard.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(self.root / "leaderboard.csv")
        (self.root / "waves").mkdir(exist_ok=True)
        (self.root / "waves" / f"wave_{self.state['generation']:04d}.csv").write_bytes(
            (self.root / "leaderboard.csv").read_bytes()
        )
        self.state["champion"] = rows[0]["deck"]
        atomic_json(self.root / "champion.json", rows[0])
        print(f"CHAMPION | {rows[0]}", flush=True)
        return rows[0]["deck"]

    @staticmethod
    def still_improving(earlier, later):
        if not earlier or not later:
            return False
        threshold = max(.03, 1.28 * math.hypot(earlier["standard_error"], later["standard_error"]))
        return later["win_rate"] - earlier["win_rate"] > threshold

    def step(self):
        self.interrupted()
        if not self.state["calibrated"]:
            self.calibrate()
        if not self.state["queue"]:
            self.wave()
        for row in self.state["queue"]:
            key = row["key"]
            if key not in self.state["failures"] and not self.state["candidates"][key].get(str(SCREEN)):
                self.train_candidate(key, SCREEN)
        if not self.state["promotions"]:
            self.promote()
        budget = self.state["budget"]
        for key in self.state["promotions"]:
            if key not in self.state["failures"]:
                self.inspect_finalist(key, budget)
        champion = self.publish(budget)
        if champion:
            entry = self.state["candidates"][champion]
            earlier = entry.get(str(MID if budget == FULL else budget // 2))
            if self.still_improving(earlier, entry.get(str(budget))):
                self.state["budget"] = budget * 2
        self.state["generation"] += 1
        self.state["queue"] = []
        self.state["promotions"] = []
        self.save()


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--opponent-round", type=int, default=100)
    parser.add_argument("--runners", type=int, default=11)
    parser.add_argument("--proposals-per-operator", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if min(args.opponent_round, args.runners, args.proposals_per_operator) < 1:
        parser.error("round, runners and proposals per operator must be positive")
    args.init_ckpt = args.input_dir / "stage1_iter2280.pt"
    args.opponent_dir = args.input_dir
    for path in [args.init_ckpt, *(args.opponent_dir / f"policy_{i:02d}_r{args.opponent_round}.pt" for i in range(30))]:
        if not path.is_file():
            parser.error(f"missing input checkpoint: {path}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "search.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def stop_signal(*_):
            raise Stopped()

        signal.signal(signal.SIGTERM, stop_signal)
        proposals = DeckProposals([d for d in load_deck_pool() if d["source"] == "ladder"],
                                  random.Random(args.seed))
        search = Search(args, proposals, top_ladder_decks())
        try:
            while True:
                try:
                    search.step()
                except (OSError, RuntimeError) as exc:
                    print(f"RETRY after recoverable error | {exc}", flush=True)
                    for _ in range(12):
                        search.interrupted()
                        time.sleep(5)
        except (Stopped, KeyboardInterrupt):
            search.stop_external_calibration()
            print("Stopped by operator; search state and completed checkpoints preserved", flush=True)


if __name__ == "__main__":
    main()
