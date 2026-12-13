"""Export frozen Main versions and their deck-by-deck results for local meta weighting."""
import argparse
from collections import defaultdict
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3
import tarfile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def normalize_decks(rows, *, opponents=False):
    from ptcg.decks import stage1_deck_id
    from ptcg.stage1_eval import _validate_decks

    decks = []
    for row in rows:
        deck = dict(id=stage1_deck_id(row["cards"]), archetype=row.get("archetype", ""), cards=row["cards"])
        if opponents:
            deck["weight"] = float(row.get("weight", row.get("appearances", 1)))
        decks.append(deck)
    _validate_decks(decks)
    return decks


def prepare(run, output, source, recent, max_decisions, seed):
    import torch

    from ptcg.stage1_eval import fingerprint
    from ptcg.stage1_league import MAIN, policy_digest, read_policy, save_checkpoint
    from ptcg.stage1_league_train import FORMAT
    from ptcg.stage1_model import CHECKPOINT_FORMAT

    path = output / "manifest.json"
    if path.exists():
        manifest = read_json(path)
        for version in manifest["versions"]:
            if fingerprint(output / version["file"]) != version["sha256"]:
                raise ValueError(f"frozen checkpoint changed: {version['file']}")
        print("Resuming the frozen versions and panel in", path, flush=True)
        return manifest

    state = torch.load(run / "league_latest.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["format"] != FORMAT or state["config"]["deck_mode"] == "random":
        raise ValueError("meta evaluation requires a Stage One league with a fixed deck pool")
    main_id = next(spec["id"] for spec in state["config"]["learners"] if spec["role"] == MAIN)
    main = state["learners"][main_id]
    latest = dict(format=CHECKPOINT_FORMAT, model_config=state["model_config"], model=main["model"],
                  history_events=state["history_events"], iter=main["updates"])
    candidates = normalize_decks(state["pool"])
    panel = read_json(source)
    opponents = normalize_decks(panel if isinstance(panel, list) else panel["opponents"], opponents=True)
    previous = {}
    for entry in (*state["history"], *state.get("main_publications", ()), state["published"][main_id]):
        if entry["learner"] == main_id and 0 < entry["update"] < main["updates"]:
            previous[entry["update"]] = entry
    picks = [previous[u] for u in sorted(previous, reverse=True)[:recent]]
    if len(picks) < recent:
        print(f"Found {len(picks)} of {recent} requested earlier indexed Main checkpoints.", flush=True)
    versions = []
    (output / "policies").mkdir(exist_ok=True)

    def store(payload, kind):
        update = payload["iter"]
        file = f"policies/main_u{update}.pt"
        save_checkpoint(output / file, payload)
        versions.append(dict(id=f"u{update}", update=update, kind=kind, file=file,
                             sha256=fingerprint(output / file)))

    store(latest, "latest")
    for picked in picks:
        stored = read_policy(run / "policies" / f"{picked['digest']}.pt")
        if policy_digest(stored) != picked["digest"]:
            raise ValueError(f"historical policy does not match {picked['id']}")
        stored["iter"] = picked["update"]
        store(stored, picked["kind"])
    manifest = dict(window=state["tick"], versions=versions, candidates=candidates, opponents=opponents,
                    max_decisions=max_decisions, seed=seed, inference="greedy_same_policy_both_seats",
                    panel_source=str(source), panel_day=panel.get("source_day") if isinstance(panel, dict) else None)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)
    return manifest


MATCH_FIELDS = ("main_update", "candidate_deck_id", "opponent_deck_id", "wins", "losses", "draws",
                "technical", "valid_games", "win_rate", "score_rate")


def matchup_rows(database, manifest, games):
    query = ("SELECT candidate, opponent, outcome, COUNT(*) FROM games WHERE version = ? AND game < ? "
             "GROUP BY candidate, opponent, outcome")
    for version in manifest["versions"]:
        counts = defaultdict(dict)
        for c, o, outcome, number in database.execute(query, (version["id"], games)):
            counts[c, o][outcome] = number
        for c, candidate in enumerate(manifest["candidates"]):
            for o, opponent in enumerate(manifest["opponents"]):
                scores = counts[c, o]
                wins, losses, draws, technical = (scores.get(k, 0) for k in (1, 0, 2, -1))
                if wins + losses + draws + technical != games:
                    raise RuntimeError("matchup count does not match the scheduled games")
                valid = wins + losses + draws
                yield dict(main_update=version["update"], candidate_deck_id=candidate["id"],
                           opponent_deck_id=opponent["id"], wins=wins, losses=losses, draws=draws,
                           technical=technical, valid_games=valid,
                           win_rate=wins / valid if valid else None,
                           score_rate=(wins + 0.5 * draws) / valid if valid else None)


RANK_FIELDS = ("main_update", "rank", "deck_id", "archetype", "meta_coverage", "valid_games",
               "weighted_win_rate", "weighted_score_rate")


def rank_bundle(directory, weights_path=None, output=None):
    manifest = read_json(directory / "manifest.json")
    decks = {row["id"]: row["archetype"] for row in manifest["candidates"]}
    weights = {row["id"]: row["weight"] for row in manifest["opponents"]}
    if weights_path:
        supplied = read_json(weights_path)
        if set(supplied) - weights.keys():
            raise ValueError(f"weights contain opponent IDs missing from the panel: {sorted(set(supplied) - weights.keys())}")
        weights = {key: float(supplied.get(key, 0)) for key in weights}
    total = sum(weights.values())
    if any(not math.isfinite(w) or w < 0 for w in weights.values()) or not math.isfinite(total) or total <= 0:
        raise ValueError("meta weights must be finite, nonnegative, and have a positive sum")
    by_deck = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    with (directory / "matchups.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            weight = weights[row["opponent_deck_id"]]
            valid = int(row["valid_games"])
            if weight > 0 and valid:
                record = by_deck[int(row["main_update"]), row["candidate_deck_id"]]
                record[0] += weight
                record[1] += weight * float(row["win_rate"])
                record[2] += weight * float(row["score_rate"])
                record[3] += valid
    rows = []
    for version in manifest["versions"]:
        update = version["update"]
        ranking = []
        for id, name in decks.items():
            covered, wins, score, valid = by_deck[update, id]
            ranking.append(dict(main_update=update, deck_id=id, archetype=name, meta_coverage=covered / total,
                                valid_games=valid, weighted_win_rate=wins / covered if covered else None,
                                weighted_score_rate=score / covered if covered else None))
        ranking.sort(key=lambda row: (-round(row["meta_coverage"], 12), -(row["weighted_score_rate"] or 0),
                                      -row["valid_games"], row["deck_id"]))
        rows.extend(dict(row, rank=i) for i, row in enumerate(ranking, 1))
    target = output or directory / "rankings.csv"
    if target.resolve() in {(directory / name).resolve() for name in ("matchups.csv", "manifest.json")}:
        raise ValueError("ranking output must differ from the manifest and the matchup table")
    write_csv(target, RANK_FIELDS, rows)
    return target


def export(args):
    import torch

    from ptcg.stage1_deck_matchups import engine_workers, evaluate
    from ptcg.stage1_eval import EvaluationPolicy
    from ptcg.stage1_league import run_writer

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    with run_writer(args.output):
        manifest = prepare(args.run_dir, args.output, args.panel, args.recent, args.max_decisions, args.seed)
        count = len(manifest["candidates"]) * len(manifest["opponents"]) * args.games_per_pair
        print(f"{len(manifest['candidates'])} candidates, {len(manifest['opponents'])} opponents, "
              f"{count} games per Main version", flush=True)
        with closing(sqlite3.connect(args.output / "games.sqlite")) as database:
            database.execute("CREATE TABLE IF NOT EXISTS games (version TEXT, candidate INTEGER, "
                             "opponent INTEGER, game INTEGER, outcome INTEGER, "
                             "PRIMARY KEY (version, candidate, opponent, game)) WITHOUT ROWID")
            for version in manifest["versions"]:
                policy = EvaluationPolicy.load(args.output / version["file"], device)
                with engine_workers(args.workers, policy.history_events, manifest["max_decisions"]) as slots:
                    evaluate(policy, slots, database, version["id"], manifest["candidates"], manifest["opponents"],
                             args.games_per_pair, manifest["seed"])
                del policy
            write_csv(args.output / "matchups.csv", MATCH_FIELDS, matchup_rows(database, manifest, args.games_per_pair))
        rank_bundle(args.output)
        destination = args.output / "main-meta.tar.gz"
        temp = destination.with_suffix(".tmp")
        with tarfile.open(temp, "w:gz") as archive:
            files = ("manifest.json", "matchups.csv", "rankings.csv", *(v["file"] for v in manifest["versions"]))
            for path in files:
                archive.add(args.output / path, arcname=path)
        temp.replace(destination)
        print(destination, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("export")
    pack.add_argument("--run-dir", type=Path, default=Path("runs/stage1-league"))
    pack.add_argument("--panel", type=Path, default=Path("configs/stage1-league-meta-panel.json"))
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--recent", type=int, default=3, help="number of earlier indexed snapshots to add")
    pack.add_argument("--games-per-pair", type=int, default=1)
    pack.add_argument("--device", default="auto")
    pack.add_argument("--workers", type=int, default=32)
    pack.add_argument("--max-decisions", type=int, default=1000)
    pack.add_argument("--seed", type=int, default=0)
    rank = commands.add_parser("rank")
    rank.add_argument("--bundle", type=Path, required=True, help="directory containing the extracted bundle")
    rank.add_argument("--weights", type=Path, help="JSON object mapping opponent deck ID to meta weight")
    rank.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "rank":
        print(rank_bundle(args.bundle, args.weights, args.output))
    else:
        if min(args.games_per_pair, args.workers, args.max_decisions) < 1 or min(args.recent, args.seed) < 0:
            parser.error("games per pair, workers and max decisions must be positive; recent and seed nonnegative")
        if args.output.resolve() == args.run_dir.resolve():
            parser.error("the export directory must differ from the training run directory")
        export(args)


if __name__ == "__main__":
    main()
