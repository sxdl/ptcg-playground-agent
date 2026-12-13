"""Window-level league deck results and a live CSV view."""
from collections import Counter, defaultdict
import csv
import json


FILENAME = "deck_metrics.jsonl"
COUNT_FIELDS = ("wins", "losses", "draws", "incomplete_games", "training_decisions")


def deck_result(counts):
    result = {key: counts.get(key, 0) for key in COUNT_FIELDS}
    completed = result["wins"] + result["losses"] + result["draws"]
    return dict(result, completed_games=completed,
                win_rate=result["wins"] / completed if completed else None,
                score_rate=(result["wins"] + 0.5 * result["draws"]) / completed if completed else None)


def append_record(stream, record):
    stream.write((json.dumps(record, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    stream.flush()


def start_session(stream, window, pool):
    if stream.seek(0, 2):
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            stream.write(b"\n")
    append_record(stream, dict(resume_from_window=window, archetypes={deck["id"]: deck["archetype"] for deck in pool}))


def deck_standings(path, learner, *, last_windows=None):
    """Select windows on the current run timeline, including a running job's complete records."""
    archetypes = {}
    offsets = {}
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                break
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # An interrupted append may leave one incomplete line before a resume marker.
                continue
            if "resume_from_window" in record:
                boundary = record["resume_from_window"]
                offsets = {tick: pos for tick, pos in offsets.items() if tick <= boundary}
                archetypes.update(record["archetypes"])
            elif record.get("learner") == learner:
                offsets[record["window"]] = offset

        windows = sorted(offsets)
        if last_windows is not None:
            windows = windows[-last_windows:]
        counts = defaultdict(Counter)
        for tick in windows:
            stream.seek(offsets[tick])
            for id, row in json.loads(stream.readline())["decks"].items():
                counts[id].update({key: row[key] for key in COUNT_FIELDS})

    rows = [dict(deck_id=id, archetype=archetypes.get(id, ""), **deck_result(counts[id]))
            for id in archetypes.keys() | counts.keys()]
    rows.sort(key=lambda row: (row["score_rate"] is None, -(row["score_rate"] or 0),
                               -row["completed_games"], row["deck_id"]))
    return rows, len(windows)


def export_standings(run_dir, output, learner, *, last_windows=None, min_games=0):
    rows, windows = deck_standings(run_dir / FILENAME, learner, last_windows=last_windows)
    selected = [row for row in rows if row["completed_games"] >= min_games]
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ("deck_id", "archetype", "completed_games", *COUNT_FIELDS, "win_rate", "score_rate")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    return windows, len(selected)
