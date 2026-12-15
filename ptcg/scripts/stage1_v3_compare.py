"""Compare paired mirror and cross panels, resampling entire deck pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from ptcg.stage1_league import score


def panel(folder, prefix):
    cross, mirror = [json.loads((folder / f"{prefix}-{mode}.json").read_text(encoding="utf-8"))
                     for mode in ("cross", "mirror")]
    shared = ("opponent_sha256", "seed", "inference", "max_decisions")
    if (cross["mode"] != "cross" or mirror["mode"] != "mirror"
            or any(cross[k] != mirror[k] for k in (*shared, "candidate_sha256"))):
        raise ValueError("incompatible mirror and cross results")
    pairs = {g["candidate_deck"]: g["block"] for g in cross["games_detail"]}
    layout = []
    totals = np.zeros((len(set(pairs.values())), 3))
    for report in (cross, mirror):
        for g in report["games_detail"]:
            deck, other = g["candidate_deck"], g["opponent_deck"]
            block = pairs[deck]
            if pairs[other] != block or (deck == other) != (report is mirror):
                raise ValueError("expected the same decks in both modes")
            layout.append((block, deck, other, g["candidate_seat"], g["candidate_first"], g["seed"]))
            points = score(g["result"], g["candidate_seat"])
            totals[block] += (0., 0, 1) if points is None else (points, 1, 0)
    if not len(totals) or not np.all(totals[:, 1:].sum(1) == 16) or not totals[:, 1].all():
        raise ValueError("expected 16 games per pair with at least one valid game")
    return (tuple(cross[k] for k in shared), sorted(layout)), totals


def compare(folder, reference="00"):
    layout, control = panel(folder, reference)
    indices = np.random.default_rng(5).integers(len(control), size=(10000, len(control)))

    def rates(rows):
        points, games, _ = rows[indices].sum(axis=1).T
        return points / games

    baseline = rates(control)
    for file in sorted(folder.glob("*-cross.json")):
        prefix = file.name.removesuffix("-cross.json")
        candidate_layout, rows = panel(folder, prefix)
        if candidate_layout != layout:
            raise ValueError(f"{prefix} has a different opponent or panel")
        points, games, invalid = rows.sum(axis=0)
        samples = rates(rows)
        yield dict(candidate=prefix, reference=reference, points=points, valid=int(games),
                   invalid=int(invalid), rate=points / games,
                   ci95=np.quantile(samples, [.025, .975]).tolist(),
                   delta=points / games - control[:, 0].sum() / control[:, 1].sum(),
                   delta_ci95=np.quantile(samples - baseline, [.025, .975]).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--reference", default="00")
    args = p.parse_args()
    for result in compare(args.folder, args.reference):
        print(json.dumps(result, allow_nan=False))
