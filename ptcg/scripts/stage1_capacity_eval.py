"""Re-evaluate existing capacity policies on new full-pool panels, without training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from ptcg.scripts.stage1_capacity import write
from ptcg.scripts.stage1_v3_compare import compare
from ptcg.stage1_eval import fingerprint
from ptcg.stage1_league import policy_digest, read_policy


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def latest(parent):
    completed = [p for p in parent.glob("capacity-*/summary.json")
                 if (p.parent / "manifest.json").is_file()
                 and read(p.parent / "manifest.json")["arguments"]["windows"] == 50]
    if not completed:
        raise FileNotFoundError("no completed 50-window experiment, pass --run-dir runs/capacity-...")
    return max(completed, key=lambda file: file.stat().st_mtime_ns).parent


def default_opponent():
    league = Path(os.environ.get("LEAGUE_RUN_DIR") or "runs/stage1-league")
    digest = "15121030e6e8ab2131d5fca63653d7f0b577e2bc25ff3434939186b871cf399c"
    for path in (Path("runs/stage1/checkpoints/iter_00001010.pt"),
                 league / "policies" / f"{digest}.pt", Path("runs/v3-init/iter1010.pt")):
        if path.is_file() and policy_digest(read_policy(path)) == digest:
            return path
    raise FileNotFoundError("Iter 1010 unavailable, use --opponent PATH to select another frozen policy")


def check_inputs(root, opponent):
    summary = read(root / "summary.json")
    windows = read(root / "manifest.json")["arguments"]["windows"]
    update = summary["main_update"]
    main = root / f"main_u{update}.pt"
    models = dict(main=main, deep=root / "deep.pt", large=root / "large.pt", opponent=opponent)
    metadata = {}
    for name, path in models.items():
        payload = read_policy(path)
        if name == "main" and (fingerprint(path) != summary["teacher_sha256"] or payload["iter"] != update):
            raise ValueError("frozen Main does not match the training run")
        if name in ("deep", "large") and payload["iter"] != windows:
            raise ValueError(f"unexpected final update for {path}")
        metadata[name] = dict(path=str(path), update=payload["iter"], digest=policy_digest(payload),
                              history=payload["history_events"])
    if len({r["history"] for r in metadata.values()}) != 1:
        raise ValueError("incompatible policy history lengths")
    if len({r["digest"] for r in metadata.values()}) != 4:
        raise ValueError("use four distinct policies")
    previous = []
    for path in sorted(root.parent.glob(f"capacity-*/main_u{update}.pt")):
        if path.parent == root or not (path.parent / "summary.json").is_file():
            continue
        if fingerprint(path) != read(path.parent / "summary.json")["teacher_sha256"]:
            continue
        match = dict(run=path.parent.name, same_main=policy_digest(read_policy(path)) == metadata["main"]["digest"])
        for size in ("large", "deep"):
            old, new = [folder / f"{size}-init.pt" for folder in (path.parent, root)]
            if old.is_file() and new.is_file():
                match[f"same_{size}_init"] = policy_digest(read_policy(old)) == policy_digest(read_policy(new))
        previous.append(match)
        print("Compared initial weights", match)
    return models, dict(policies=metadata, previous=previous)


def evaluate(out, models, seed, name, device, args):
    folder = out / f"{seed}-{name}"
    log = folder.with_suffix(".log")
    candidate = models["large" if name == "direct" else name]
    opponent = models["deep" if name == "direct" else "opponent"]
    cmd = [sys.executable, "-u", "-m", "ptcg.scripts.stage1_generalist_eval", "--device", device,
           "--seed", str(seed), "--workers", str(args.workers), "--opponent", str(opponent),
           "--candidates", str(candidate), "--output", str(folder)]
    if args.pairs:
        cmd.extend(["--pairs", str(args.pairs)])
    with log.open("x", encoding="utf-8") as stream:
        if subprocess.call(cmd, stdout=stream, stderr=subprocess.STDOUT):
            raise RuntimeError(f"evaluation failed, see {log}")
    print(f"Finished seed {seed} {name} on {device}", flush=True)


def summarize(out, seed):
    panel = out / f"{seed}-paired"
    panel.mkdir()
    names = ("main", "deep", "large")
    for i, name in enumerate(names):
        for mode in ("cross", "mirror"):
            shutil.copyfile(out / f"{seed}-{name}" / f"00-{mode}.json", panel / f"{i:02d}-{mode}.json")
    rows = list(compare(panel))
    direct, = compare(out / f"{seed}-direct")
    result = {}
    for name, row in zip((*names, "large_vs_deep"), [*rows, direct], strict=True):
        result[name] = {k: row[k] for k in ("points", "valid", "invalid", "rate", "ci95")}
        if row["valid"] + row["invalid"] < 160:
            result[name]["ci95"] = None
    vs_deep = list(compare(panel, "01"))[2]
    for label, row in (("deep_minus_main", rows[1]), ("large_minus_main", rows[2]),
                       ("large_minus_deep", vs_deep)):
        result[label] = dict(delta=row["delta"], ci95=row["delta_ci95"] if result["main"]["ci95"] else None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, help="default: latest completed 50-window capacity experiment")
    p.add_argument("--opponent", type=Path)
    p.add_argument("--gpus", type=int, help="default: all visible GPUs, up to eight")
    p.add_argument("--workers", type=int, default=16, help="engine workers per GPU")
    p.add_argument("--pairs", type=int, help="subsample deck pairs for a smoke test")
    args = p.parse_args()
    torch.set_num_threads(1)
    count = torch.cuda.device_count()
    gpus = min(count, 8) if args.gpus is None else args.gpus
    if not 1 <= gpus <= min(count, 8) or args.workers < 1 or (args.pairs is not None and args.pairs < 1):
        p.error("need 1 to 8 visible GPUs and positive worker and pair counts")
    root = (args.run_dir or latest(Path("runs"))).resolve()
    opponent = args.opponent or default_opponent()
    print("Experiment", root, "opponent", opponent)
    models, summary = check_inputs(root, opponent.resolve())
    out = root / datetime.now().strftime("transfer-%Y%m%d-%H%M%S")
    out.mkdir()
    seeds = (17321, 28571)
    jobs = [(seed, name) for seed in seeds for name in ("large", "deep", "main", "direct")]

    def worker(rank):
        for seed, name in jobs[rank::gpus]:
            evaluate(out, models, seed, name, f"cuda:{rank}", args)

    with ThreadPoolExecutor(max_workers=gpus) as pool:
        list(pool.map(worker, range(gpus)))
    summary["panels"] = {str(seed): summarize(out, seed) for seed in seeds}
    write(out / "summary.json", summary)
    print(json.dumps(summary["panels"], indent=2))
    print("Summary", out / "summary.json")


if __name__ == "__main__":
    main()
