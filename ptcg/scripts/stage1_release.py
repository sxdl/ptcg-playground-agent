"""Full-pool PPO from the selected deep policy, then package a tested Kaggle agent."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from threading import Event
import time

import torch

from ptcg.decks import load_stage1_training_pool
from ptcg.envs.cg_env import play_game
from ptcg.scripts.stage1_capacity import TEMPLATE, command, write
from ptcg.scripts.stage1_v3_pretrain import SIZES
from ptcg.stage1_eval import fingerprint
from ptcg.stage1_league import policy_digest, read_policy, run_writer, save_checkpoint
from ptcg.stage1_league_config import LeagueConfig
from ptcg.stage1_league_train import live_main_payload
from ptcg.stage1_model import ModelConfig


PILOT = Path("runs/capacity-20261215-173321")
DEEP_DIGEST = "36bcbe2a5aa39c71910569c2c66539900466afb3db783cdac3e7263385ff120b"
MAIN_DIGEST = "5f4d79370e4f5f9ffd269fcd375de0d3b91da41860b0b08b1f834f3793b890ee"
DECK = "1c27722874ddb654b5b0"


def test_agent(folder, cards):
    # Load two independent seat histories from the actual competition entry point.
    agents = []
    for seat in range(2):
        spec = importlib.util.spec_from_file_location(f"seat_{seat}", folder / "main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.agent({}) != cards:
            raise ValueError("agent deck mismatch")
        module.act = module.agent
        agents.append(module)
    for _ in range(3):
        for agent in agents:
            agent.act({})
        winner, decisions, _ = play_game(cards, cards, *agents)
        if winner in (0, 1, 2):
            return decisions
    raise RuntimeError("no completed game in three native engine checks")


def package(policy, root, deck_id=DECK):
    pool = load_stage1_training_pool("pool", include_metadata=True)
    deck, = [d for d in pool if d["id"] == deck_id]
    digest = policy_digest(policy)
    name = f"ptcg-stage1-v3-deep-{digest[:12]}-{deck_id}-greedy.tar.gz"
    target = root / name
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        runtime = folder / "_ptcg_submit"
        (runtime / "data").mkdir(parents=True)
        (runtime / "__init__.py").touch()
        for file in ("cards.py", "data/card_table.csv", "encode.py", "model.py",
                     "stage1_actions.py", "stage1_encode.py", "stage1_model.py"):
            shutil.copyfile(Path("ptcg") / file, runtime / file)
        shutil.copyfile(Path(__file__).with_name("stage1_kaggle_agent.py"), folder / "main.py")
        (folder / "deck.csv").write_text("".join(f"{card}\n" for card in deck["cards"]), encoding="ascii")
        save_checkpoint(folder / "policy.pt", policy)
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        decisions = test_agent(folder, deck["cards"])
        with tarfile.open(folder / name, "w:gz", compresslevel=3) as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(folder).as_posix())
        (folder / name).replace(target)
    return dict(file=target.name, sha256=fingerprint(target), policy_digest=digest,
                deck=deck_id, archetype=deck["archetype"], native_game_decisions=decisions)


def prepare(root, args):
    source = (args.source or PILOT / "deep.pt").resolve()
    reference = (args.reference or source.with_name("main_u600.pt")).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing 3M policy {source}")
    policy = read_policy(source)
    if ModelConfig(**policy["model_config"]) != SIZES["deep"]:
        raise ValueError("expected the 2,932,930 parameter deep model")
    if args.source is None and policy_digest(policy) != DEEP_DIGEST:
        raise ValueError("unexpected source weights for the selected 50-window run")
    if args.source is not None and not reference.exists() and args.reference is None:
        reference = source
    anchor = read_policy(reference)
    if args.source is None and args.reference is None and policy_digest(anchor) != MAIN_DIGEST:
        raise ValueError("unexpected Main anchor for the selected 50-window run")
    config = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    config["learners"][0]["checkpoint"] = str(source)
    config["historical"] = [dict(id="anchor", checkpoint=str(reference), policy_sha256=policy_digest(anchor))]
    config.update(test_decks=str((TEMPLATE.parent / config["test_decks"]).resolve()),
                  workers=args.workers_per_rank * args.gpus, seed=27182, lr=5e-6, epochs=1,
                  interactions_per_update=args.interactions_per_rank * args.gpus, minibatch=32 * args.gpus)
    write(root / "config.json", config)
    LeagueConfig.read(root / "config.json")
    return dict(source=str(source), initial_digest=policy_digest(policy), anchor_digest=policy_digest(anchor),
                windows=args.windows, gpus=args.gpus, workers_per_rank=args.workers_per_rank,
                interactions_per_rank=args.interactions_per_rank)


def milestones(target, interval):
    early = {tick for tick in (50, 200) if tick <= target}
    return sorted(early | {target} | set(range(interval, target + 1, interval)))


def saved_tick(root):
    checkpoint = root / "training" / "league_latest.pt"
    if not checkpoint.is_file():
        return 0
    return torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["tick"]


def retained(root, tick):
    return root / "training" / "checkpoints" / f"w{tick:06d}.pt"


def publish(root, tick):
    """CPU-only process. A failed native engine check cannot kill torchrun."""
    folder = root / "exports" / f"w{tick:06d}"
    with run_writer(folder):
        plan = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        state = torch.load(retained(root, tick), map_location="cpu", weights_only=True, mmap=True)
        policy = live_main_payload(state)
        if (state["tick"] != tick or policy["iter"] != tick or state["config"]["excluded_families"]
                or state["initial"]["main"]["digest"] != plan["initial_digest"]
                or state["interactions"] != tick * plan["interactions_per_rank"] * plan["gpus"]):
            raise ValueError("unexpected release checkpoint")
        digest = policy_digest(policy)
        weights = folder / "policy.pt"
        if not weights.exists():
            save_checkpoint(weights, policy)
        elif policy_digest(read_policy(weights)) != digest:
            raise ValueError(f"conflicting weights at {weights}")
        report = folder / "release.json"
        if report.exists():
            output = json.loads(report.read_text(encoding="utf-8"))
            if output["policy_digest"] != digest or fingerprint(folder / output["file"]) != output["sha256"]:
                raise ValueError(f"release files changed at {folder}")
        else:
            output = dict(package(policy, folder), **plan)
            output.update(windows=tick, interactions=state["interactions"], decks=len(state["pool"]),
                          families=len({d["archetype"] for d in state["pool"]}))
            write(report, output)
        print("Kaggle archive", folder / output["file"], flush=True)


def publish_ready(root, targets, done):
    attempted = set()
    failed = []
    while True:
        # Scan once more after torchrun exits, including the final checkpoint.
        finished = done.is_set()
        for tick in targets:
            if tick in attempted or not retained(root, tick).exists():
                continue
            attempted.add(tick)
            try:
                subprocess.run([sys.executable, "-u", "-m", "ptcg.scripts.stage1_release",
                                "--run-dir", str(root), "--publish-window", str(tick)],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, timeout=180)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Export w{tick:06d} failed, training continues. {exc}", file=sys.stderr, flush=True)
                failed.append(tick)
        if finished:
            return failed
        done.wait(5)


def train_to_target(root, args, targets):
    from ptcg.scripts.train_stage1_league import retain_checkpoint

    directory = root / "training"
    checkpoint = directory / "league_latest.pt"
    for attempt in range(args.retries + 1):
        tick = saved_tick(root)
        if tick > args.windows:
            raise ValueError(f"existing checkpoint w{tick} exceeds target {args.windows}")
        if tick in targets:
            retain_checkpoint(directory, tick)
        if tick == args.windows:
            return
        if torch.cuda.device_count() < args.gpus:
            raise ValueError("not enough CUDA devices")
        config = ["--resume"] if checkpoint.is_file() else ["--config", root / "config.json"]
        print(f"Starting at w{tick}, target w{args.windows}, attempt {attempt + 1}", flush=True)
        try:
            command(root / f"train-{tick}-{time.time_ns()}.log", "-m", "torch.distributed.run",
                    "--standalone", "--nnodes=1", f"--nproc-per-node={args.gpus}", "--max-restarts=0",
                    "-m", "ptcg.scripts.train_stage1_league", "train", "--device", "cuda", "--profile-windows",
                    "--run-dir", directory, "--windows", args.windows - tick, "--save-every", args.save_every,
                    "--opponent-cache-size", args.opponent_cache_size, "--keep-windows", *targets, *config)
        except RuntimeError:
            if attempt == args.retries or not checkpoint.exists():
                raise
            print("Training process failed, retrying from the saved checkpoint in 20 seconds", flush=True)
            time.sleep(20)
            continue
        if saved_tick(root) != args.windows:
            raise RuntimeError("training exited before the requested target")
        return


def run(args):
    root = args.run_dir.resolve()
    manifest = root / "manifest.json"
    checkpoint = root / "training" / "league_latest.pt"
    if manifest.exists():
        plan = json.loads(manifest.read_text(encoding="utf-8"))
        for field in ("gpus", "workers_per_rank", "interactions_per_rank"):
            if plan[field] != getattr(args, field):
                raise ValueError(f"{field} changed, choose a new --run-dir")
        if args.source and Path(plan["source"]) != args.source.resolve():
            raise ValueError("source changed, choose a new --run-dir")
        if args.reference and policy_digest(read_policy(args.reference)) != plan["anchor_digest"]:
            raise ValueError("reference changed, choose a new --run-dir")
        if args.windows < plan["windows"]:
            raise ValueError("cannot shorten an existing release plan")
    else:
        if checkpoint.exists():
            raise ValueError("unrecognized existing run")
        plan = prepare(root, args)
    if not checkpoint.exists() and policy_digest(read_policy(plan["source"])) != plan["initial_digest"]:
        raise ValueError("source policy changed")
    # A changed cadence only applies to future windows. Old plans predate the
    # exports list and can still be continued from their final checkpoint.
    start = saved_tick(root)
    prior = set(plan.get("exports", [plan["windows"]]))
    targets = sorted(prior | {t for t in milestones(args.windows, args.export_every) if t >= start})
    plan.update(windows=args.windows, exports=targets, save_every=args.save_every)
    write(manifest, plan)
    print("Release directory", root, "export windows", targets, flush=True)
    done = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        publisher = pool.submit(publish_ready, root, targets, done)
        try:
            train_to_target(root, args, targets)
        finally:
            done.set()
        failed = publisher.result()
    missing = [n for n in targets if not (root / "exports" / f"w{n:06d}" / "release.json").is_file()]
    if failed or missing:
        raise RuntimeError(f"Training complete. Rerun to retry exports {sorted(set(failed + missing))}")
    print(f"Completed {args.windows} windows and {len(targets)} releases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/stage1-v3-release01"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--workers-per-rank", type=int, default=16)
    parser.add_argument("--interactions-per-rank", type=int, default=4096)
    parser.add_argument("--windows", type=int, default=10000, help="absolute target in this release run")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--export-every", type=int, default=500)
    parser.add_argument("--opponent-cache-size", type=int, default=416)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--publish-window", type=int, help="only package an existing retained checkpoint")
    args = parser.parse_args()
    if (min(args.gpus, args.windows, args.workers_per_rank, args.interactions_per_rank,
            args.save_every, args.export_every, args.opponent_cache_size) < 1 or args.retries < 0):
        parser.error("training budgets must be positive")
    torch.set_num_threads(1)
    if args.publish_window is not None:
        if args.publish_window < 1:
            parser.error("publish window must be positive")
        publish(args.run_dir.resolve(), args.publish_window)
        return
    with run_writer(args.run_dir):
        run(args)


if __name__ == "__main__":
    main()
