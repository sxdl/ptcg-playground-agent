"""Deck-vs-deck winrate matrix using a trained policy as pilot for both sides."""
import argparse, json, time, statistics
from pathlib import Path
import torch
from ptcg.model import PolicyValueNet
from ptcg.decks import load_deck_pool
from ptcg.envs.cg_env import play_game
from ptcg.scripts.train import NetAgent

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--games-per-pair", type=int, default=12)
ap.add_argument("--max-decks", type=int, default=30)
ap.add_argument("--out", type=str, default="deck_matrix.csv")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
net = PolicyValueNet().to(device)
ck = torch.load(args.ckpt, map_location=device)
net.load_state_dict(ck["model"]); net.eval()
print(f"evaluating ckpt iter={ck.get('iter')} on {device}", flush=True)

pool = load_deck_pool()
ladder = sorted([d for d in pool if d["source"] == "ladder"],
                key=lambda d: -d.get("matches", 0))
chosen, arch_cnt = [], {}
for d in ladder:
    a = d["archetype"]
    if arch_cnt.get(a, 0) < 2:            # max 2 decks per archetype
        chosen.append(d); arch_cnt[a] = arch_cnt.get(a, 0) + 1
    if len(chosen) >= args.max_decks:
        break
decks = [d["cards"] for d in chosen]
labels = [f"{d['archetype'][:34]}" for d in chosen]
n = len(decks)
total_pairs = n * (n - 1) // 2
print(f"decks={n} pairs={total_pairs} games/pair={args.games_per_pair} "
      f"total games={total_pairs * args.games_per_pair}", flush=True)

agent = NetAgent(net, device)
results = {}
t0 = time.time(); done = 0
for i in range(n):
    for j in range(i + 1, n):
        a = b = 0
        for g in range(args.games_per_pair):
            if g % 2 == 0:
                w, _, _ = play_game(decks[i], decks[j], agent, agent)
                if w == 0: a += 1
                elif w == 1: b += 1
            else:
                w, _, _ = play_game(decks[j], decks[i], agent, agent)
                if w == 0: b += 1
                elif w == 1: a += 1
        results[(i, j)] = (a, b)
        done += 1
        if done % 25 == 0:
            print(f"  pairs {done}/{total_pairs}  elapsed {time.time()-t0:.0f}s", flush=True)

with open(args.out, "w", encoding="utf-8") as f:
    f.write("deck_i,deck_j,games,wins_i,wins_j\n")
    for (i, j), (a, b) in results.items():
        f.write(f"{i},{j},{args.games_per_pair},{a},{b}\n")

wr = [[None] * n for _ in range(n)]
for (i, j), (a, b) in results.items():
    wr[i][j] = a / args.games_per_pair
    wr[j][i] = b / args.games_per_pair
rank = []
for i in range(n):
    ws = [wr[i][j] for j in range(n) if j != i]
    rank.append((sum(ws) / len(ws), min(ws), i))
rank.sort(reverse=True)
print("\n=== ranking by mean winrate (12 games/pair ±14%) ===")
for avg, worst, i in rank:
    print(f"  {avg*100:5.1f}%  worst={worst*100:4.0f}%  {labels[i]}")

from collections import defaultdict
arch_wr = defaultdict(list)
for i in range(n):
    for j in range(n):
        if i != j and wr[i][j] is not None:
            arch_wr[labels[i].split("|")[0].split(" / ")[0]].append(wr[i][j])
print("\n=== archetype-level ===")
for a, v in sorted(arch_wr.items(), key=lambda kv: -statistics.mean(kv[1])):
    print(f"  {statistics.mean(v)*100:5.1f}%  {a}")
