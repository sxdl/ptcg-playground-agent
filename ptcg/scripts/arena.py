"""Evaluate a checkpoint vs random / vs another checkpoint.

  python -m ptcg.scripts.arena --ckpt runs/stage1/ckpt_best.pt --games 200 --vs random
"""
from __future__ import annotations

import argparse
import time

import torch

from ptcg.agents import RandomAgent
from ptcg.decks import load_sample_deck
from ptcg.envs.cg_env import play_game
from ptcg.model import PolicyValueNet
from ptcg.scripts.train import NetAgent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--vs", type=str, default="random")
    ap.add_argument("--deck", type=str, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = PolicyValueNet().to(device)
    ck = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(ck["model"])
    net.eval()
    deck = load_sample_deck()
    wins = {0: 0, 1: 0, 2: 0}
    t0 = time.time()
    for i in range(args.games):
        if args.vs == "random":
            opp = RandomAgent(seed=999 + i)
        else:
            opp_net = PolicyValueNet().to(device)
            ck2 = torch.load(args.vs, map_location=device)
            opp_net.load_state_dict(ck2["model"]); opp_net.eval()
            opp = NetAgent(opp_net, device)
        if i % 2 == 0:
            w, _, _ = play_game(deck, deck, NetAgent(net, device), opp)
            wins[0 if w == 0 else (2 if w in (2, -2) else 1)] += 1
        else:
            w, _, _ = play_game(deck, deck, opp, NetAgent(net, device))
            wins[1 if w == 0 else (2 if w in (2, -2) else 0)] += 1
    dt = time.time() - t0
    n = args.games
    print(f"games={n} time={dt:.0f}s")
    print(f"model wins: {wins[0]} ({100*wins[0]/n:.1f}%)  opp wins: {wins[1]} ({100*wins[1]/n:.1f}%)  draws: {wins[2]}")


if __name__ == "__main__":
    main()
