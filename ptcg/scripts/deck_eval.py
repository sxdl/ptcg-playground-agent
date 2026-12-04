"""Sequential evaluation: trained ckpt pilots every candidate deck vs a fixed meta panel."""
import argparse, json, time
import torch
from ptcg.model import PolicyValueNet
from ptcg.decks import load_deck_pool
from ptcg.envs.cg_env import play_game
from ptcg.scripts.train import NetAgent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games-each", type=int, default=8)   # vs each panel deck; 12 panel x 8 = 96/candidate
    ap.add_argument("--panel-size", type=int, default=12)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="deck_eval_results.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = PolicyValueNet().to(device)
    ck = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(ck["model"]); net.eval()
    print(f"ckpt iter={ck.get('iter')} device={device}", flush=True)

    pool = load_deck_pool()
    ladder = sorted([d for d in pool if d["source"] == "ladder"], key=lambda d: -d.get("matches", 0))
    panel, seen = [], {}
    for d in ladder:
        a = d["archetype"]
        if seen.get(a, 0) < 1:
            panel.append(d["cards"]); seen[a] = 1
        if len(panel) >= args.panel_size: break

    cands = pool[args.start:] if not args.limit else pool[args.start:args.start+args.limit]
    agent = NetAgent(net, device)
    results = []
    t0 = time.time()
    for k, d in enumerate(cands):
        wins = 0; games = 0; per = []
        for pi, pdeck in enumerate(panel):
            pw = 0
            for rep in range(args.games_each):
                if (pi * args.games_each + rep) % 2 == 0:
                    w, _, _ = play_game(d["cards"], pdeck, agent, agent)
                    if w == 0: pw += 1
                else:
                    w, _, _ = play_game(pdeck, d["cards"], agent, agent)
                    if w == 1: pw += 1
                games += 1
            per.append(pw)
        wins += pw
        results.append(dict(idx=args.start + k, wins=wins, games=games,
                            wr=round(wins / games, 4), arch=d.get("archetype", "?"),
                            source=d.get("source", "?"), matches=d.get("matches", 0), per=per))
        if (k + 1) % 25 == 0 or k + 1 == len(cands):
            el = time.time() - t0
            print(f"[eval] {k+1}/{len(cands)} decks  games={games}  "
                  f"elapsed={el:.0f}s  rate={games/el:.1f} g/s", flush=True)
    json.dump(results, open(args.out, "w", encoding="utf-8"))
    print("saved", args.out, flush=True)

if __name__ == "__main__":
    main()
