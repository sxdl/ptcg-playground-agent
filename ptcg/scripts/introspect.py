"""Policy introspection: behavior profiling of a trained checkpoint."""
import argparse, json, random, statistics
from collections import Counter, defaultdict
from pathlib import Path
import torch

from ptcg.model import PolicyValueNet
from ptcg.decks import load_sample_deck
from ptcg.envs.cg_env import play_game
from ptcg.scripts.train import NetAgent
from ptcg.agents import RandomAgent

SEL = {0:"MAIN",1:"CARD",2:"ATTACHED",3:"CARD_OR_ATT",4:"ENERGY",5:"SKILL",6:"ATTACK_SEL",7:"EVOLVE_SEL",8:"COUNT",9:"YES_NO",10:"SPEC_COND"}
OPT = {0:"NUMBER",1:"YES",2:"NO",3:"CARD",4:"TOOL",5:"ENERGY_CARD",6:"ENERGY",7:"PLAY",8:"ATTACH",9:"EVOLVE",10:"ABILITY",11:"DISCARD",12:"RETREAT",13:"ATTACK",14:"END",15:"SKILL",16:"SPEC_COND"}

names = {}
with open("ptcg/data/card_table.csv", newline="", encoding="utf-8-sig") as f:
    import csv
    for r in csv.DictReader(f):
        names[int(r["Card ID"])] = r["Card Name"]

def opt_desc(sel, idx):
    o = sel["option"][idx]
    t = OPT.get(o["type"], str(o["type"]))
    cid = o.get("cardId")
    extra = names.get(cid, "") if cid else ""
    if o.get("type") == 13:  # ATTACK
        extra = "attack"
    return f"{t}{'('+extra+')' if extra else ''}"

class Recorder:
    def __init__(self):
        self.decisions = []   # (turn, sel_type, chosen_desc, value, n_opt)
        self.games = []       # per-game list of readable lines

    def record(self, turn, sel, idx, value, desc, agent="model"):
        self.decisions.append(dict(turn=turn, st=sel["type"], opt=OPT.get(sel["option"][idx]["type"], "?"),
                                   card=names.get(sel["option"][idx].get("cardId") or 0, ""),
                                   value=value, agent=agent))
        self.games[-1].append(f"T{turn}: {desc}")

class ModelAgent:
    """greedy + full decision logging"""
    def __init__(self, net, device, rec):
        self.net, self.device, self.rec = net, device, rec
        self.name = "model"
    def act(self, obs):
        from ptcg.encode import encode_decision
        f = encode_decision(obs); f["action"] = []
        b = self.net.collate([f]); b = {k: v.to(self.device) for k, v in b.items()}
        with torch.no_grad():
            logits, value, _ = self.net._forward(b)
            ov = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
            ov[: int(b["n_opt"][0])] = True
            probs = torch.softmax(logits.masked_fill(~ov, -1e9), dim=-1)[0]
        sel = obs["select"]; n = len(sel["option"])
        k = min(int(sel["maxCount"]), n)
        idx = torch.topk(probs, k).indices.tolist()
        p0 = float(probs[idx[0]])
        turn = obs["current"]["turn"] if obs.get("current") else 0
        stype = SEL.get(sel["type"], str(sel["type"]))
        self.rec.record(turn, sel, idx[0], float(value[0]),
                        f"{stype} -> {opt_desc(sel, idx[0])} (p={p0:.2f})", agent=self.name)
        return idx

class RandAgentLogged(RandomAgent):
    def __init__(self, seed, rec):
        super().__init__(seed); self.rec = rec; self.name = "random"
    def act(self, obs):
        sel = obs["select"]; n = len(sel["option"])
        k = min(int(sel["maxCount"]), n)
        idx = self.rng.sample(range(n), k)
        turn = obs["current"]["turn"] if obs.get("current") else 0
        self.rec.record(turn, sel, idx[0], 0.0,
                        f"{SEL.get(sel['type'],'?')} -> {opt_desc(sel, idx[0])}", agent="random")
        return idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--narrative-games", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = PolicyValueNet().to(device)
    ck = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(ck["model"]); net.eval()
    print(f"ckpt iter={ck.get('iter')} device={device}")

    deck = load_sample_deck()
    rec = Recorder()
    ma = ModelAgent(net, device, rec)
    ra = RandAgentLogged(args.seed + 7, rec)

    # ---- game 1: full narrative ----
    rec.games.append([])
    w, d, _ = play_game(deck, deck, ma, ra)
    narrative = list(rec.games[-1]) if rec.games[-1] else []
    print("=== GAME 1 NARRATIVE (model seat0 vs random seat1) ===")
    for line in narrative: print(" ", line)
    print(f"  -> winner={w} decisions={d}")
    n1 = len(narrative)

    # ---- remaining games: model vs model + model vs random mix ----
    for i in range(1, args.games):
        rec.games.append([])
        ra2 = RandAgentLogged(args.seed + 100 + i, rec)
        mb = ModelAgent(net, device, rec)
        if i % 2 == 0:
            w, d, _ = play_game(deck, deck, mb, ra2)
        else:
            w, d, _ = play_game(deck, deck, ra2, mb)
    print(f"total games: {args.games}")

    # ---- aggregates: per-agent ----
    def summarize(agent, dec_list):
        main = [x for x in dec_list if x["st"] == 0 and x["agent"] == agent]
        print(f"\n=== agent={agent}: decisions={len([x for x in dec_list if x['agent']==agent])}, MAIN={len(main)} ===")
        for lo, hi, tag in ((1,3,"T1-3"), (4,8,"T4-8"), (9,99,"T9+")):
            c = Counter()
            for x in main:
                if lo <= x["turn"] <= hi:
                    c[x["opt"]] += 1
            tot = sum(c.values()) or 1
            print(f"  {tag}: " + ", ".join(f"{k}={v}({v/tot*100:.0f}%)" for k, v in c.most_common(8)))
        if main:
            v = [x["value"] for x in main if x["value"]]
            if v: print(f"  mean predicted value: {statistics.mean(v):+.3f} (n={len(v)})")

    summarize("model", rec.decisions)
    summarize("random", rec.decisions)

if __name__ == "__main__":
    main()
