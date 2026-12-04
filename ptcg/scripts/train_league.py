import argparse, json, os, random, time, itertools, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from ptcg.model import PolicyValueNet
from ptcg.decks import top_ladder_decks
from ptcg.envs.cg_env import CGGame
from ptcg.encode import encode_decision

GAMMA = 0.999
CLIP = 0.2
VF_COEF = 0.5
ENT_COEF = 1e-4
MAX_DEC = 1000

_names = {}
try:
    import csv
    with open("ptcg/data/card_table.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            _names[int(r["Card ID"])] = r["Card Name"]
except Exception:
    pass


class LeaguePolicy:
    def __init__(self, idx, deck_cards, archetype, device, init_state, lr):
        self.idx = idx
        self.deck = deck_cards
        self.archetype = archetype
        self.device = device
        self.net = PolicyValueNet().to(device)
        self.net.load_state_dict(init_state)
        self.optim = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.games = 0
        self.wins = 0


def play_matchup(net_a, net_b, deck_a, deck_b, device, n_games, max_dec):
    sa, sb = [], []
    wins_a = 0
    for g in range(n_games):
        if g % 2 == 0:
            d0, d1 = deck_a, deck_b
        else:
            d0, d1 = deck_b, deck_a
        game = CGGame(d0, d1, max_decisions=max_dec)
        obs = game.reset()
        done = False
        decisions = 0
        traj_a, traj_b = [], []
        while not done:
            cur = obs.get("current") or {}
            seat = cur.get("yourIndex", 0)
            turn = cur.get("turn", 0)
            tag = "a" if seat == 0 else "b"
            net = net_a if tag == "a" else net_b
            feats = encode_decision(obs)
            feats["action"] = []
            feats["turn"] = turn
            feats["agent"] = tag
            b = net.collate([feats])
            b = {k: v.to(device) for k, v in b.items()}
            with torch.no_grad():
                logits, value, _ = net._forward(b)
                probs = torch.softmax(logits, dim=-1)[0]
            n_opt = min(int(b["max_count"][0]), int(feats["n_opt"]))
            k = max(1, n_opt)
            idx = torch.topk(probs, k).indices.tolist()
            feats["action"] = idx
            feats["value"] = float(value[0])
            if tag == "a":
                sa.append(feats)
            else:
                sb.append(feats)
            try:
                res = game.step(idx)
            obs = res.obs
            done = res.done
            winner = res.winner
            except (IndexError, ValueError):
                idx = [0]  # fallback: first option is always valid
                try:
                    res = game.step(idx)
            obs = res.obs
            done = res.done
            winner = res.winner
                except Exception:
                    break
            decisions += 1
            if done:
                r = 1.0 if winner == 0 else (-1.0 if winner == 1 else 0.0)
                for s in sa: s["reward"] = r
                for s in sb: s["reward"] = -r
                if winner == 0: wins_a += 1
                break
            if decisions >= max_dec:
                for s in sa: s["reward"] = 0.0
                for s in sb: s["reward"] = 0.0
                break
        game.close()
    return sa, sb, wins_a


def compute_old_logp(net, samples, device):
    with torch.no_grad():
        for start in range(0, len(samples), 256):
            mb = samples[start:start+256]
            batch = net.collate(mb)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits, value, _ = net._forward(batch)
            logp_all = F.log_softmax(logits, dim=-1)
            idx = batch["action_idx"]
            for j, s in enumerate(mb):
                a = idx[j, 0].item()
                s["old_logp"] = float(logp_all[j, min(a, logp_all.shape[1]-1)]) if a < logp_all.shape[1] else 0.0


def compute_gae(samples, gamma=GAMMA):
    G = 0.0
    for t in range(len(samples)-1, -1, -1):
        G = samples[t].get("reward", 0) + gamma * G
        samples[t]["ret"] = G
        samples[t]["adv"] = G - samples[t].get("value", 0)


def ppo_update(net, opt, samples, device, epochs=2, minibatch=256):
    if not samples: return dict(pi_loss=0, v_loss=0, ent=0, steps=0)
    adv = np.array([s["adv"] for s in samples], dtype=np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for i, s in enumerate(samples): s["adv_n"] = float(adv[i])
    idxs = list(range(len(samples)))
    stats = dict(pi_loss=0.0, v_loss=0.0, ent=0.0, steps=0)
    for ep in range(epochs):
        random.shuffle(idxs)
        for start in range(0, len(idxs), minibatch):
            mb = [samples[i] for i in idxs[start:start+minibatch]]
            if len(mb) < 4: continue
            batch = net.collate(mb)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits, value, _ = net._forward(batch)
            logp_all = F.log_softmax(logits, dim=-1)
            idx_t = batch["action_idx"]
            logp_taken = logp_all.gather(1, idx_t.clamp(0, logp_all.shape[1]-1))
            logp = logp_taken.sum(-1) / max(idx_t.ne(-1).sum(-1), 1).clamp(min=1)
            old = torch.tensor([s.get("old_logp", 0.0) for s in mb], device=device)
            advn = torch.tensor([s["adv_n"] for s in mb], device=device)
            ret = torch.tensor([s["ret"] for s in mb], device=device)
            ratio = (logp - old).clamp(-40, 40).exp().clamp(1e-8, 10.0)
            s1 = ratio * advn; s2 = torch.clamp(ratio, 1-CLIP, 1+CLIP) * advn
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = 0.5 * (value - ret).pow(2).mean()
            probs = logp_all.exp()
            ent = -(probs * logp_all.clamp(-1e9, 1e9)).sum(-1).mean()
            loss = pi_loss + VF_COEF * v_loss - ENT_COEF * ent
            if not torch.isfinite(loss): continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            stats["pi_loss"] += float(pi_loss); stats["v_loss"] += float(v_loss)
            stats["ent"] += float(ent); stats["steps"] += 1
    n = max(stats["steps"], 1)
    return {k: round(stats[k]/n, 4) for k in ("pi_loss","v_loss","ent")}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--n-policies", type=int, default=30)
    ap.add_argument("--games-per-matchup", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--run-dir", default="runs/league")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    init_ckpt = torch.load(args.init_ckpt, map_location=device)
    init_state = init_ckpt["model"]
    decks = top_ladder_decks(args.n_policies)
    n = len(decks)
    policies = [PolicyValueNet().to(device) for _ in range(n)]
    for p in policies: p.load_state_dict(init_state)
    optims = [torch.optim.AdamW(p.parameters(), lr=args.lr, weight_decay=1e-4) for p in policies]
    print(f"league: {n} policies on {device}", flush=True)

    matchups = list(itertools.combinations(range(n), 2))
    log_path = run_dir / "log.jsonl"

    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        per_policy = {i: [] for i in range(n)}
        total_games = 0
        per_policy_samples = {i: [] for i in range(n)}
        for mi, (pi, pj) in enumerate(matchups):
            na, nb = policies[pi], policies[pj]
            da, db = decks[pi]["cards"], decks[pj]["cards"]
            sa, sb, wa = play_matchup(na, nb, da, db, device, args.games_per_matchup, MAX_DEC)
            for s in sa: s["policy_idx"] = pi
            for s in sb: s["policy_idx"] = pj
            per_policy_samples[pi] = per_policy_samples.get(pi, [])
            per_policy_samples[pi].extend(sa)
            per_policy_samples[pj] = per_policy_samples.get(pj, [])
            per_policy_samples[pj].extend(sb)
            total_games += len(sa) + len(sb)
            if (mi+1) % 50 == 0:
                print(f"  matchups {mi+1}/{len(matchups)}", flush=True)

        # PPO update for each policy
        for pi in range(n):
            s = per_policy_samples.get(pi, [])
            if len(s) < 32: continue
            compute_old_logp(policies[pi], s, device)
            compute_gae(s)
            st = ppo_update(policies[pi], optims[pi], s, device, args.epochs, args.minibatch)
            print(f"  policy {pi}: steps={st[chr(115)+chr(116)+chr(101)+chr(112)+chr(115)]}", flush=True)

        dt = time.time() - t0
        rec = dict(round=rnd, secs=round(dt,1), games=total_games)
        print(json.dumps(rec), flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if rnd % 5 == 0 or rnd == args.rounds:
            for pi in range(n):
                torch.save(dict(model=policies[pi].state_dict(), round=rnd, policy_idx=pi),
                           run_dir / f"policy_{pi:02d}_r{rnd}.pt")
            print(f"saved {n} checkpoints", flush=True)


if __name__ == "__main__":
    main()
