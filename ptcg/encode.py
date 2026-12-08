"""Observation -> numpy tensors. Runs inside worker processes (numpy only)."""
from __future__ import annotations

import numpy as np

# ---- capacity constants ----
T_GLOBAL = 0
T_MY_BOARD = 1       # 1..9   active + 8 bench
T_OPP_BOARD = 10     # 10..18
T_STADIUM = 19
T_MY_HAND = 20       # 20..31 (12)
T_OPP_SUM = 32       # 32..43 (12 distinct opponent-known ids)
T_OPTIONS = 44       # options appended after 44
T_STATIC = 44        # number of non-option token slots
O_PAD = 32           # default option slots; larger selections expand as needed
F_TOK = 16           # per-token float features
F_OPT = 12           # per-option float features
F_GLB = 48

ROLE_GLB, ROLE_BOARD, ROLE_HAND, ROLE_OPpsUM, ROLE_OPT = range(5)

_COND = ("poisoned", "burned", "asleep", "paralyzed", "confused")


def _player_vec(ps: dict, primes_left: int) -> list[float]:
    v = [
        len(ps.get("prize") or []) / 6.0,
        ps.get("deckCount", 0) / 60.0,
        ps.get("handCount", 0) / 24.0,
        len(ps.get("discard") or []) / 60.0,
        len(ps.get("bench") or []) / 8.0,
        ps.get("benchMax", 5) / 8.0,
    ]
    v += [1.0 if ps.get(c) else 0.0 for c in _COND]
    return v


def _board_tokens(out_feat, out_cid, players: list[dict], base: int):
    """write my(1..9) and opp(10..18) board pokemon tokens"""
    for pi, prefix in ((0, T_MY_BOARD), (1, T_OPP_BOARD)):
        ps = players[pi]
        slots = list(ps.get("active") or []) + list(ps.get("bench") or [])
        for j in range(9):
            pos = base + pi * 9 + j
            if j >= len(slots) or slots[j] is None:
                continue
            p = slots[j]
            f = np.zeros(F_TOK, dtype=np.float32)
            f[0] = min(p.get("hp", 0) / 300.0, 2.0)
            f[1] = (p.get("maxHp", 1) or 1) / 320.0
            f[2] = len(p.get("energies") or []) / 8.0
            f[3] = len(p.get("tools") or []) / 2.0
            f[4] = 1.0 if p.get("appearThisTurn") else 0.0
            f[5] = pi  # owner (0=me,1=opp from actor's view)
            f[11] = 1.0  # role board
            out_feat[pos] = f
            out_cid[pos] = p.get("id", 0)


def encode_decision(obs: dict) -> dict[str, np.ndarray]:
    """Encode all selectable options in engine index order."""
    cur = obs.get("current") or {}
    sel = obs.get("select") or {}
    players = cur.get("players") or [{}, {}]
    me, opp = players[0], players[1]
    my_idx = cur.get("yourIndex", 0)
    if my_idx == 1:
        me, opp = opp, me

    g = np.zeros(F_GLB, dtype=np.float32)
    g[0] = cur.get("turn", 0) / 40.0
    g[1] = cur.get("turnActionCount", 0) / 20.0
    g[2] = len(me.get("prize") or []) / 6.0
    g[3] = len(opp.get("prize") or []) / 6.0
    g[4] = (len(opp.get("prize") or []) - len(me.get("prize") or [])) / 6.0
    g[5] = me.get("deckCount", 0) / 60.0
    g[6] = opp.get("deckCount", 0) / 60.0
    g[7] = me.get("handCount", 0) / 24.0
    g[8] = opp.get("handCount", 0) / 24.0
    g[9] = len(me.get("discard") or []) / 60.0
    g[10] = len(opp.get("discard") or []) / 60.0
    g[11] = len(me.get("bench") or []) / 8.0
    g[12] = len(opp.get("bench") or []) / 8.0
    flags = [
        cur.get("supporterPlayed"), cur.get("energyAttached"),
        cur.get("stadiumPlayed"), cur.get("retreated"),
        cur.get("turn", 99) <= 2, cur.get("firstPlayer", 0) == -1,
        bool(me.get("active")), bool(opp.get("active")),
    ]
    g[13:21] = [1.0 if f else 0.0 for f in flags]
    g[21] = 1.0 if (me.get("active") or [None])[0] else 0.0
    g[22] = 1.0 if (me.get("active") or [None])[0] is None and me.get("active") else 0.0
    g[23] = 1.0 if cur.get("stadium") else 0.0
    st = (cur.get("stadium") or [None])[0]
    g[24] = 1.0 if st is not None and st.get("playerIndex") == my_idx else 0.0
    opts = sel.get("option") or []
    n_opt = len(opts)
    option_slots = max(n_opt, O_PAD)
    token_slots = T_OPTIONS + option_slots
    g[25] = len(opts) / 64.0
    g[26] = sel.get("minCount", 0) / 10.0
    g[27] = sel.get("maxCount", 0) / 10.0
    g[28] = 1.0 if sel.get("maxCount", 1) > 1 else 0.0
    g[29] = (sel.get("remainEnergyCost", 0) or 0) / 6.0
    g[30] = (sel.get("remainDamageCounter", 0) or 0) / 8.0
    g[31] = sel.get("type", 0) / 64.0
    g[32] = sel.get("context", 0) / 64.0
    for k, c in enumerate(_COND):
        g[33 + k] = 1.0 if me.get(c) else 0.0
        g[38 + k] = 1.0 if opp.get(c) else 0.0
    g[43] = len([c for c in (opp.get("discard") or []) if c is not None]) / 30.0

    feat = np.zeros((token_slots, F_TOK), dtype=np.float32)
    cid = np.zeros(token_slots, dtype=np.int64)   # 0 = pad
    feat[T_GLOBAL, 11] = 1.0                # role global
    _board_tokens(feat, cid, [me, opp], T_MY_BOARD)
    if st is not None:
        feat[T_STADIUM, 11] = 1.0
        cid[T_STADIUM] = st.get("id", 0)
    # my hand (we always see our own hand from actor's perspective)
    hand = me.get("hand") or []
    for j, c in enumerate(hand[: T_OPP_SUM - T_MY_HAND]):
        pos = T_MY_HAND + j
        feat[pos, 11] = 1.0  # role hand
        feat[pos, 12] = 1.0  # in-hand flag
        cid[pos] = c.get("id", 0)
    # opponent public summaries: distinct ids in discard
    seen: list[int] = []
    for c in (opp.get("discard") or []):
        if c is None:
            continue
        i = c.get("id", 0)
        if i and i not in seen:
            seen.append(i)
    for j, i in enumerate(seen[: T_STATIC - T_OPP_SUM]):
        pos = T_OPP_SUM + j
        feat[pos, 11] = 1.0
        feat[pos, 13] = 1.0  # opp-known flag
        cid[pos] = i

    # ---- option tokens ----
    ofeat = np.zeros((option_slots, F_OPT), dtype=np.float32)
    ocid = np.zeros(option_slots, dtype=np.int64)
    t0 = T_OPTIONS
    for j, o in enumerate(opts):
        f = ofeat[j]
        f[0] = o.get("type", 0) / 64.0
        f[1] = (o.get("number") or 0) / 16.0
        f[2] = (o.get("index") or 0) / 32.0
        f[3] = (o.get("count") or 0) / 8.0
        f[4] = (o.get("playerIndex") or 0)
        f[5] = (o.get("area") or 0) / 12.0
        f[6] = (o.get("inPlayArea") or 0) / 12.0
        f[7] = (o.get("inPlayIndex") or 0) / 16.0
        f[8] = (o.get("attackId") or 0) / 64.0
        f[9] = 1.0 if o.get("cardId") else 0.0
        f[10] = sel.get("maxCount", 1) / 8.0
        f[11] = sel.get("minCount", 0) / 8.0
        if o.get("cardId"):
            ocid[j] = o["cardId"]
        pos = t0 + j
        feat[pos, 14] = 1.0  # role option
        feat[pos, 15] = 1.0
        cid[pos] = o.get("cardId") or 0

    token_mask = np.zeros(token_slots, dtype=np.bool_)
    token_mask[: T_STATIC] = True
    token_mask[t0 : t0 + n_opt] = True

    # numeric hygiene: NaN/Inf must never enter the network
    g = np.nan_to_num(g, nan=0.0, posinf=1e4, neginf=-1e4)
    feat = np.nan_to_num(feat, nan=0.0, posinf=1e4, neginf=-1e4)
    ofeat = np.nan_to_num(ofeat, nan=0.0, posinf=1e4, neginf=-1e4)
    return {
        "global": g,
        "token_feat": feat,
        "token_cid": cid,
        "token_mask": token_mask,
        "opt_feat": ofeat,
        "opt_cid": ocid,
        "n_opt": np.int32(n_opt),
        "min_count": np.int32(sel.get("minCount", 0)),
        "max_count": np.int32(sel.get("maxCount", 1)),
    }
