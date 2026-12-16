from functools import lru_cache
from pathlib import Path
import sys


def _bundle_root():
    source = Path(_bundle_root.__code__.co_filename).resolve().parent
    for root in (source, Path("/kaggle_simulations/agent"), Path.cwd()):
        if (root / "deck.csv").is_file() and (root / "policy.pt").is_file():
            return root
    raise FileNotFoundError("could not locate the agent files")


_ROOT = _bundle_root()
_DECK = tuple(map(int, (_ROOT / "deck.csv").read_text(encoding="ascii").splitlines()))
if len(_DECK) != 60:
    raise ValueError("the deck must contain 60 card IDs")

sys.path.insert(0, str(_ROOT))
try:
    from _ptcg_submit.stage1_encode import VisibleHistory, encode_decision
    from _ptcg_submit.stage1_model import CHECKPOINT_FORMAT, ModelConfig, StageOneNet
finally:
    sys.path.pop(0)

import numpy as np
import torch


_RNG = np.random.default_rng(0)
_HISTORY = None
_GAME = None


@lru_cache(maxsize=1)
def _policy():
    torch.set_num_threads(1)
    checkpoint = torch.load(_ROOT / "policy.pt", map_location="cpu", weights_only=True)
    if checkpoint["format"] != CHECKPOINT_FORMAT:
        raise ValueError("incompatible Stage One checkpoint")
    model = StageOneNet(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().requires_grad_(False), checkpoint["history_events"]


def agent(obs_dict):
    global _GAME, _HISTORY
    if obs_dict.get("select") is None:
        _GAME = _HISTORY = None
        return list(_DECK)

    current = obs_dict["current"]
    game = (current.get("round"), current["yourIndex"])
    model, history_events = _policy()
    if _GAME != game or _HISTORY is None or current["turn"] < _HISTORY.turn:
        _GAME = game
        _HISTORY = VisibleHistory(history_events)
    _HISTORY.observe(obs_dict)
    sample = encode_decision(obs_dict, _DECK, _HISTORY)
    action, *_ = model.infer([sample], "cpu", _RNG, deterministic=True)[0]
    return [int(index) for index in action]
