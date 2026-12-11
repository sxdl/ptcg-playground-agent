"""Play a local human match against a Stage One policy and export the decision trace."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ptcg.envs.cg_env import CGGame
from ptcg.stage1_encode import VisibleHistory
from ptcg.stage1_eval import EvaluationPolicy, decision_record


def read_deck(path):
    cards = [int(card) for card in path.read_text(encoding="utf-8-sig").replace(",", " ").split()]
    if len(cards) != 60:
        raise ValueError(f"{path} must contain 60 card IDs")
    return cards


def human_action(obs, annotate):
    select = obs["select"]
    print(json.dumps({key: obs[key] for key in ("current", "logs")}, ensure_ascii=False))
    for index, option in enumerate(select["option"]):
        print(f"{index}  {json.dumps(option, ensure_ascii=False)}")
    while True:
        answer = input(f"Select {select['minCount']}–{select['maxCount']} option indices, or 'flag NOTE' > ").strip()
        if answer.lower().startswith("flag "):
            annotate(answer[5:])
            continue
        try:
            action = [int(token) for token in answer.replace(",", " ").split()]
        except ValueError:
            print("Enter option indices separated by spaces.")
            continue
        if (select["minCount"] <= len(action) <= select["maxCount"] and len(set(action)) == len(action)
                and all(0 <= index < len(select["option"]) for index in action)):
            return action
        print("Selection is outside the menu bounds or repeats an option.")


def play_human(policy, decks, human_seat, seed, max_decisions, deterministic, replay, input_action=human_action):
    history = VisibleHistory(policy.history_events)
    rng = np.random.default_rng(seed)
    replay.update(human_seat=human_seat, seed=seed, decks=decks, decisions=[], annotations=[])
    replay["reason"] = "interrupted"

    def annotate(note):
        replay["annotations"].append(dict(at_decision=len(replay["decisions"]), note=note))

    with CGGame(*decks, max_decisions=max_decisions) as game:
        obs = game.reset()
        while True:
            seat = obs["current"]["yourIndex"]
            if seat == human_seat:
                action = input_action(obs, annotate)
            else:
                history.observe(obs)
                action = policy.act(obs, decks[seat], history, rng, deterministic)
            replay["decisions"].append(decision_record(obs, action))
            try:
                step = game.step(action)
            except (IndexError, ValueError):
                replay["reason"] = "engine_rejected_action"
                raise
            if step.done:
                replay.update(result=step.winner, reason="terminal" if step.winner in (0, 1, 2)
                              else "decision_limit" if step.winner == -2 else "no_successor",
                              final_observation={key: step.obs[key] for key in ("current", "logs") if key in step.obs})
                return
            obs = step.obs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--human-deck", required=True, type=Path)
    parser.add_argument("--policy-deck", required=True, type=Path)
    parser.add_argument("--human-seat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--replay", required=True, type=Path)
    args = parser.parse_args()
    if args.replay.exists() or args.seed < 0 or args.max_decisions < 1:
        parser.error("choose a new replay path, a nonnegative seed, and a positive decision limit")
    torch.set_num_threads(2)
    policy = EvaluationPolicy.load(args.policy, "cpu")
    decks = [read_deck(args.human_deck), read_deck(args.policy_deck)]
    if args.human_seat == 1:
        decks.reverse()
    replay = dict(policy=str(args.policy), inference="stochastic" if args.stochastic else "greedy")
    args.replay.parent.mkdir(parents=True, exist_ok=True)
    try:
        play_human(policy, decks, args.human_seat, args.seed, args.max_decisions, not args.stochastic, replay)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        with args.replay.open("x", encoding="utf-8") as stream:
            json.dump(replay, stream, ensure_ascii=False)
        print(f"Replay saved to {args.replay}")
    print(f"Result {replay.get('result')} ({replay['reason']})")


if __name__ == "__main__":
    main()
