"""Evaluate a driver and save a picture of one run (true path + the vehicle's own memory map).

    python evaluate.py --policy expert
    python evaluate.py --policy model --model models/policy.zip --png run.png
    python evaluate.py --policy numpy --model models/policy_numpy.npz
"""
import argparse, json
import numpy as np
from vvsim import VirtualVehicleEnv, PathMemory
from vvsim.runner import evaluate, run_episode, expert_policy, random_policy, model_policy, callable_policy
from vvsim.render import save_episode_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["expert", "random", "model", "numpy"], default="expert")
    ap.add_argument("--model", default="models/policy.zip")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--png", default="run.png")
    ap.add_argument("--seed-start", type=int, default=100, help="first track seed (training eval used 100-119)")
    ap.add_argument("--memory-out", default="")
    a = ap.parse_args()

    if a.policy == "expert":
        pol = expert_policy
    elif a.policy == "random":
        pol = random_policy
    elif a.policy == "model":
        from stable_baselines3 import PPO
        pol = model_policy(PPO.load(a.model, device="cpu"))
    else:
        from vvsim.numpy_policy import NumpyPolicy
        pol = callable_policy(NumpyPolicy(a.model))

    env = VirtualVehicleEnv()
    seeds = list(range(a.seed_start, a.seed_start + a.episodes))
    summary, _ = evaluate(env, pol, seeds)
    print(json.dumps(summary, indent=2))

    mem = PathMemory()
    r = run_episode(env, pol, seeds[0], memory=mem, record=True)
    save_episode_png(a.png, env.world, r["traj"], mem, title=f"(seed {r['track_seed']}, lap={r['lap']})")
    if a.memory_out:
        mem.save(a.memory_out)
    print("picture:", a.png)


if __name__ == "__main__":
    main()
