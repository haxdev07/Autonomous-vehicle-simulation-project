"""Train the driving policy: imitation (copy the expert) first, then PPO fine-tuning.

    python train.py                       # quick default (~10 min on CPU)
    python train.py --ppo-steps 2000000   # long run, use a free Colab/Kaggle machine
"""
import argparse, os, time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from vvsim import VirtualVehicleEnv
from vvsim.bc import collect_expert, collect_dagger, bc_train
from vvsim.runner import evaluate, model_policy


def build_model(env, seed=0):
    return PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
               n_steps=512, batch_size=256, learning_rate=1e-4, gamma=0.99, ent_coef=0.0,
               policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-episodes", type=int, default=60)
    ap.add_argument("--bc-epochs", type=int, default=40)
    ap.add_argument("--dagger-rounds", type=int, default=4)
    ap.add_argument("--dagger-episodes", type=int, default=40)
    ap.add_argument("--ppo-steps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--out", default="models/policy.zip")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    env = make_vec_env(VirtualVehicleEnv, n_envs=a.n_envs, seed=a.seed)
    model = build_model(env, a.seed)
    eval_env, eval_seeds = VirtualVehicleEnv(), list(range(100, 100 + a.eval_episodes))   # held-out tracks

    t = time.time()
    print(f"[1/3] collecting expert data ({a.bc_episodes} episodes)")
    obs, act = collect_expert(VirtualVehicleEnv(), a.bc_episodes, seed=a.seed)
    print(f"      {len(obs)} samples in {time.time() - t:.0f}s")
    print("[2/3] imitation learning (+ DAgger)")
    bc_train(model, obs, act, epochs=a.bc_epochs)
    s, _ = evaluate(eval_env, model_policy(model), eval_seeds)
    print("      after imitation:", s)
    for r in range(a.dagger_rounds):   # DAgger: learner drives, expert labels its mistakes
        o2, a2 = collect_dagger(VirtualVehicleEnv(), model, a.dagger_episodes, beta=0.3 if r == 0 else 0.0, seed=r + 1)
        obs, act = np.concatenate([obs, o2]), np.concatenate([act, a2])
        bc_train(model, obs, act, epochs=a.bc_epochs, log=lambda *_: None)
        s, _ = evaluate(eval_env, model_policy(model), eval_seeds)
        print(f"      DAgger round {r + 1}: {len(obs)} samples | lap_rate {s['lap_rate']:.2f} | progress {s['mean_progress_m']:.1f} m")

    # keep the best checkpoint: PPO fine-tuning must never leave us worse than imitation alone
    best = s["lap_rate"] + 1e-3 * s["mean_progress_m"]
    model.save(a.out)
    if a.ppo_steps > 0:
        chunks = 5
        print(f"[3/3] PPO fine-tuning, {a.ppo_steps} steps in {chunks} chunks (best checkpoint is kept)")
        for c in range(chunks):
            model.learn(total_timesteps=a.ppo_steps // chunks, reset_num_timesteps=False)
            s, _ = evaluate(eval_env, model_policy(model), eval_seeds)
            score = s["lap_rate"] + 1e-3 * s["mean_progress_m"]
            kept = score > best
            if kept:
                best = score
                model.save(a.out)
            print(f"      chunk {c + 1}/{chunks}: lap_rate {s['lap_rate']:.2f} progress {s['mean_progress_m']:.1f} m {'<- saved' if kept else ''}")
    print("final model:", a.out, f"({time.time() - t:.0f}s total)")


if __name__ == "__main__":
    main()
