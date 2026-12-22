"""Self-training loop: the vehicle drives, logs everything, finds where it fails, and retrains on those places.

Each round:
  1. DRIVE   run the current policy on fresh random roads, log every step (obs, action, reward) to logs/
  2. FIND    roads where it crashed go into a failure bank (the exact track seeds, so they replay identically)
  3. LEARN   PPO continues, with half of the training roads drawn from the failure bank
  4. SAVE    model + metrics, so you can watch it improve

    python self_train.py --rounds 5 --steps-per-round 100000 --model models/policy.zip
"""
import argparse, json, os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from vvsim import VirtualVehicleEnv
from vvsim.runner import run_episode, model_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/policy.zip")
    ap.add_argument("--out", default="models/policy_selftrained.zip")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps-per-round", type=int, default=100_000)
    ap.add_argument("--drive-episodes", type=int, default=30)
    ap.add_argument("--n-envs", type=int, default=4)
    a = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    model = PPO.load(a.model, device="cpu")
    bank, history = [], []
    rng = np.random.default_rng(123)
    probe = VirtualVehicleEnv()

    for rnd in range(a.rounds):
        # 1. DRIVE + log
        seeds = [int(s) for s in rng.integers(0, 2 ** 31 - 1, a.drive_episodes)]
        res = [run_episode(probe, model_policy(model), s, record=True) for s in seeds]
        np.savez_compressed(f"logs/round_{rnd:02d}.npz",
                            obs=np.concatenate([r["obs"] for r in res]), act=np.concatenate([r["act"] for r in res]),
                            rew=np.concatenate([r["rew"] for r in res]),
                            ep_len=np.array([len(r["rew"]) for r in res]), track_seed=np.array(seeds))
        # 2. FIND failures
        failed = [r["track_seed"] for r in res if r["crashed"] or r["offroad"]]
        bank = (bank + failed)[-200:]
        m = dict(round=rnd, lap_rate=float(np.mean([r["lap"] for r in res])), failures=len(failed),
                 mean_progress_m=float(np.mean([r["progress"] for r in res])), bank_size=len(bank))
        history.append(m)
        print(m, flush=True)
        # 3. LEARN with failure replay
        env = make_vec_env(VirtualVehicleEnv, n_envs=a.n_envs, seed=rnd,
                           env_kwargs=dict(seed_bank=bank, bank_prob=0.5))
        model.set_env(env)
        model.learn(total_timesteps=a.steps_per_round, reset_num_timesteps=False)
        # 4. SAVE
        model.save(a.out)
        json.dump(history, open("logs/metrics.json", "w"), indent=1)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
