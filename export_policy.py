"""Export the trained policy to a torch-free .npz and check it matches the original.

    python export_policy.py --model models/policy.zip --out models/policy_numpy.npz
"""
import argparse, time
import numpy as np
import torch
from stable_baselines3 import PPO
from vvsim import VirtualVehicleEnv
from vvsim.numpy_policy import NumpyPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/policy.zip")
    ap.add_argument("--out", default="models/policy_numpy.npz")
    a = ap.parse_args()
    model = PPO.load(a.model, device="cpu")
    p = model.policy
    lin = [m for m in p.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
    d = {"n_hidden": len(lin)}
    for i, m in enumerate(lin):
        d[f"W{i}"], d[f"b{i}"] = m.weight.detach().numpy(), m.bias.detach().numpy()
    d["Wa"], d["ba"] = p.action_net.weight.detach().numpy(), p.action_net.bias.detach().numpy()
    np.savez(a.out, **d)

    env, npol = VirtualVehicleEnv(), NumpyPolicy(a.out)
    obs, _ = env.reset(options={"track_seed": 1})
    err = 0.0
    for _ in range(200):
        err = max(err, float(np.abs(npol(obs) - model.predict(obs, deterministic=True)[0]).max()))
        obs, *_ = env.step(npol(obs))
    t = time.perf_counter()
    for _ in range(2000):
        npol(obs)
    us = (time.perf_counter() - t) / 2000 * 1e6
    print(f"saved {a.out} | max diff vs torch: {err:.2e} | numpy inference: {us:.0f} microseconds per decision")


if __name__ == "__main__":
    main()
