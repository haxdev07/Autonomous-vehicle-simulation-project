"""Imitation learning: copy the expert, then PPO fine-tunes. Gives PPO a policy that already drives."""
import numpy as np
import torch
from .expert import expert_action


def collect_expert(env, n_episodes, noise_std=0.25, seed=0):
    """Expert drives; executed actions get correlated noise (so the data contains recoveries),
    but the stored label is always the clean expert action (DART-style)."""
    rng = np.random.default_rng(seed)
    O, A = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        noise, done = np.zeros(2), False
        while not done:
            a = expert_action(env)
            O.append(obs); A.append(a)
            noise = 0.9 * noise + 0.44 * rng.standard_normal(2) * (noise_std if ep % 3 else 0.0)
            a_exec = np.clip(a + np.array([noise[0], noise[1], noise[0], noise[1]]), -1, 1)
            obs, _, term, trunc, _ = env.step(a_exec)
            done = term or trunc
    return np.array(O, np.float32), np.array(A, np.float32)


def bc_train(model, obs, act, epochs=30, batch=256, lr=1e-3, log=print):
    """Supervised fit of the PPO actor mean to expert actions (MSE). Leaves the exploration std alone."""
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    O, A = torch.as_tensor(obs, device=pol.device), torch.as_tensor(act, device=pol.device)
    n = len(O)
    for ep in range(epochs):
        perm, total = torch.randperm(n), 0.0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            mean = pol.get_distribution(O[b]).distribution.mean
            loss = ((mean - A[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(b)
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  BC epoch {ep + 1}/{epochs}  mse {total / n:.4f}")


def collect_dagger(env, model, n_episodes, beta=0.0, seed=0):
    """DAgger: the LEARNER drives (so we see the mistakes it really makes), the expert labels every state."""
    rng = np.random.default_rng(seed)
    O, A = [], []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            a_exp = expert_action(env)
            O.append(obs); A.append(a_exp)
            a = a_exp if rng.random() < beta else model.predict(obs, deterministic=True)[0]
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    return np.array(O, np.float32), np.array(A, np.float32)
