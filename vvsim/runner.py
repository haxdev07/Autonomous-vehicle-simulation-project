"""Run episodes with any policy and collect metrics."""
import numpy as np
from .expert import expert_action


def run_episode(env, policy, track_seed=None, memory=None, record=False):
    """policy(obs, env) -> action. Returns metrics dict (+ trajectory / logs when record=True)."""
    obs, info = env.reset(options={"track_seed": track_seed} if track_seed is not None else None)
    traj, O, A, Rw, done, ret = [], [], [], [], False, 0.0
    while not done:
        act = policy(obs, env)
        if record:
            traj.append((env.vehicle.x, env.vehicle.y)); O.append(obs); A.append(act)
        obs, r, term, trunc, info = env.step(act)
        if memory is not None:
            memory.update(info["sensors"], env.dt)
        if record:
            Rw.append(r)
        ret += r
        done = term or trunc
    out = dict(track_seed=info["track_seed"], lap=info["lap"], crashed=info["crashed"], offroad=info["offroad"],
               progress=info["progress"], steps=env.steps, ret=ret)
    if record:
        out.update(traj=np.array(traj), obs=np.array(O, np.float32), act=np.array(A, np.float32),
                   rew=np.array(Rw, np.float32))
    return out


def evaluate(env, policy, seeds, **kw):
    res = [run_episode(env, policy, s, **kw) for s in seeds]
    summary = dict(episodes=len(res),
                   lap_rate=float(np.mean([r["lap"] for r in res])),
                   crash_rate=float(np.mean([r["crashed"] or r["offroad"] for r in res])),
                   mean_progress_m=float(np.mean([r["progress"] for r in res])),
                   mean_return=float(np.mean([r["ret"] for r in res])))
    return summary, res


def expert_policy(obs, env):
    return expert_action(env)


def random_policy(obs, env):
    return env.action_space.sample()


def model_policy(model):
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


def callable_policy(fn):
    return lambda obs, env: fn(obs)
