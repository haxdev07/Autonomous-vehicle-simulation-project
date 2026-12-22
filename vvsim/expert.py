"""Rule-based expert driver (uses the true centerline + obstacle list, so it only exists in simulation).

Used to (a) sanity-check the simulator and (b) generate imitation-learning data for the neural policy.
Pure pursuit on the centerline, with a lateral shift around the nearest obstacle ahead.
"""
import numpy as np


def expert_action(env, lookahead=0.45):
    w, v = env.world, env.vehicle
    N, ds, idx = w.N, w.ds, w.idx

    # nearest obstacle ahead (or just passed)
    best, best_ahead = None, 1e9
    for (ox, oy, r, oidx, olat) in w.obstacles:
        ahead = ((oidx - idx) % N) * ds
        behind = ((idx - oidx) % N) * ds
        if behind < 0.35:
            ahead = 0.0
        if ahead < best_ahead:
            best, best_ahead = (r, olat), ahead
    target_lat, weight = 0.0, 0.0
    if best is not None and best_ahead < 2.4:
        r, olat = best
        side = -np.sign(olat) if abs(olat) > 0.02 else 1.0
        target_lat = float(np.clip(olat + side * (r + 0.2), -0.27, 0.27))
        weight = float(np.clip((2.4 - best_ahead) / 0.9, 0.0, 1.0))

    t = (idx + int(lookahead / ds)) % N
    tx = w.cx[t] + w.normal[t, 0] * target_lat * weight
    ty = w.cy[t] + w.normal[t, 1] * target_lat * weight
    dx, dy = tx - v.x, ty - v.y
    bx = np.cos(v.yaw) * dx + np.sin(v.yaw) * dy
    by = -np.sin(v.yaw) * dx + np.cos(v.yaw) * dy
    alpha = np.arctan2(by, bx)

    u = 0.85 * (1 - 0.5 * min(1.0, abs(alpha) / 0.6)) * (1 - 0.2 * weight)
    d = np.clip(1.8 * alpha, -0.9, 0.9)
    left, right = np.clip(u - d, -1, 1), np.clip(u + d, -1, 1)
    return np.array([left, right, left, right], np.float32)
