"""Gymnasium environment: drive a lap on a random road with random obstacles.

Observation (93 floats): 2 cameras x 16 rays x (obstacle dist, road-edge dist), 16 obstacle-memory values, gyro, accel x/y,
4 wheel-encoder speeds, optical flow (vx, vy), previous action. Distances are normalised to 0..1.
Action (4 floats in [-1, 1]): motor commands [FL, FR, RL, RR].
The reward uses privileged info (centerline) that the real vehicle does not have; the policy never sees it.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .world import World, GRASS, OBST
from .vehicle import Vehicle, MAX_SPEED
from .sensors import StereoCamera


class VirtualVehicleEnv(gym.Env):
    def __init__(self, max_steps=1200, dt=0.05, randomize=True, seed_bank=None, bank_prob=0.5, n_obstacles=None):
        super().__init__()
        self.max_steps, self.dt, self.randomize = max_steps, dt, randomize
        self.seed_bank, self.bank_prob, self.n_obstacles = list(seed_bank or []), bank_prob, n_obstacles
        self.cam, self.vehicle = StereoCamera(), Vehicle()
        n = self.cam.n_rays
        self.obs_dim = 5 * n + 3 + 4 + 2 + 4
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.world, self.track_seed = None, None

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ts = (options or {}).get("track_seed")
        if ts is None:
            if self.seed_bank and self.np_random.random() < self.bank_prob:
                ts = int(self.np_random.choice(self.seed_bank))
            else:
                ts = int(self.np_random.integers(0, 2 ** 31 - 1))
        self.track_seed = ts
        self.world = World(ts, n_obstacles=self.n_obstacles)
        x, y, yaw = self.world.start_pose(0)
        lat = self.np_random.normal(0, 0.05)
        x, y = x + self.world.normal[0, 0] * lat, y + self.world.normal[0, 1] * lat
        self.vehicle.reset(x, y, yaw + self.np_random.normal(0, 0.1), self.np_random, self.randomize)
        self.world.idx = 0
        self.steps, self.total_prog = 0, 0.0
        self.last_action = np.zeros(4, np.float32)
        self.ray_mem = np.zeros(self.cam.n_rays, np.float32)
        return self._sense(), {"track_seed": ts}

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        v, w = self.vehicle, self.world
        v.step(a, self.dt)
        self.steps += 1
        ds, lat = w.progress(v.x, v.y)
        self.total_prog += ds
        px, py = v.collision_points()
        crashed = bool((w.cls_at(px, py) == OBST).any())
        offroad = bool(w.cls_at(np.array([v.x]), np.array([v.y]))[0] == GRASS)
        lap = self.total_prog >= w.perimeter

        reward = 10.0 * ds - 0.05 * (lat / 0.4) ** 2 - 0.01 * float(np.abs(a - self.last_action).sum())
        if crashed or offroad:
            reward -= 5.0
        if lap:
            reward += 5.0
        self.last_action = a
        terminated = crashed or offroad or lap
        truncated = self.steps >= self.max_steps and not terminated
        info = {"track_seed": self.track_seed, "crashed": crashed, "offroad": offroad, "lap": lap,
                "progress": self.total_prog, "lateral": lat, "sensors": self.sensors}
        return self._sense(), float(reward), terminated, truncated, info

    # --------------------------------------------------------------- sensing
    def _sense(self):
        v, R = self.vehicle, self.cam.max_range
        d_obst, d_edge = self.cam.sense(self.world, v.x, v.y, v.yaw, self.np_random)
        # short-term obstacle memory: fades over ~1.5 s, so an obstacle that slips out of view beside
        # the vehicle is still 'remembered' until the vehicle has driven past it
        self.ray_mem = np.maximum(self.ray_mem * 0.96, 1.0 - d_obst.min(0) / R)
        gyro, acc = v.imu(self.np_random)
        enc, flow = v.encoders(self.np_random), v.flow(self.np_random)
        self.sensors = dict(d_obst=d_obst, d_edge=d_edge, rel_angles=self.cam.rel_angles,
                            cam_offsets=self.cam.offsets, max_range=R, gyro=gyro, acc=acc,
                            v_enc=float(enc.mean() * MAX_SPEED), v_flow=float(flow[0] * MAX_SPEED))
        return np.concatenate([d_obst.ravel() / R, d_edge.ravel() / R, self.ray_mem, [gyro / 5], acc / 5, enc, flow,
                               self.last_action]).astype(np.float32)
