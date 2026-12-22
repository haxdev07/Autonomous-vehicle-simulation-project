"""Two forward cameras, simulated as semantic depth rays.

Each camera casts `n_rays` rays across its 120 degree field of view and reports, per ray:
  - distance to the first obstacle
  - distance to the first road edge (where the road ends)
The two cameras sit 6 cm apart, so the pair behaves like a stereo rig.
On the real vehicle the same two arrays come from the vision model
(drivable-area segmentation + stereo depth), so the policy never has to change.
"""
import numpy as np
from .world import GRASS, OBST


class StereoCamera:
    def __init__(self, n_rays=16, fov_deg=120.0, max_range=2.0, step=0.05, baseline=0.06, forward=0.10):
        self.n_rays, self.max_range, self.step = n_rays, max_range, step
        half = np.deg2rad(fov_deg) / 2
        self.rel_angles = np.linspace(-half, half, n_rays)
        self.offsets = np.array([[forward, +baseline / 2], [forward, -baseline / 2]])  # (fwd, left) per camera
        self.ts = np.arange(step, max_range + 1e-9, step)

    def sense(self, world, x, y, yaw, rng):
        c, s = np.cos(yaw), np.sin(yaw)
        ox = x + self.offsets[:, 0] * c - self.offsets[:, 1] * s        # (2,)
        oy = y + self.offsets[:, 0] * s + self.offsets[:, 1] * c
        ang = yaw + self.rel_angles                                      # (n,)
        px = ox[:, None, None] + np.cos(ang)[None, :, None] * self.ts    # (2, n, S)
        py = oy[:, None, None] + np.sin(ang)[None, :, None] * self.ts
        cls = world.cls_at(px, py)
        return self._first_hit(cls == OBST, rng), self._first_hit(cls == GRASS, rng)

    def _first_hit(self, hit, rng):
        any_hit = hit.any(-1)
        idx = np.argmax(hit, -1)
        d = np.where(any_hit, self.ts[idx], self.max_range)
        d = np.where(any_hit, d * (1 + rng.normal(0, 0.02, d.shape)), d)     # range noise
        drop = rng.random(d.shape) < 0.01                                    # occasional dropout
        return np.clip(np.where(drop, self.max_range, d), 0, self.max_range)
