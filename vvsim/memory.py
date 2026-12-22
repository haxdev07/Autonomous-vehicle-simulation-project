"""Path memory: what the vehicle builds from its OWN sensors (no ground truth).

  PoseEstimator : dead reckoning, gyro for heading, optical flow + encoders for speed
  PathMemory    : 5 cm occupancy/edge map built from the camera rays, plus the route it drove

Dead reckoning drifts. On real hardware, loop closure (recognising a place you have seen) is the
usual fix; the saved map and route are the data for that step.
"""
import numpy as np


class PoseEstimator:
    def __init__(self, flow_weight=0.8):
        self.x = self.y = self.yaw = 0.0
        self.a = flow_weight

    def update(self, gyro, v_enc, v_flow, dt):
        v = self.a * v_flow + (1 - self.a) * v_enc
        ym = self.yaw + 0.5 * gyro * dt
        self.x += v * np.cos(ym) * dt
        self.y += v * np.sin(ym) * dt
        self.yaw += gyro * dt


class PathMemory:
    UNKNOWN, FREE, OBSTACLE, EDGE = 0, 1, 2, 3

    def __init__(self, size_m=20.0, res=0.05, route_every=5):
        self.res, self.size = res, size_m
        n = int(size_m / res)
        self.free = np.zeros((n, n), np.uint16)
        self.obst = np.zeros((n, n), np.uint16)
        self.edge = np.zeros((n, n), np.uint16)
        self.pose, self.route, self.route_every, self._k = PoseEstimator(), [], route_every, 0

    def _ij(self, x, y):
        n = self.free.shape[0]
        ix = np.floor((x + self.size / 2) / self.res).astype(int)
        iy = np.floor((y + self.size / 2) / self.res).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        return ix[ok], iy[ok], ok

    def update(self, s, dt):
        p = self.pose
        p.update(s["gyro"], s["v_enc"], s["v_flow"], dt)
        if self._k % self.route_every == 0:
            self.route.append((p.x, p.y, p.yaw))
        self._k += 1

        c, sn = np.cos(p.yaw), np.sin(p.yaw)
        off = s["cam_offsets"]
        ox = p.x + off[:, 0] * c - off[:, 1] * sn
        oy = p.y + off[:, 0] * sn + off[:, 1] * c
        ang = (p.yaw + s["rel_angles"])[None, :]                      # (1, n)
        d_ob, d_ed, R = s["d_obst"], s["d_edge"], s["max_range"]
        d_hit = np.minimum(d_ob, d_ed)                                  # (2, n)
        ts = np.arange(self.res, R + 1e-9, self.res)[None, None, :]
        px = ox[:, None, None] + np.cos(ang)[:, :, None] * ts
        py = oy[:, None, None] + np.sin(ang)[:, :, None] * ts
        mask = ts < d_hit[:, :, None]
        ix, iy, ok = self._ij(px[mask], py[mask])
        np.add.at(self.free, (iy, ix), 1)
        for d, grid, other in ((d_ob, self.obst, d_ed), (d_ed, self.edge, d_ob)):
            hit = (d < R) & (d <= other)
            hx = ox[:, None] + np.cos(ang) * d
            hy = oy[:, None] + np.sin(ang) * d
            ix, iy, ok = self._ij(hx[hit], hy[hit])
            np.add.at(grid, (iy, ix), 1)

    def occupancy(self):
        """Class image: 0 unknown, 1 free, 2 obstacle, 3 road edge."""
        img = np.zeros(self.free.shape, np.uint8)
        img[self.free > 0] = self.FREE
        img[self.edge >= 2] = self.EDGE
        img[self.obst >= 2] = self.OBSTACLE
        return img

    def save(self, path):
        np.savez_compressed(path, free=self.free, obst=self.obst, edge=self.edge,
                            route=np.array(self.route), res=self.res, size=self.size)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(float(d["size"]), float(d["res"]))
        m.free, m.obst, m.edge, m.route = d["free"], d["obst"], d["edge"], [tuple(r) for r in d["route"]]
        return m
