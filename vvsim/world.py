"""Procedural road world: random closed track, grass outside, obstacles on the road.

Everything is metres. The world is a 10 x 10 m square rasterised at 2 cm.
Cell classes: GRASS (off-road), ROAD (drivable), OBST (obstacle on the road).
"""
import numpy as np

GRASS, ROAD, OBST = 0, 1, 2


class World:
    def __init__(self, seed, size=10.0, res=0.02, road_width=0.8, n_obstacles=None):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.size, self.res, self.road_width = size, res, road_width
        self.n_cells = int(round(size / res))
        self._make_centerline()
        self._rasterize_road()
        self._place_obstacles(n_obstacles)
        self._offs = np.arange(-40, 41)
        self.idx = 0

    # ------------------------------------------------------------------ track
    @staticmethod
    def _resample(pts, ds):
        closed = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = s[-1]
        n = int(total / ds)
        si = np.linspace(0, total, n, endpoint=False)
        out = np.stack([np.interp(si, s, closed[:, 0]), np.interp(si, s, closed[:, 1])], 1)
        return out, total / n

    @staticmethod
    def _min_radius(pts, ds):
        t = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
        ang = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        k = np.gradient(ang, ds)
        k = np.convolve(np.r_[k[-10:], k, k[:10]], np.ones(21) / 21, mode="same")[10:-10]
        return 1.0 / max(np.abs(k).max(), 1e-6)

    def _make_centerline(self):
        rng = self.rng
        theta = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
        ds = 0.02
        pts = None
        for _ in range(500):
            r = np.full_like(theta, 3.0)
            for k in (2, 3, 4, 5):
                r += rng.uniform(0, 0.9 / k) * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
            if r.max() > 4.3 or r.min() < 1.2:
                continue
            cand, ds_c = self._resample(np.stack([r * np.cos(theta), r * np.sin(theta)], 1), ds)
            if self._min_radius(cand, ds_c) > 0.9:
                pts, ds = cand, ds_c
                break
        if pts is None:  # fallback: plain circle
            pts, ds = self._resample(np.stack([3 * np.cos(theta), 3 * np.sin(theta)], 1), ds)
        self.center = pts + self.size / 2
        self.ds = ds
        self.N = len(pts)
        self.perimeter = self.N * ds
        t = np.roll(self.center, -1, 0) - np.roll(self.center, 1, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.tangent = t
        self.normal = np.stack([-t[:, 1], t[:, 0]], 1)  # left of travel direction
        self.heading = np.arctan2(t[:, 1], t[:, 0])
        self.cx, self.cy = self.center[:, 0], self.center[:, 1]

    def _stamp(self, x, y, rad, val):
        r = int(np.ceil(rad / self.res))
        ix, iy = int(x / self.res), int(y / self.res)
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disk = (xx ** 2 + yy ** 2) * self.res ** 2 <= rad ** 2
        sl = (slice(iy - r, iy + r + 1), slice(ix - r, ix + r + 1))
        self.grid[sl][disk] = val

    def _rasterize_road(self):
        self.grid = np.zeros((self.n_cells, self.n_cells), np.uint8)
        for x, y in self.center[::2]:
            self._stamp(x, y, self.road_width / 2, ROAD)

    def _place_obstacles(self, n):
        rng = self.rng
        n = int(rng.integers(2, 7)) if n is None else n
        self.obstacles = []  # (x, y, radius, path_index, lateral_offset)
        taken, clear = [], int(2.5 / self.ds)
        for _ in range(200):
            if len(self.obstacles) >= n:
                break
            idx = int(rng.integers(clear, self.N - clear))
            if any(abs(idx - j) < int(1.2 / self.ds) for j in taken):
                continue
            lat, rad = rng.uniform(-0.14, 0.14), rng.uniform(0.05, 0.08)
            x, y = self.center[idx] + self.normal[idx] * lat
            self._stamp(x, y, rad, OBST)
            taken.append(idx)
            self.obstacles.append((x, y, rad, idx, lat))

    # --------------------------------------------------------------- queries
    def cls_at(self, x, y):
        """Class of the cell under each (x, y) (arrays). Outside the world = GRASS."""
        ix = np.floor(np.asarray(x) / self.res).astype(np.int64)
        iy = np.floor(np.asarray(y) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.n_cells) & (iy >= 0) & (iy < self.n_cells)
        out = np.zeros(ix.shape, np.uint8)
        out[ok] = self.grid[iy[ok], ix[ok]]
        return out

    def start_pose(self, idx=0):
        return self.cx[idx], self.cy[idx], self.heading[idx]

    def progress(self, x, y):
        """Advance the nearest-centerline index. Returns (metres moved along the path, lateral offset)."""
        ids = (self.idx + self._offs) % self.N
        d2 = (self.cx[ids] - x) ** 2 + (self.cy[ids] - y) ** 2
        j = int(ids[np.argmin(d2)])
        step = ((j - self.idx + self.N // 2) % self.N) - self.N // 2
        self.idx = j
        lat = (x - self.cx[j]) * self.normal[j, 0] + (y - self.cy[j]) * self.normal[j, 1]
        return step * self.ds, float(lat)
