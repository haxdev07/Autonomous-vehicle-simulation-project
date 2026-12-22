"""Watch the vehicle drive, live, in a window on your computer.

    python watch.py                              # trained policy, models/policy_numpy.npz
    python watch.py --driver expert              # rule-based expert instead
    python watch.py --model models/policy.zip    # a stable-baselines3 model instead
    python watch.py --seed 1003                  # start on a specific road

Keys:  n = new road   r = restart this road   e = expert / learned driver   space = pause   +/- = speed   q = quit
Shown: the road, obstacles, vehicle, the 16 rays of the left camera (red = obstacle, orange = road edge,
       pale = clear), motor commands, speed, progress, and the map the vehicle is building itself.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

from vvsim import VirtualVehicleEnv, PathMemory, expert_action
from vvsim.vehicle import MAX_SPEED

BODY = np.array([[0.125, 0.09], [0.125, -0.09], [-0.125, -0.09], [-0.125, 0.09]])  # 25 x 18 cm


def load_learned(path):
    if path.endswith(".npz"):
        from vvsim.numpy_policy import NumpyPolicy
        return NumpyPolicy(path)
    from stable_baselines3 import PPO
    m = PPO.load(path, device="cpu")
    return lambda obs: m.predict(obs, deterministic=True)[0]


class Viewer:
    def __init__(self, learned, driver="learned", seed=None, speed=1):
        self.env, self.learned, self.driver, self.speed = VirtualVehicleEnv(), learned, driver, speed
        self.paused, self.seed, self.hold = False, seed, 0
        self.fig, (self.ax, self.axm) = plt.subplots(1, 2, figsize=(13, 6.6))
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.new_road(seed)

    # ----------------------------------------------------------------- road
    def new_road(self, seed=None):
        if seed is None:
            seed = int(np.random.default_rng().integers(0, 2 ** 31 - 1))
        self.seed = seed
        self.obs, _ = self.env.reset(options={"track_seed": seed})
        self.mem, self.trail, self.done, self.hold, self.info = PathMemory(), [], False, 0, {}
        w = self.env.world
        ax = self.ax
        ax.clear(); self.axm.clear()
        ax.imshow(w.grid, origin="lower", extent=[0, w.size, 0, w.size], vmin=0, vmax=2,
                  cmap=ListedColormap(["#2f5d34", "#6b6f76", "#d6453d"]))
        ax.plot(w.cx, w.cy, ":", c="white", lw=0.7, alpha=0.6)
        ax.set_xlim(0, w.size); ax.set_ylim(0, w.size)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        self.trail_line, = ax.plot([], [], c="#ffd23f", lw=1.4)
        self.rays = LineCollection([], linewidths=1.0); ax.add_collection(self.rays)
        self.body = Polygon(BODY, closed=True, fc="#2fb4ff", ec="white", lw=1.2, zorder=5); ax.add_patch(self.body)
        self.hud = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9,
                           color="white", bbox=dict(fc="black", alpha=0.55, ec="none", pad=4))
        self.axm.set_facecolor("#15181d"); self.axm.set_aspect("equal")
        self.axm.set_title("Vehicle's own map (built from its sensors)")
        self.map_img = None
        self.update_pose_draw()

    def on_key(self, e):
        k = e.key
        if k == "n": self.new_road()
        elif k == "r": self.new_road(self.seed)
        elif k == "e": self.driver = "expert" if self.driver == "learned" else "learned"; self.new_road(self.seed)
        elif k == " ": self.paused = not self.paused
        elif k in ("+", "="): self.speed = min(8, self.speed * 2)
        elif k == "-": self.speed = max(1, self.speed // 2)
        elif k == "q": plt.close(self.fig)

    # ----------------------------------------------------------------- draw
    def update_pose_draw(self):
        v, env = self.env.vehicle, self.env
        c, s = np.cos(v.yaw), np.sin(v.yaw)
        pts = BODY @ np.array([[c, s], [-s, c]]) + [v.x, v.y]
        self.body.set_xy(pts)
        sens = getattr(env, "sensors", None)
        if sens is not None:
            off = sens["cam_offsets"][0]
            ox, oy = v.x + off[0] * c - off[1] * s, v.y + off[0] * s + off[1] * c
            d_o, d_e, R = sens["d_obst"][0], sens["d_edge"][0], sens["max_range"]
            d = np.minimum(d_o, d_e)
            a = v.yaw + sens["rel_angles"]
            segs = [[(ox, oy), (ox + np.cos(t) * r, oy + np.sin(t) * r)] for t, r in zip(a, d)]
            cols = ["#ff3b30" if (do <= de and do < R) else "#ff9f0a" if de < R else (0.7, 0.85, 1, 0.35)
                    for do, de in zip(d_o, d_e)]
            self.rays.set_segments(segs); self.rays.set_color(cols)
        self.trail.append((v.x, v.y)) if hasattr(self, "trail") and not self.done else None
        t = np.array(self.trail) if self.trail else np.zeros((0, 2))
        if len(t): self.trail_line.set_data(t[:, 0], t[:, 1])

    def draw_map(self):
        img = self.mem.occupancy()
        ys, xs = np.nonzero(img)
        if not len(xs):
            return
        pad = 30
        x0, x1 = max(xs.min() - pad, 0), xs.max() + pad
        y0, y1 = max(ys.min() - pad, 0), ys.max() + pad
        m, r = self.mem, self.mem.res
        ext = [x0 * r - m.size / 2, x1 * r - m.size / 2, y0 * r - m.size / 2, y1 * r - m.size / 2]
        if self.map_img is None:
            self.map_img = self.axm.imshow(img[y0:y1, x0:x1], origin="lower", extent=ext, vmin=0, vmax=3,
                                           cmap=ListedColormap(["#15181d", "#8fa3b8", "#d6453d", "#e8b04a"]))
            self.route_line, = self.axm.plot([], [], c="#ffd23f", lw=1.0)
        else:
            self.map_img.set_data(img[y0:y1, x0:x1]); self.map_img.set_extent(ext)
        self.axm.set_xlim(ext[0], ext[1]); self.axm.set_ylim(ext[2], ext[3])
        rt = np.array(m.route)
        self.route_line.set_data(rt[:, 0], rt[:, 1])

    # ----------------------------------------------------------------- loop
    def frame(self, _=None):
        if self.paused:
            return
        for _i in range(self.speed):
            if self.done:
                self.hold += 1
                if self.hold > 40:
                    self.new_road()
                break
            act = expert_action(self.env) if self.driver == "expert" else self.learned(self.obs)
            self.obs, r, term, trunc, self.info = self.env.step(act)
            self.mem.update(self.info["sensors"], self.env.dt)
            self.done = term or trunc
            self.update_pose_draw()
            v = self.env.vehicle
            status = ("LAP COMPLETE" if self.info["lap"] else "CRASHED" if self.info["crashed"]
                      else "OFF ROAD" if self.info["offroad"] else "TIME OUT") if self.done else "driving"
            self.hud.set_text(f"{self.driver:8s} road {self.seed}\n{status}\n"
                              f"speed  {v.v:4.2f} m/s\nprogress {self.env.total_prog:5.1f}/{self.env.world.perimeter:.1f} m\n"
                              f"FL {act[0]:+.2f}  FR {act[1]:+.2f}\nRL {act[2]:+.2f}  RR {act[3]:+.2f}")
        if self.env.steps % 4 == 0 or self.done:
            self.draw_map()
        self.fig.canvas.draw_idle()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/policy_numpy.npz")
    ap.add_argument("--driver", choices=["learned", "expert"], default="learned")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--speed", type=int, default=1, help="simulation steps per frame (1 = real time)")
    a = ap.parse_args()
    v = Viewer(load_learned(a.model), a.driver, a.seed, a.speed)
    v.anim = FuncAnimation(v.fig, v.frame, interval=50, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
