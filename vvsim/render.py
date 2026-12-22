"""Matplotlib pictures: ground truth world + trajectory, and the map the vehicle built itself."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def save_episode_png(path, world, traj, memory=None, title=""):
    n = 2 if memory is not None else 1
    fig, ax = plt.subplots(1, n, figsize=(6.5 * n, 6.5))
    ax = np.atleast_1d(ax)
    cm = ListedColormap(["#2f5d34", "#6b6f76", "#d6453d"])
    ax[0].imshow(world.grid, origin="lower", cmap=cm, vmin=0, vmax=2, extent=[0, world.size, 0, world.size])
    ax[0].plot(world.cx, world.cy, ":", c="white", lw=0.8)
    traj = np.asarray(traj)
    ax[0].plot(traj[:, 0], traj[:, 1], c="#ffd23f", lw=1.6)
    ax[0].plot(*traj[0], "o", c="cyan")
    ax[0].set_title("True world + driven path " + title)
    if memory is not None:
        cm2 = ListedColormap(["#15181d", "#8fa3b8", "#d6453d", "#e8b04a"])
        img = memory.occupancy()
        ys, xs = np.nonzero(img)
        pad = 20
        x0, x1, y0, y1 = max(xs.min() - pad, 0), xs.max() + pad, max(ys.min() - pad, 0), ys.max() + pad
        ext = [x0 * memory.res - memory.size / 2, x1 * memory.res - memory.size / 2,
               y0 * memory.res - memory.size / 2, y1 * memory.res - memory.size / 2]
        ax[1].imshow(img[y0:y1, x0:x1], origin="lower", cmap=cm2, vmin=0, vmax=3, extent=ext)
        r = np.array(memory.route)
        ax[1].plot(r[:, 0], r[:, 1], c="#ffd23f", lw=1.2)
        ax[1].set_title("Vehicle's own memory (dead-reckoned map + route)")
    for a in ax:
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
