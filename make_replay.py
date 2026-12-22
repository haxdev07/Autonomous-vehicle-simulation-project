"""Record real simulator runs (trained policy driving) into replay.json for a browser viewer.

    python make_replay.py --roads 8 --out replay.json
"""
import argparse, json
import numpy as np
from vvsim import VirtualVehicleEnv, PathMemory
from vvsim.numpy_policy import NumpyPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/policy_numpy.npz")
    ap.add_argument("--roads", type=int, default=8)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--out", default="replay.json")
    a = ap.parse_args()
    pol, env, out = NumpyPolicy(a.model), VirtualVehicleEnv(), []
    r1 = lambda v, n=3: [round(float(x), n) for x in np.ravel(v)]
    for seed in range(a.seed_start, a.seed_start + a.roads):
        obs, _ = env.reset(options={"track_seed": seed})
        w, mem = env.world, PathMemory()
        ep = dict(seed=seed, road_width=w.road_width, size=w.size, dt=env.dt,
                  center=[r1(p, 2) for p in w.center[::8]],
                  obstacles=[r1(o[:3], 3) for o in w.obstacles], perimeter=round(float(w.perimeter), 2),
                  x=[], y=[], yaw=[], ex=[], ey=[], eyaw=[], v=[], cmd=[], d=[], k=[], prog=[])
        done = False
        while not done:
            act = pol(obs)
            obs, r, term, trunc, info = env.step(act)
            mem.update(info["sensors"], env.dt)
            veh, s = env.vehicle, info["sensors"]
            d_o, d_e, R = s["d_obst"][0], s["d_edge"][0], s["max_range"]
            ep["x"].append(round(float(veh.x), 3)); ep["y"].append(round(float(veh.y), 3)); ep["yaw"].append(round(float(veh.yaw), 3))
            ep["ex"].append(round(mem.pose.x, 3)); ep["ey"].append(round(mem.pose.y, 3)); ep["eyaw"].append(round(mem.pose.yaw, 3))
            ep["v"].append(round(float(veh.v), 3)); ep["cmd"].append(r1(act, 2)); ep["prog"].append(round(info["progress"], 2))
            ep["d"].append(r1(np.minimum(d_o, d_e), 2))
            ep["k"].append("".join("1" if (do <= de and do < R) else "2" if de < R else "0" for do, de in zip(d_o, d_e)))
            done = term or trunc
        ep["outcome"] = "lap" if info["lap"] else "crash" if info["crashed"] else "offroad" if info["offroad"] else "timeout"
        ep["cam_off"] = r1(s["cam_offsets"][0], 3)
        ep["rel_angles"] = r1(s["rel_angles"], 4)
        ep["max_range"] = R
        out.append(ep)
        print(seed, ep["outcome"], len(ep["x"]), "steps")
    json.dump(out, open(a.out, "w"), separators=(",", ":"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
