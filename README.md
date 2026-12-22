# Autonomous vehicle simulation project

A virtual 25 cm vehicle that learns to drive on random roads with obstacles, remembers what it sees,
and keeps retraining itself on its own failures. Pure Python. Runs on a laptop and on free Colab/Kaggle.
Nothing here needs to be bought. The real vehicle comes later.

## Quick start

```bash
pip install -r requirements.txt

python evaluate.py --policy expert              # sanity check: rule-based driver, writes run.png
python train.py                                 # imitation + DAgger + PPO, about 5 min on CPU
python evaluate.py --policy model --seed-start 1000 --episodes 60
python export_policy.py                         # torch-free policy, runs in ~10 microseconds
python self_train.py --rounds 5                 # drive, log, find failures, retrain on them
```

For a long run on Colab: `python train.py --ppo-steps 2000000`.

## Watch it drive (live)

```bash
python watch.py                    # trained driver, live window: road, rays, motors, the map it builds
python watch.py --driver expert    # the rule-based expert instead
```
Keys: n new road, r restart, e switch driver, space pause, + / - speed, q quit.
`python make_replay.py` records runs into `replay.json` for a browser viewer.

## What is simulated

| Real part | In the simulator |
|---|---|
| 4 DC motors (FL, FR, RL, RR) | 4 commands in [-1, 1], motor lag, motor-to-motor mismatch, wheel slip, skid-steer scrub |
| 2 cameras (stereo, 120 degree) | 2 x 16 rays: distance to nearest obstacle + distance to road edge (what a segmentation + stereo model outputs) |
| Gyro / accelerometer | yaw rate + accel x/y with noise and bias |
| Wheel encoders | 4 wheel speeds with noise |
| Motion sensor (optical flow) | forward / sideways speed with noise |

Roads are random closed loops (about 19 m) with 2 to 6 obstacles. Motor, slip and sensor-noise values change
every episode (domain randomisation), which is what makes sim-to-real work later.

## How it learns

1. **Imitation**: a rule-based expert (which can see the true road, simulation only) drives; the network copies it.
2. **DAgger**: the network drives, the expert labels its mistakes, the network retrains on them.
3. **PPO**: reinforcement learning fine-tunes it. The best checkpoint is always kept.
4. **Self-training loop** (`self_train.py`): each round logs every step to `logs/`, stores the exact roads where
   it crashed in a failure bank, and retrains with half of the roads drawn from that bank.

## Memory

`vvsim/memory.py` builds, from the vehicle's own sensors only (no ground truth):
- a 5 cm map: free space, obstacles, road edges
- the route it drove

Dead reckoning drifts over long runs; loop closure is the standard fix and is the next step.
Save/load: `memory.save("map.npz")`, `PathMemory.load("map.npz")`. `evaluate.py --memory-out map.npz` writes one.
The right half of `run.png` shows the map the vehicle built.

The policy also has a short-term obstacle memory input (fades in about 1.5 s), so an obstacle that slips out of
camera view beside the vehicle is still avoided. Without it the policy clipped obstacles far more often.

## Results (this starter, 150k PPO steps, unseen roads 1000 to 1059)

| Driver | Laps completed |
|---|---|
| Random | 0% |
| Rule-based expert (sees the true road) | 93% |
| Learned policy | 77% |

Short training. More PPO steps and the self-training loop are how this improves. Obstacle clipping is the
remaining failure.

## Layout

```
vvsim/world.py      random roads + obstacles
vvsim/vehicle.py    motors, IMU, encoders, optical flow
vvsim/sensors.py    stereo cameras (ray model)
vvsim/env.py        Gymnasium env, observation 93 floats, action 4 floats, reward
vvsim/expert.py     rule-based driver
vvsim/bc.py         imitation + DAgger
vvsim/memory.py     pose estimate, map, route
vvsim/runner.py     run episodes, metrics
train.py  evaluate.py  self_train.py  export_policy.py  watch.py  make_replay.py
```

## Path to the real vehicle (later)

- Pi (or any board) runs `NumpyPolicy` at 20 Hz. Decision time is about 10 microseconds, so all the time budget goes to vision.
- Vision model outputs the same two arrays the simulator produces (obstacle distance, road-edge distance per ray).
- A microcontroller reads IMU, encoders and optical flow and drives the 4 motors; the Pi sends it the 4 commands.
- Keep the sensor layout and update rate (20 Hz) identical to the simulator.

## Not in v1 (next)

- Moving obstacles, intersections, different surfaces and lighting
- Real camera images (this version uses the ray model of the cameras)
- Loop closure for the memory
- Webots / PyBullet 3D version for the 3D-printed chassis design
