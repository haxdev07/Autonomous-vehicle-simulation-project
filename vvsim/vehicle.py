"""4-motor skid-steer vehicle (about 25 x 18 cm) with IMU, wheel encoders and optical-flow sensor.

Motor order is [FL, FR, RL, RR]. Command range is [-1, 1] per motor.
Parameters are randomised per episode (domain randomisation) so the learned policy
does not depend on perfect motors or perfect sensors, which is what helps sim-to-real.
"""
import numpy as np

MAX_SPEED = 0.6   # m/s at command 1.0
TRACK = 0.17      # m between left and right wheels
RADIUS = 0.12     # m, collision radius


class Vehicle:
    def reset(self, x, y, yaw, rng, randomize=True):
        self.x, self.y, self.yaw = x, y, yaw
        self.w = np.zeros(4)
        self.v = self.omega = self.ax = 0.0
        if randomize:
            self.gain = rng.uniform(0.9, 1.1, 4)      # motor-to-motor mismatch
            self.slip = rng.uniform(0.0, 0.10)        # wheel slip, speed lost
            self.turn_eff = rng.uniform(1.3, 1.9)     # skid-steer scrub, turns less than ideal
            self.tau = rng.uniform(0.10, 0.20)        # motor lag, s
            self.noise = rng.uniform(0.5, 2.0)        # sensor noise scale
            self.gyro_bias = rng.normal(0, 0.01)
        else:
            self.gain, self.slip, self.turn_eff = np.ones(4), 0.03, 1.5
            self.tau, self.noise, self.gyro_bias = 0.15, 1.0, 0.0

    def step(self, cmd, dt):
        target = np.asarray(cmd) * MAX_SPEED * self.gain
        self.w += (target - self.w) * (dt / self.tau)
        left, right = (self.w[0] + self.w[2]) / 2, (self.w[1] + self.w[3]) / 2
        v_new = (left + right) / 2 * (1 - self.slip)
        self.omega = (right - left) / (TRACK * self.turn_eff)
        self.ax = (v_new - self.v) / dt
        self.v = v_new
        yaw_mid = self.yaw + 0.5 * self.omega * dt
        self.x += self.v * np.cos(yaw_mid) * dt
        self.y += self.v * np.sin(yaw_mid) * dt
        self.yaw = (self.yaw + self.omega * dt + np.pi) % (2 * np.pi) - np.pi

    # ---------------------------------------------------------------- sensors
    def imu(self, rng):
        n = self.noise
        gyro = self.omega + self.gyro_bias + rng.normal(0, 0.02 * n)
        acc = np.array([self.ax + rng.normal(0, 0.1 * n), self.v * self.omega + rng.normal(0, 0.1 * n)])
        return gyro, acc

    def encoders(self, rng):
        return self.w / MAX_SPEED + rng.normal(0, 0.01 * self.noise, 4)

    def flow(self, rng):
        return np.array([self.v / MAX_SPEED + rng.normal(0, 0.02 * self.noise),
                         rng.normal(0, 0.02 * self.noise)])

    def collision_points(self):
        a = self.yaw + np.arange(8) * np.pi / 4
        return self.x + RADIUS * np.cos(a), self.y + RADIUS * np.sin(a)
