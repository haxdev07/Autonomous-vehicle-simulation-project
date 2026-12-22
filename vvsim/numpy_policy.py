"""Torch-free policy runner: a small MLP in pure numpy. This is what runs on the Raspberry Pi / laptop."""
import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        d = np.load(path)
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_hidden"]))]
        self.Wa, self.ba = d["Wa"], d["ba"]

    def __call__(self, obs):
        h = np.asarray(obs, np.float32)
        for W, b in self.layers:
            h = np.tanh(W @ h + b)
        return np.clip(self.Wa @ h + self.ba, -1, 1)
