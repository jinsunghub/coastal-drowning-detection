"""Constant-velocity filter in pixel and frame units."""
import numpy as np


def measurement(box):
    x1, y1, x2, y2 = box
    return np.array([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1])


class BoxFilter:
    transition = np.eye(8)
    transition[:4, 4:] = np.eye(4)

    def __init__(self, box):
        self.state = np.r_[measurement(box), np.zeros(4)]
        self.cov = np.eye(8) * (self.scale / 2)**2

    @property
    def scale(self):
        return max(self.state[2], self.state[3], 10.0)

    def predict(self):
        noise = self.scale * np.array([.08, .08, .04, .04, .025, .025, .01, .01])
        self.state = self.transition @ self.state
        self.state[2:4] = np.maximum(self.state[2:4], 2)
        self.cov = self.transition @ self.cov @ self.transition.T + np.diag(noise**2)

    def update(self, box, missed):
        noise = np.eye(4) * (self.scale * .08)**2
        gain = np.linalg.solve(self.cov[:4, :4] + noise, self.cov[:4, :]).T
        # Bound the velocity correction after a long period without measurements.
        gain[4:] /= 1 + .25 * min(missed, 10)
        self.state += gain @ (measurement(box) - self.state[:4])
        self.state[2:4] = np.maximum(self.state[2:4], 2)
        residual = np.eye(8)
        residual[:, :4] -= gain
        self.cov = residual @ self.cov @ residual.T + gain @ noise @ gain.T

    def box(self):
        center, half = self.state[:2], self.state[2:4] / 2
        return np.r_[center-half, center+half]
