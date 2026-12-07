"""Evolution strategies: how Orion learns, with only forward passes (so only multiplies Hyperion does).

Each generation: a crowd of dispatchers, each the current one nudged at random (in pairs, one each way),
all drive the same batch of maps, and the current dispatcher moves towards the nudges that drove shortest.
A dispatcher's score is how much shorter its routes are than the nearest-stop rule's, on average
(0.05 means 5% shorter), where every stop left out (no van could reach it in time) counts as a long detour.
"""
import numpy as np

from .policy import drive
from .routes import cost, maps, nearest


def ranks(x):
    """Scores as evenly spaced numbers from -0.5 to 0.5 by their order; equal scores get equal ranks."""
    x = np.asarray(x, dtype=np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind='stable')] = np.arange(len(x))
    for v in np.unique(x):
        same = x == v
        r[same] = r[same].mean()
    return r / max(1, len(x) - 1) - 0.5


def gain(ms, routes, base=None):
    """How much shorter than the nearest-stop rule, on average: 0.05 is 5% shorter."""
    base = base or [cost(m, nearest(m)) for m in ms]
    return float(np.mean([b / cost(m, r) - 1 for m, r, b in zip(ms, routes, base)]))


class ES:
    def __init__(self, dispatcher, pairs=12, sigma=0.05, lr=0.02, seed=0):
        self.d, self.pairs, self.sigma, self.lr = dispatcher, pairs, sigma, lr
        self.rng = np.random.default_rng(seed)
        self.theta = dispatcher.flat().astype(np.float64)
        self.m = np.zeros_like(self.theta)
        self.v = np.zeros_like(self.theta)
        self.t = 0

    def generation(self, eng, count=24, n=20, kind='all', seed=0, source=None):
        ms = source(count, seed) if source else maps(count, n, kind, seed)
        base = [cost(m, nearest(m)) for m in ms]
        return self.step(lambda tries: [gain(ms, drive(self.d, eng, ms, self.d.weights(w)), base) for w in tries])

    def step(self, score_all):
        """One generation, for any job: score_all(list of weight vectors) -> their scores (higher is better)."""
        eps = self.rng.standard_normal((self.pairs, self.theta.size))
        scores = score_all([self.theta + sign * self.sigma * e for e in eps for sign in (1, -1)])
        r = ranks(scores).reshape(self.pairs, 2)
        grad = ((r[:, 0] - r[:, 1])[:, None] * eps).sum(0) / (self.pairs * self.sigma)
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        self.theta += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        self.d.set_flat(self.theta)
        return float(np.mean(scores))

    def state(self):
        return {'theta': self.theta, 'm': self.m, 'v': self.v, 't': self.t}

    def load_state(self, z):
        self.theta, self.m, self.v, self.t = z['theta'], z['m'], z['v'], int(z['t'])
        self.d.set_flat(self.theta)
