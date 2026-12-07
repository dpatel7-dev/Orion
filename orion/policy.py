"""Orion's dispatcher: whenever a van has to choose, it looks at every place the van could go next (only ones
that fit in the van and that it can reach in time) and gives each a score; the van goes to the best. A small
network does the scoring, on Hyperion:

    16 things about each candidate -> 32 (ReLU) -> joined with the 16 again -> 1 score

The 16 things: how far it is (and how that compares with the others), how far it is from the depot, what it
needs and what the van has left, how long until it closes and how long the van would wait for it to open,
how much of the van's shift would be left, whether it's the depot, how crowded its corner of the map is, and
so on. The "joined with the 16 again" part starts out as "nearer is better", so a new dispatcher already
drives about like the nearest-stop rule, and learning starts from there.

Every candidate of every map in a batch is one row of one matrix: so a whole batch of vans picking their
next stop is two multiplies on Hyperion. And because it only ever chooses among allowed places, its routes
are always allowed: never over a van's load, never late.
"""
import json

import numpy as np

from .routes import Van

FEATURES = 16
HIDDEN = 32


class Dispatcher:
    def __init__(self, hidden=HIDDEN, seed=0):
        r = np.random.default_rng(seed)
        self.hidden = hidden
        self.w1 = r.normal(0, np.sqrt(2.0 / FEATURES), (FEATURES, hidden)).astype(np.float32)
        w2 = np.zeros((hidden + FEATURES, 1), np.float32)
        w2[:hidden, 0] = r.normal(0, 0.05, hidden)
        w2[hidden + 0, 0] = -1.0                     # nearer is better, to start with,
        w2[hidden + 8, 0] = -5.0                     # don't go back to the depot until you have to,
        w2[hidden + 12, 0] = -10.0                   # and waiting for a place to open counts as distance
        self.w2 = w2

    def flat(self):
        return np.concatenate([self.w1.ravel(), self.w2.ravel()])

    def set_flat(self, v):
        n1 = self.w1.size
        self.w1 = v[:n1].reshape(self.w1.shape).astype(np.float32)
        self.w2 = v[n1:].reshape(self.w2.shape).astype(np.float32)
        return self

    def weights(self, flat):
        n1 = self.w1.size
        return flat[:n1].reshape(self.w1.shape).astype(np.float32), flat[n1:].reshape(self.w2.shape).astype(np.float32)

    def score(self, eng, f, weights=None):
        w1, w2 = weights or (self.w1, self.w2)
        h = np.maximum(eng.mm(f, w1), 0)
        return eng.mm(np.concatenate([h, f], 1), w2)[:, 0]

    def save(self, path, extra=None):
        np.savez(path, w1=self.w1, w2=self.w2, __extra__=json.dumps(extra or {}))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        if z['w1'].shape[0] != FEATURES:
            raise SystemExit('%s is from an older Orion (%d things per stop, now %d): train a new one'
                             % (path, z['w1'].shape[0], FEATURES))
        d = cls(hidden=z['w1'].shape[1])
        d.w1, d.w2 = z['w1'].astype(np.float32), z['w2'].astype(np.float32)
        return d, json.loads(str(z['__extra__']))


def scale(m):
    """1 / (twice the average distance from a stop to its nearest neighbour): so a typical hop is about 0.5 on
    any map, in any units (a unit square, kilometres, metres of warehouse)."""
    if '_scale' not in m.__dict__:
        d = m.dist[1:, 1:] + np.eye(m.n) * 1e18
        nn = float(d.min(1).mean()) if m.n > 1 else float(m.dist[0, 1:].mean() if m.n else 1.0)
        m._scale = 1.0 / (2 * nn) if nn > 0 else 1.0
    return m._scale


def features(m, van, cands, arrive):
    """The 16 things about each candidate next stop (rows), for the van that's choosing."""
    s = scale(m)
    at, t, load, left = van.at, van.t, van.load, van.left
    cands = np.asarray(cands, int)
    k = len(cands)
    d = m.dist[at, cands] * s
    lst = np.array(sorted(left), int)
    crowd = np.zeros(k)
    if len(lst) >= 2:
        D = m.dist[np.ix_(cands, lst)].copy()
        D[cands[:, None] == lst[None, :]] = np.inf
        crowd = np.sort(D, 1)[:, :3]
        crowd = np.where(np.isfinite(crowd), crowd, np.nan)
        crowd = np.nan_to_num(np.nanmean(crowd, 1), nan=0.0) * s
        crowd[cands == 0] = 0
    home = m.xy[at] - m.xy[0]
    step = m.xy[cands] - m.xy[at]
    away = (step @ home) / (np.linalg.norm(step, axis=1) * (np.linalg.norm(home) + 1e-9) + 1e-9)
    capped = m.capacity < 10 ** 8
    cap = m.capacity if capped else 1
    order = np.argsort(np.argsort(d, kind='stable'), kind='stable') / max(1, k - 1)
    if m.timed:
        travel = t + m.dist[at, cands] / m.speed
        slack = np.clip(m.close[cands] - arrive, 0, 4)
        wait = np.clip(m.open[cands] - travel, 0, 4)
        spare = np.clip((m.shift - (arrive + m.service[cands] + m.dist[cands, 0] / m.speed)) / max(1e-9, m.shift - m.start), 0, 1)
    else:
        slack, wait, spare = np.zeros(k), np.zeros(k), np.ones(k)
    return np.stack([
        d,                                                        # how far
        order,                                                    # nearest is 0, furthest 1
        d - d.min(),                                              # how much further than the nearest
        m.dist[cands, 0] * s,                                     # from there to the depot
        np.full(k, m.dist[at, 0] * s),                            # from here to the depot
        m.demand[cands] / cap if capped else np.zeros(k),         # what it needs
        np.full(k, (m.capacity - load) / cap if capped else 1.0), # what the van has left
        np.full(k, len(left) / max(1, m.n)),                      # how much is left to do
        (cands == 0) * 1.0,                                       # it's the depot
        crowd,                                                    # how crowded its corner is
        away,                                                     # heading away from the depot, or back
        slack,                                                    # hours until it closes, when we'd get there
        wait,                                                     # hours we'd wait for it to open
        spare,                                                    # how much of the shift would be left
        np.full(k, 1.0 if m.timed else 0.0),                      # this map has times at all
        np.ones(k),
    ], 1).astype(np.float32)


def drive(dispatcher, eng, ms, weights=None):
    """Every map in ms driven by the dispatcher at once (one batch of candidates per step). Returns the routes."""
    vans = [Van(m) for m in ms]
    live = list(range(len(ms)))
    while live:
        rows, owners, still = [], [], []
        for i in live:
            c = vans[i].choices()
            if c is None:
                continue
            still.append(i)
            rows.append(features(ms[i], vans[i], *c))
            owners.append((i, c))
        live = still
        if not rows:
            break
        sc = dispatcher.score(eng, np.concatenate(rows), weights)
        at = 0
        for i, (cands, arrive) in owners:
            k = int(np.argmax(sc[at:at + len(cands)]))
            at += len(cands)
            vans[i].go(cands[k], arrive[k])
    return [v.done() for v in vans]
