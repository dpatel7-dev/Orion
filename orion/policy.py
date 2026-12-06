"""Orion's dispatcher: at every stop, it looks at every place the van could go next and gives each one a
score; the van goes to the best. A small network does the scoring, on Hyperion:

    12 things about each candidate -> 32 (ReLU) -> joined with the 12 again -> 1 score

The 12 things: how far it is (and how that compares with the others), how far it is from the depot, what
it needs and what the van has left, whether it's the depot, how crowded its corner of the map is, and so
on. The "joined with the 12 again" part starts out as "nearer is better", so a new dispatcher already
drives like the nearest-stop rule, and learning starts from there.

Every candidate of every map in a batch is one row of one matrix: so a whole batch of vans picking their
next stop is two multiplies on Hyperion.
"""
import json

import numpy as np

FEATURES = 12
HIDDEN = 32


class Dispatcher:
    def __init__(self, hidden=HIDDEN, seed=0):
        r = np.random.default_rng(seed)
        self.hidden = hidden
        self.w1 = r.normal(0, np.sqrt(2.0 / FEATURES), (FEATURES, hidden)).astype(np.float32)
        w2 = np.zeros((hidden + FEATURES, 1), np.float32)
        w2[:hidden, 0] = r.normal(0, 0.05, hidden)
        w2[hidden + 0, 0] = -1.0                     # nearer is better, to start with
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
        d = cls(hidden=z['w1'].shape[1])
        d.w1, d.w2 = z['w1'].astype(np.float32), z['w2'].astype(np.float32)
        return d, json.loads(str(z['__extra__']))


def features(m, at, left, load, cands):
    """The 12 things about each candidate next stop (rows), for a van at `at` with `load` on board."""
    s = np.sqrt(m.n)                                   # distances in "a typical hop is about 0.5"
    d = m.dist[at, cands] * s
    nearest3 = np.zeros(len(cands))
    lst = np.array(sorted(left))
    for i, c in enumerate(cands):
        if c == 0 or len(lst) < 2:
            nearest3[i] = 0
        else:
            others = m.dist[c, lst[lst != c]]
            nearest3[i] = np.sort(others)[:3].mean() * s
    home = m.xy[at] - m.xy[0]
    step = m.xy[cands] - m.xy[at]
    away = (step @ home) / (np.linalg.norm(step, axis=1) * (np.linalg.norm(home) + 1e-9) + 1e-9)
    cap = m.capacity if m.kind == 'cvrp' else 1
    order = np.argsort(np.argsort(d)) / max(1, len(cands) - 1)
    return np.stack([
        d,                                                        # how far
        order,                                                    # nearest is 0, furthest 1
        d - d.min(),                                              # how much further than the nearest
        m.dist[cands, 0] * s,                                     # from there to the depot
        np.full(len(cands), m.dist[at, 0] * s),                   # from here to the depot
        m.demand[cands] / cap if m.kind == 'cvrp' else np.zeros(len(cands)),
        np.full(len(cands), (m.capacity - load) / cap if m.kind == 'cvrp' else 1.0),
        np.full(len(cands), len(left) / m.n),                     # how much is left to do
        (np.asarray(cands) == 0) * 1.0,                           # it's the depot
        nearest3,                                                 # how crowded its corner is
        away,                                                     # heading away from the depot, or back
        np.ones(len(cands)),
    ], 1).astype(np.float32)


def drive(dispatcher, eng, ms, weights=None):
    """Every map in ms driven by the dispatcher at once (one batch of candidates per step). Returns the routes."""
    state = [{'route': [0], 'left': set(range(1, m.n + 1)), 'load': 0, 'at': 0} for m in ms]
    while any(st['left'] for st in state):
        rows, owners = [], []
        for k, (m, st) in enumerate(zip(ms, state)):
            if not st['left']:
                continue
            fits = [c for c in sorted(st['left']) if st['load'] + m.demand[c] <= m.capacity]
            cands = fits + ([0] if (m.kind == 'cvrp' and st['at'] != 0) else [])
            if not fits:
                cands = [0]
            rows.append(features(m, st['at'], st['left'], st['load'], cands))
            owners.append((k, cands))
        sc = dispatcher.score(eng, np.concatenate(rows), weights)
        at = 0
        for k, cands in owners:
            pick = cands[int(np.argmax(sc[at:at + len(cands)]))]
            at += len(cands)
            st, m = state[k], ms[k]
            st['route'].append(pick)
            if pick == 0:
                st['load'] = 0
            else:
                st['left'].discard(pick)
                st['load'] += m.demand[pick]
            st['at'] = pick
    return [st['route'] + ([0] if st['route'][-1] != 0 or len(st['route']) == 1 else []) for st in state]
