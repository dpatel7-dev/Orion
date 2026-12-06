"""Orion's world: stops on a map, a van that starts at the depot, and the shortest way round.

    tsp    visit every stop once and come back (the travelling salesperson)
    cvrp   the van carries so much; each stop wants some; when it can't carry the next one, it goes back
           to the depot to fill up (vehicle routing with a capacity)

A route is a list of stops, starting and ending at the depot (0), with a 0 in the middle wherever the van
goes back to fill up:  [0, 4, 2, 7, 0, 1, 3, 5, 6, 0]
"""
import numpy as np


class Map:
    def __init__(self, n=20, kind='tsp', seed=0):
        r = np.random.default_rng(seed)
        self.n, self.kind = n, kind
        self.xy = r.random((n + 1, 2))                         # 0 is the depot
        if kind == 'cvrp':
            self.xy[0] = r.uniform(0.3, 0.7, 2)
            self.demand = np.concatenate([[0], r.integers(1, 10, n)])
            self.capacity = int(r.integers(25, 41))
        else:
            self.demand = np.zeros(n + 1, int)
            self.capacity = 10 ** 9
        diff = self.xy[:, None, :] - self.xy[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(-1))

    def length(self, route):
        route = np.asarray(route)
        return float(self.dist[route[:-1], route[1:]].sum())

    def check(self, route):
        """Why the route isn't allowed, or None if it is."""
        if route[0] != 0 or route[-1] != 0:
            return 'it has to start and end at the depot'
        stops = [s for s in route if s != 0]
        if sorted(stops) != list(range(1, self.n + 1)):
            return 'every stop exactly once'
        load = 0
        for s in route[1:]:
            load = 0 if s == 0 else load + self.demand[s]
            if load > self.capacity:
                return 'the van can\'t carry that much (%d > %d)' % (load, self.capacity)
        return None


def maps(count, n=20, kind='tsp', seed=0):
    kinds = ['tsp', 'cvrp'] if kind == 'both' else [kind]
    return [Map(n, kinds[i % len(kinds)], seed * 7919 + i) for i in range(count)]


# ── the ordinary ways ──────────────────────────────────────────────────────────────────────────────

def nearest(m):
    """Always the nearest stop the van can still carry for; back to the depot when there's none."""
    route, left, load, at = [0], set(range(1, m.n + 1)), 0, 0
    while left:
        fits = [s for s in left if load + m.demand[s] <= m.capacity]
        if not fits:
            route.append(0)
            at, load = 0, 0
            continue
        nxt = min(fits, key=lambda s: m.dist[at, s])
        route.append(nxt)
        left.discard(nxt)
        load += m.demand[nxt]
        at = nxt
    return route + [0]


def two_opt(m, route, rounds=50):
    """Untangle each trip: wherever two legs cross, turn the bit between them round. Never makes it longer."""
    route = list(route)
    cuts = [i for i, s in enumerate(route) if s == 0]
    out = [0]
    for a, b in zip(cuts[:-1], cuts[1:]):
        trip = route[a:b + 1]
        for _ in range(rounds):
            better = False
            for i in range(1, len(trip) - 2):
                t = np.array(trip)
                j = np.arange(i + 1, len(trip) - 1)
                gain = m.dist[t[i - 1], t[i]] + m.dist[t[j], t[j + 1]] - m.dist[t[i - 1], t[j]] - m.dist[t[i], t[j + 1]]
                k = int(np.argmax(gain))
                if gain[k] > 1e-10:
                    jj = int(j[k])
                    trip[i:jj + 1] = trip[i:jj + 1][::-1]
                    better = True
            if not better:
                break
        out += trip[1:]
    return out
