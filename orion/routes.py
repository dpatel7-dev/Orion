"""Orion's world: stops on a map, vans that start at the depot, and the best way round.

    tsp          visit every stop once and come back (the travelling salesperson)
    cvrp         the van carries so much; when it can't carry the next stop's share it goes back to fill up
    deliveries   several vans, each stop wants its delivery inside a time window ("between 2 and 4"), each
                 stop takes a few minutes, and a van can't be late
    warehouse    picking an order: shelves in aisles, a cart that holds so many items, walking only along aisles

A route is a list of stops, starting and ending at the depot (0), with a 0 wherever a van goes back: each
part between two 0s is one trip. Trips go to the vans in turn: a van that's back starts its next trip.
Stops that no van can reach in time are left out, and said so (never a late delivery in a plan).
"""
import math

import numpy as np

KINDS = ('tsp', 'cvrp', 'deliveries', 'warehouse')


class Map:
    def __init__(self, n=20, kind='tsp', seed=0):
        r = np.random.default_rng(seed)
        self.n, self.kind = n, kind
        self.xy = r.random((n + 1, 2))                         # 0 is the depot
        self.demand = np.zeros(n + 1, int)
        self.capacity = 10 ** 9
        self.vans = 1
        self.open = np.zeros(n + 1)                            # hours from the start of the day
        self.close = np.full(n + 1, 1e9)
        self.service = np.zeros(n + 1)
        self.speed = 1e9                                       # map units an hour
        self.start, self.shift = 0.0, 1e9                      # the hour vans leave, the hour they must be back by
        self.names = None
        if kind in ('cvrp', 'deliveries'):
            self.xy[0] = r.uniform(0.3, 0.7, 2)
            self.demand = np.concatenate([[0], r.integers(1, 10, n)])
            self.capacity = int(r.integers(25, 41))
        if kind == 'deliveries':
            self.vans = int(r.integers(2, 5))
            self.speed = r.uniform(2.0, 3.0)                   # the map is a town ~25 km across, at 25-35 km/h
            self.service = np.concatenate([[0], r.uniform(0.05, 0.15, n)])
            start = r.uniform(0, 5, n)
            width = r.choice([1.0, 2.0, 3.0, 8.0], n)
            self.open = np.concatenate([[0], start])
            self.close = np.concatenate([[24], start + width])
            self.shift = 9.0
        if kind == 'warehouse':
            self._warehouse(r)
        else:
            diff = self.xy[:, None, :] - self.xy[None, :, :]
            self.dist = np.sqrt((diff ** 2).sum(-1))

    def _warehouse(self, r):
        """Aisles up the map, with a cross-aisle at the top and the bottom; the packing desk at the bottom left."""
        aisles, depth = int(r.integers(6, 14)), 1.0
        a = r.integers(0, aisles, self.n)
        y = r.uniform(0.05, 0.95, self.n) * depth
        x = (a + 0.5) / aisles
        self.xy = np.vstack([[0.0, 0.0], np.stack([x, y], 1)])
        self.demand = np.concatenate([[0], r.integers(1, 4, self.n)])
        self.capacity = int(r.integers(12, 25))
        X, Y = self.xy[:, 0], self.xy[:, 1]
        same = np.abs(X[:, None] - X[None]) < 1e-9
        across = np.abs(X[:, None] - X[None])
        round_top = (2 * depth - Y[:, None] - Y[None]) + across
        round_bottom = (Y[:, None] + Y[None]) + across
        self.dist = np.where(same, np.abs(Y[:, None] - Y[None]), np.minimum(round_top, round_bottom))

    # ── a route's length, and when each van gets where ──────────────────────────────────────────────
    def length(self, route):
        route = np.asarray(route)
        return float(self.dist[route[:-1], route[1:]].sum())

    def trips(self, route):
        out, cur = [], [0]
        for s in route[1:]:
            cur.append(s)
            if s == 0:
                if len(cur) > 2:
                    out.append(cur)
                cur = [0]
        return out

    @property
    def timed(self):
        return self.speed < 1e8

    @property
    def can_return(self):
        """Going back to the depot before the van has to only makes sense with loads or times."""
        return self.capacity < 10 ** 8 or self.timed or self.vans > 1

    @property
    def penalty(self):
        """What leaving a stop out costs, in distance: more than any detour could."""
        return 4.0 * float(self.dist[0].max()) + 1e-9

    def sub(self, idx):
        """A smaller map: the depot and the stops in idx (renumbered 1, 2, ...)."""
        idx = np.concatenate([[0], np.asarray(idx, int)])
        m = Map.__new__(Map)
        m.__dict__.update(self.__dict__)
        m.n = len(idx) - 1
        for k in ('xy', 'demand', 'open', 'close', 'service'):
            setattr(m, k, getattr(self, k)[idx])
        m.dist = self.dist[np.ix_(idx, idx)]
        m.names = [self.names[i] for i in idx] if self.names else None
        m.__dict__.pop('_scale', None)
        return m

    def schedule(self, route):
        """[(van, trip, [arrival hour at each stop of it], hour it's back)]: trips to the van that's back first."""
        free = [self.start] * self.vans
        out = []
        for trip in self.trips(route):
            v = int(np.argmin(free))
            t, times = free[v], []
            for a, b in zip(trip[:-1], trip[1:]):
                t += self.dist[a, b] / self.speed
                if b != 0:
                    t = max(t, self.open[b])
                    times.append(t)
                    t += self.service[b]
            free[v] = t
            out.append((v, trip, times, t))
        return out

    def check(self, route, allow_missing=False):
        """Why the route isn't allowed, or None if it is."""
        if route[0] != 0 or route[-1] != 0:
            return 'it has to start and end at the depot'
        stops = [s for s in route if s != 0]
        if len(set(stops)) != len(stops) or (not allow_missing and sorted(stops) != list(range(1, self.n + 1))):
            return 'every stop exactly once'
        load = 0
        for s in route[1:]:
            load = 0 if s == 0 else load + self.demand[s]
            if load > self.capacity:
                return 'the van can\'t carry that much (%d > %d)' % (load, self.capacity)
        for s in stops:
            if self.demand[s] > self.capacity:
                return 'stop %d wants more than a van holds' % s
        for v, trip, times, back in self.schedule(route):
            for s, t in zip(trip[1:-1], times):
                if t > self.close[s] + 1e-9:
                    return 'stop %d would be reached at %.2f h, after it closes at %.2f h' % (s, t, self.close[s])
            if back > self.shift + 1e-9:
                return 'a van would be back at %.2f h, after the end of its shift (%.2f h)' % (back, self.shift)
        return None

    def missing(self, route):
        return sorted(set(range(1, self.n + 1)) - set(route))


def maps(count, n=20, kind='tsp', seed=0):
    kinds = {'both': ['tsp', 'cvrp'], 'all': list(KINDS)}.get(kind, [kind])
    return [Map(n, kinds[i % len(kinds)], seed * 7919 + i) for i in range(count)]


def from_places(names, lat, lon, demand=None, open_h=None, close_h=None, service_h=None, vans=1, capacity=None,
                speed_kmh=30.0, start=0.0, end=24.0):
    """A map of real places (the first is the depot): distances along the ground (great-circle, times 1.3 for
    the bends in roads), in km; speed in km/h; times in hours of the day (13.5 is half past one)."""
    n = len(names) - 1
    m = Map.__new__(Map)
    m.n, m.kind, m.names = n, 'deliveries', list(names)
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2))
    m.dist = d * 1.3
    span = max(np.ptp(np.asarray(lat, float)), np.ptp(np.asarray(lon, float)), 1e-9)
    m.xy = np.stack([(np.asarray(lon, float) - np.min(lon)) / span, (np.asarray(lat, float) - np.min(lat)) / span], 1)
    m.demand = np.asarray(demand if demand is not None else [0] + [1] * n, int)
    m.capacity = int(capacity) if capacity else 10 ** 9
    m.vans, m.speed, m.start, m.shift = int(vans), float(speed_kmh), float(start), float(end)
    m.open = np.asarray(open_h if open_h is not None else [0] * (n + 1), float)
    m.close = np.asarray(close_h if close_h is not None else [24] * (n + 1), float)
    m.service = np.asarray(service_h if service_h is not None else [0] + [0.1] * n, float)
    m.close[0], m.demand[0], m.service[0] = 1e9, 0, 0
    return m


def from_shelves(names, aisle, metres, qty, cart, aisle_gap=3.0, aisle_length=30.0):
    """A warehouse order: the packing desk (first, at aisle 0) and the shelves to pick from. People walk along
    aisles; to change aisle they go round the front or the back. Distances in metres; cart = items it holds."""
    m = Map.__new__(Map)
    n = len(names) - 1
    m.n, m.kind, m.names = n, 'warehouse', list(names)
    X = np.asarray(aisle, float) * aisle_gap
    Y = np.clip(np.asarray(metres, float), 0, aisle_length)
    m.xy = np.stack([X, Y], 1) / max(aisle_length, X.max() + 1e-9)
    same = np.abs(X[:, None] - X[None]) < 1e-9
    across = np.abs(X[:, None] - X[None])
    m.dist = np.where(same, np.abs(Y[:, None] - Y[None]),
                      np.minimum(2 * aisle_length - Y[:, None] - Y[None], Y[:, None] + Y[None]) + across)
    m.demand = np.asarray(qty, int)
    m.demand[0] = 0
    m.capacity, m.vans = int(cart), 1
    m.speed, m.start, m.shift = 1e9, 0.0, 1e9
    m.open, m.close, m.service = np.zeros(n + 1), np.full(n + 1, 1e9), np.zeros(n + 1)
    return m


# ── the ordinary ways ──────────────────────────────────────────────────────────────────────────────

def options(m, at, t, load, left):
    """The stops a van at `at`, at hour t with `load` on board, could go to next: they fit in the van, it gets
    there before they close, and it can still be back before its shift ends. Returns (stops, arrival hours)."""
    lst = np.array(sorted(left), int)
    if not len(lst):
        return lst, np.zeros(0)
    arrive = np.maximum(t + m.dist[at, lst] / m.speed, m.open[lst])
    ok = ((load + m.demand[lst] <= m.capacity) & (arrive <= m.close[lst] + 1e-9)
          & (arrive + m.service[lst] + m.dist[lst, 0] / m.speed <= m.shift + 1e-9))
    return lst[ok], arrive[ok]


class Van:
    """Where a map's vans are while a route is being built: one van out at a time; the next trip goes to the
    van that's back first."""

    def __init__(self, m):
        self.m, self.route, self.left = m, [0], set(range(1, m.n + 1))
        self.free = [m.start] * m.vans
        self.v, self.at, self.load, self.t = 0, 0, 0, m.start

    def go(self, s, arrive=None):
        m = self.m
        self.route.append(int(s))
        if s == 0:
            self.free[self.v] = self.t + m.dist[self.at, 0] / m.speed
            self.v = int(np.argmin(self.free))
            self.at, self.load, self.t = 0, 0, self.free[self.v]
        else:
            self.t = (arrive if arrive is not None else max(self.t + m.dist[self.at, s] / m.speed, m.open[s])) + m.service[s]
            self.load += m.demand[s]
            self.left.discard(int(s))
            self.at = int(s)

    def choices(self):
        """The stops it could go to next (and when it'd get there), with the depot added if it's out; or
        None when the route is finished (whatever's left, no van can reach in time: it's left out)."""
        while True:
            cands, arrive = options(self.m, self.at, self.t, self.load, self.left)
            if len(cands):
                if self.at != 0 and self.m.can_return:
                    cands, arrive = np.append(cands, 0), np.append(arrive, self.t + self.m.dist[self.at, 0] / self.m.speed)
                return cands, arrive
            if self.at == 0:
                return None
            self.go(0)

    def done(self):
        return self.route if self.route[-1] == 0 and len(self.route) > 1 else self.route + [0]


def nearest(m):
    """The ordinary way: always the nearest stop the van can still serve in time (counting any wait for it to
    open); back to the depot when there's none. Stops no van can reach in time are left out (and said so)."""
    van = Van(m)
    while True:
        c = van.choices()
        if c is None:
            return van.done()
        cands, arrive = c
        keep = cands != 0
        cands, arrive = cands[keep], arrive[keep]
        how = (arrive - van.t) if m.timed else m.dist[van.at, cands]
        k = int(np.argmin(how))
        van.go(cands[k], arrive[k])


def two_opt(m, route, rounds=50):
    """Untangle each trip: wherever two legs cross, turn the bit between them round, if every stop is still
    reached in time. Never makes a route longer or late."""
    route = list(route)
    cuts = [i for i, s in enumerate(route) if s == 0]
    timed = m.timed
    for a, b in zip(cuts[:-1], cuts[1:]):
        for _ in range(rounds):
            better = False
            trip = route[a:b + 1]
            for i in range(1, len(trip) - 2):
                t = np.array(trip)
                j = np.arange(i + 1, len(trip) - 1)
                gain = m.dist[t[i - 1], t[i]] + m.dist[t[j], t[j + 1]] - m.dist[t[i - 1], t[j]] - m.dist[t[i], t[j + 1]]
                for k in np.argsort(-gain)[:3 if timed else 1]:
                    if gain[k] <= 1e-10:
                        break
                    jj = int(j[k])
                    cand = trip[:i] + trip[i:jj + 1][::-1] + trip[jj + 1:]
                    if timed and m.check(route[:a] + cand + route[b + 1:], allow_missing=True):
                        continue
                    trip = cand
                    route[a:b + 1] = trip
                    better = True
                    break
            if not better:
                break
    return route


def tidy(route):
    out = [0]
    for s in route:
        if s != 0 or out[-1] != 0:
            out.append(int(s))
    return out if out[-1] == 0 else out + [0]


def cost(m, route):
    """Distance, plus a big charge for every stop left out."""
    return m.length(route) + len(m.missing(route)) * m.penalty


def fit_in(m, route, s):
    """Route with s put where it adds least distance and every stop is still on time and fits; None if nowhere."""
    r = np.asarray(route)
    delta = m.dist[r[:-1], s] + m.dist[s, r[1:]] - m.dist[r[:-1], r[1:]]
    places = [(float(delta[i]), i + 1) for i in range(len(r) - 1)] + [(2 * float(m.dist[0, s]), len(r))]
    for _, i in sorted(places):
        cand = list(route[:i]) + [int(s)] + list(route[i:]) if i < len(r) else list(route) + [int(s), 0]
        if m.check(cand, allow_missing=True) is None:
            return cand
    return None


def repair(m, route, rounds=4):
    """Make any route allowed and as short as simple moves get it. A route that isn't allowed is thrown away for
    the nearest-stop one; then each trip is untangled, single stops are moved to wherever they cost least (in
    any trip), and stops that were left out are fitted in wherever they can still be reached in time. Every
    change is checked, so the result is always allowed, and it's never longer (or missing more) than it was."""
    route = tidy(route)
    if m.check(route, allow_missing=True):
        route = nearest(m)
    route = two_opt(m, route)
    for _ in range(rounds):
        before = cost(m, route)
        for s in m.missing(route):
            better = fit_in(m, route, s)
            if better is not None:
                route = better
        for s in [x for x in route if x]:
            without = tidy([x for x in route if x != s])
            moved = fit_in(m, without, s)
            if moved is not None and m.length(moved) < m.length(route) - 1e-9:
                route = moved
        route = two_opt(m, route)
        if cost(m, route) >= before - 1e-9:
            break
    assert m.check(route, allow_missing=True) is None
    return route
