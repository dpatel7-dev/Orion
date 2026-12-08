"""Orion for any "who does what, and when" day. A crew (people, or machines), each with their skills, their
hours and where they start from; and a list of jobs, each with how long it takes, who can do it, when it can
be done, how much it matters, and which jobs have to be finished first. Deliveries are one kind of day like
this; so are a repair firm's call-outs, a cleaning crew's houses, home-care visits, setting up an event, or a
workshop's jobs on its machines.

    World            the crew, the jobs, and how long it takes to get between places
    made_up(seed)    a made-up day, to learn on
    plan(...)        whenever someone is free, Orion's dispatcher picks which of the jobs they could do next
                     they do (on Hyperion); many days at once
    timeline(...)    when each job happens, given each person's jobs in order (and whether that all works)
    repair(...)      jobs that were left out, fitted in wherever they still can be
    value(...)       how good a day's plan is: the share of the jobs' worth that gets done (a job of
                     priority 5 is worth 16 of priority 1), less a little for travel and for uneven days

Rules every plan keeps (check() checks them): a job only goes to someone with its skill; it starts no earlier
than its window opens and ends before it closes; it starts only after the jobs it comes after have finished
(whoever did them); and everyone is back where they started before their day ends. A job that can't be fitted
in is left out and said so, never squeezed in late.
"""
import numpy as np

from .policy import Dispatcher

FEATURES = 16
TRAVEL = 0.03            # value lost per hour of travel, per person
UNEVEN = 0.02            # value lost per hour of spread in how long people work


def worth(priority):
    return 2.0 ** (np.asarray(priority) - 1)


class World:
    def __init__(self, jobs, crew, travel=None):
        """jobs: dicts with name, hours, skill ('' = anyone), early, late (hours of the day), priority (1-5),
        after (indexes of jobs to finish first), place (index into travel, or -1 for no travel).
        crew: dicts with name, skills (a set), start, end (hours), home (index into travel, or -1), and at (where they
        are when the day starts, if it isn't home: a re-plan starts people where they are)."""
        self.jobs, self.crew = jobs, crew
        self.n, self.m = len(jobs), len(crew)
        self.hours = np.array([j['hours'] for j in jobs], float)
        self.early = np.array([j.get('early', 0.0) for j in jobs], float)
        self.late = np.array([j.get('late', 48.0) for j in jobs], float)
        self.pri = np.array([j.get('priority', 3) for j in jobs], int)
        self.place = np.array([j.get('place', -1) for j in jobs], int)
        self.after = [list(j.get('after', [])) for j in jobs]
        self.skill = [j.get('skill', '') or '' for j in jobs]
        self.start = np.array([c['start'] for c in crew], float)
        self.end = np.array([c['end'] for c in crew], float)
        self.home = np.array([c.get('home', -1) for c in crew], int)
        self.begin = np.array([c.get('at', c.get('home', -1)) for c in crew], int)
        self.skills = [set(c.get('skills', ())) for c in crew]
        self.travel = np.zeros((1, 1)) if travel is None else np.asarray(travel, float)
        self.can = np.array([[s == '' or s in self.skills[w] for s in self.skill] for w in range(self.m)], bool)
        self.unlocks = np.zeros(self.n)
        for j in range(self.n):
            for d in self.after[j]:
                self.unlocks[d] += 1
        real = self.travel[self.travel > 0]
        self.scale = float(np.median(real)) if real.size else 0.25
        self.total = float(worth(self.pri).sum())

    def go(self, a, b):
        return 0.0 if a < 0 or b < 0 else float(self.travel[a, b])


# ── made-up days ─────────────────────────────────────────────────────────────────────────────────────────
SKILLS = ('a', 'b', 'c', 'd')


def made_up(seed, people=None, jobs=None):
    r = np.random.default_rng(seed)
    m = int(people or r.integers(2, 7))
    n = int(jobs or r.integers(10, 36))
    places = r.random() < 0.85
    xy = r.random((n + m, 2)) * r.uniform(8, 30)                     # km: a town, or a county
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) * 1.3
    travel = d / r.uniform(25, 45) if places else None              # hours
    crew = []
    for w in range(m):
        sk = {s for s in SKILLS if r.random() < 0.4} or {SKILLS[int(r.integers(len(SKILLS)))]}
        start = float(r.choice([7.0, 8.0, 8.5, 9.0]))
        crew.append({'name': 'p%d' % w, 'skills': sk, 'start': start, 'end': start + float(r.choice([4.0, 6.0, 8.0, 9.0])),
                     'home': n + w if places else -1})
    hours = r.uniform(0.25, 2.0, n)
    have = sum(c['end'] - c['start'] for c in crew)
    hours *= r.uniform(0.6, 1.4) * have / hours.sum()                # from a light day to too much to do
    out = []
    for j in range(n):
        job = {'name': 'j%d' % j, 'hours': float(min(hours[j], 4.0)), 'priority': int(r.choice([1, 2, 3, 4, 5], p=[.15, .25, .3, .2, .1])),
               'skill': '' if r.random() < 0.35 else SKILLS[int(r.integers(len(SKILLS)))], 'place': j if places else -1,
               'after': [int(r.integers(j))] if j and r.random() < 0.2 else []}
        if r.random() < 0.5:
            job['early'] = float(r.uniform(7, 15))
            job['late'] = job['early'] + job['hours'] + float(r.choice([0.5, 1.0, 2.0, 3.0, 4.0]))
        out.append(job)
    return World(out, crew, travel)


# ── when things happen ───────────────────────────────────────────────────────────────────────────────────
def timeline(world, seqs, eps=1e-6):
    """seqs: each person's jobs, in order. Returns (when, problem): when[j] = (person, start, end) and
    when[('back', person)] = when they're back; problem is None when every rule is kept, or what's wrong."""
    when, ptr = {}, [0] * world.m
    t = world.start.copy()
    at = world.begin.copy()
    moved = True
    while moved:
        moved = False
        for w in range(world.m):
            while ptr[w] < len(seqs[w]):
                j = seqs[w][ptr[w]]
                if any(d not in when for d in world.after[j]):
                    break
                ready = max([world.early[j], t[w] + world.go(at[w], world.place[j])] + [when[d][2] for d in world.after[j]])
                when[j] = (w, ready, ready + world.hours[j])
                t[w], at[w] = ready + world.hours[j], world.place[j] if world.place[j] >= 0 else at[w]
                ptr[w] += 1
                moved = True
    for w in range(world.m):
        when[('back', w)] = t[w] + world.go(at[w], world.home[w])
    stuck = [w for w in range(world.m) if ptr[w] < len(seqs[w])]
    if stuck:
        return when, '%s can\'t start %s: it waits on a job nobody does first' % (
            world.crew[stuck[0]]['name'], world.jobs[seqs[stuck[0]][ptr[stuck[0]]]]['name'])
    return when, problem(world, seqs, when, eps)


def problem(world, seqs, when, eps=1e-6):
    seen = set()
    for w, seq in enumerate(seqs):
        for j in seq:
            name = world.jobs[j]['name']
            if j in seen:
                return '%s is planned twice' % name
            seen.add(j)
            if not world.can[w, j]:
                return '%s needs %s, which %s doesn\'t have' % (name, world.skill[j], world.crew[w]['name'])
            _, s, e = when[j]
            if s < world.early[j] - eps or e > world.late[j] + eps:
                return '%s is outside its window' % name
            for d in world.after[j]:
                if when[d][2] > s + eps:
                    return '%s starts before %s is finished' % (name, world.jobs[d]['name'])
        if when[('back', w)] > world.end[w] + eps:
            return '%s isn\'t back before the end of their day' % world.crew[w]['name']
    return None


def check(world, seqs):
    return timeline(world, seqs)[1]


def value(world, seqs, when=None):
    when = when or timeline(world, seqs)[0]
    done = [j for s in seqs for j in s]
    got = float(worth(world.pri[done]).sum()) / world.total if done else 0.0
    travel = sum(world.go(*leg) for w, s in enumerate(seqs) for leg in _legs(world, w, s))
    worked = np.array([sum(world.hours[j] for j in s) for s in seqs])
    return got - TRAVEL * travel / max(1, world.m) - UNEVEN * float(worked.std())


def _legs(world, w, seq):
    places = [world.begin[w]] + [world.place[j] for j in seq] + [world.home[w]]
    places = [p for p in places if p >= 0]
    return list(zip(places[:-1], places[1:]))


# ── the dispatcher ───────────────────────────────────────────────────────────────────────────────────────
def options(world, w, t, at, todo, fin):
    """The jobs person w could do next (from time t, at place at), each with when it would start: (jobs, starts)."""
    out, starts = [], []
    for j in todo:
        if not world.can[w, j] or any(d not in fin for d in world.after[j]):
            continue
        start = max([world.early[j], t + world.go(at, world.place[j])] + [fin[d] for d in world.after[j]])
        end = start + world.hours[j]
        there = world.place[j] if world.place[j] >= 0 else at
        if end <= world.late[j] + 1e-9 and end + world.go(there, world.home[w]) <= world.end[w] + 1e-9:
            out.append(j)
            starts.append(start)
    return out, starts


def features(world, w, t, at, cands, starts, todo, worked):
    """The 16 things about each job person w could do next."""
    k = len(cands)
    c = np.asarray(cands, int)
    s = np.asarray(starts, float)
    sc = world.scale
    go = np.array([world.go(at, world.place[j]) for j in c]) / sc
    order = np.argsort(np.argsort(go, kind='stable'), kind='stable') / max(1, k - 1)
    able = world.can[:, c].sum(0)
    left_unlocks = np.array([sum(1 for x in todo if j in world.after[x]) for j in c], float)
    end = s + world.hours[c]
    there = np.where(world.place[c] >= 0, world.place[c], at)
    home = np.array([world.go(p, world.home[w]) for p in there])
    shift = max(1e-9, world.end[w] - world.start[w])
    return np.stack([
        go,                                                             # how far
        order,                                                          # nearest is 0, furthest 1
        go - go.min(),                                                  # how much further than the nearest
        np.clip(s - (t + go * sc), 0, 4),                               # hours they'd wait before it can start
        np.clip(world.late[c] - end, 0, 8) / 4,                         # hours to spare before it must be done
        np.clip(world.hours[c], 0, 4) / 2,                              # how long it takes
        (world.pri[c] - 1) / 4.0,                                       # how much it matters
        1.0 / np.maximum(1, able),                                      # how few others could do it
        np.clip(left_unlocks, 0, 4) / 2,                                # jobs waiting on it
        np.clip((world.end[w] - end - home) / shift, 0, 1),             # how much of their day would be left
        np.full(k, (worked[w] - worked.mean()) / 4),                    # how much they've worked, against the rest
        np.clip(world.late[c] - world.early[c] - world.hours[c], 0, 8) / 4,   # how wide its window is
        np.full(k, len(todo) / max(1, world.n)),                        # how much is left to do
        np.clip(worth(world.pri[c]) / 16 / np.maximum(world.hours[c], 0.25), 0, 4) / 2,   # its worth per hour
        home / sc,                                                      # from there back home
        np.ones(k),
    ], 1).astype(np.float32)


class Crew(Dispatcher):
    """Orion's dispatcher, for crews: the same network (16 -> 32 -> joined with the 16 -> 1). It starts out
    as exactly the plain rule (most important, most urgent, nearest, fewest others able to do it, first), and
    learns from there."""

    def __init__(self, hidden=32, seed=0):
        super().__init__(hidden, seed)
        h = self.hidden
        self.w2[:h, 0] = 0.0                       # so it starts out exactly as the rule
        self.w2[h:, 0] = RULE

    @classmethod
    def load(cls, path):
        d, extra = Dispatcher.load(path)
        if extra.get('kind') != 'crew':
            raise SystemExit('%s is a delivery dispatcher, not a crew one: train one with python3 train.py --kind crew' % path)
        c = cls(hidden=d.hidden)
        c.w1, c.w2 = d.w1, d.w2
        return c, extra


RULE = np.zeros(FEATURES, np.float32)
RULE[0], RULE[3], RULE[4], RULE[6], RULE[7], RULE[8] = -1.0, -3.0, -0.5, 1.5, 1.5, 0.6


class Rule:
    """The plain rule, without Hyperion: what Orion has to beat."""

    def score(self, eng, f, weights=None):
        return np.asarray(f, np.float32) @ RULE


def plan(worlds, who, eng, weights=None):
    """Every world planned at once: whenever someone is free, they pick their next job from the ones they
    could do (one multiply for every choice being made, across all the worlds). Returns each world's seqs."""
    st = []
    for wd in worlds:
        st.append({'t': wd.start.copy(), 'at': wd.begin.copy(), 'todo': set(range(wd.n)), 'fin': {},
                   'seqs': [[] for _ in range(wd.m)], 'worked': np.zeros(wd.m), 'out': set(), 'wait': set()})
    live = list(range(len(worlds)))
    while live:
        rows, owners, still = [], [], []
        for i in live:
            wd, s = worlds[i], st[i]
            free = [w for w in range(wd.m) if w not in s['out'] and w not in s['wait']]
            if not free or not s['todo']:
                continue
            w = min(free, key=lambda x: (s['t'][x], x))
            cands, starts = options(wd, w, s['t'][w], s['at'][w], s['todo'], s['fin'])
            if not cands:
                # nothing now: they may get something once someone else finishes a job it waits on
                blocked = any(any(d not in s['fin'] for d in wd.after[j]) and wd.can[w, j] for j in s['todo'])
                (s['wait'] if blocked else s['out']).add(w)
                still.append(i)
                continue
            still.append(i)
            rows.append(features(wd, w, s['t'][w], s['at'][w], cands, starts, s['todo'], s['worked']))
            owners.append((i, w, cands, starts))
        live = still
        if not rows:
            continue
        sc = who.score(eng, np.concatenate(rows), weights)
        at = 0
        for i, w, cands, starts in owners:
            k = int(np.argmax(sc[at:at + len(cands)]))
            at += len(cands)
            wd, s, j = worlds[i], st[i], cands[k]
            end = starts[k] + wd.hours[j]
            s['seqs'][w].append(j)
            s['fin'][j] = end
            s['todo'].discard(j)
            s['t'][w] = end
            if wd.place[j] >= 0:
                s['at'][w] = wd.place[j]
            s['worked'][w] += wd.hours[j]
            s['wait'].clear()                       # something finished: whoever was waiting can look again
        live = [i for i in live if st[i]['todo'] and any(w not in st[i]['out'] and w not in st[i]['wait'] for w in range(worlds[i].m))]
    return [s['seqs'] for s in st]


# ── fitting in what was left out ─────────────────────────────────────────────────────────────────────────
def travelled(world, seqs):
    return sum(world.go(*leg) for w, s in enumerate(seqs) for leg in _legs(world, w, s))


def _waiters(world, seqs):
    """For each person, the people who wait (directly or not) on one of their jobs, themselves included."""
    owner = {j: w for w, s in enumerate(seqs) for j in s}
    waits_on = [set() for _ in range(world.m)]                      # waits_on[u]: people who wait on u's jobs
    for v, s in enumerate(seqs):
        for j in s:
            for d in world.after[j]:
                if d in owner and owner[d] != v:
                    waits_on[owner[d]].add(v)
    out = []
    for w in range(world.m):
        group, todo = {w}, [w]
        while todo:
            for v in waits_on[todo.pop()]:
                if v not in group:
                    group.add(v)
                    todo.append(v)
        out.append(group)
    return out


def _retime(world, seqs, group, when, eps=1e-6):
    """timeline() for just these people, with everyone else's finishing times taken from `when` (right when nobody
    outside the group waits on a job inside it). Returns (back times, problem)."""
    mine, ptr, back = {}, {w: 0 for w in group}, {}
    t = {w: world.start[w] for w in group}
    at = {w: world.begin[w] for w in group}
    inside = {j for w in group for j in seqs[w]}

    def fin(d):
        if d in mine:
            return mine[d][2]
        if d not in inside and d in when:
            return when[d][2]
        return None
    moved = True
    while moved:
        moved = False
        for w in sorted(group):
            while ptr[w] < len(seqs[w]):
                j = seqs[w][ptr[w]]
                deps = [fin(d) for d in world.after[j]]
                if any(x is None for x in deps):
                    break
                ready = max([world.early[j], t[w] + world.go(at[w], world.place[j])] + deps)
                mine[j] = (w, ready, ready + world.hours[j])
                t[w], at[w] = ready + world.hours[j], world.place[j] if world.place[j] >= 0 else at[w]
                ptr[w] += 1
                moved = True
    for w in group:
        if ptr[w] < len(seqs[w]):
            return back, 'stuck'
        back[w] = t[w] + world.go(at[w], world.home[w])
        for j in seqs[w]:
            if not world.can[w, j]:
                return back, 'skill'
            _, st, e = mine[j]
            if st < world.early[j] - eps or e > world.late[j] + eps:
                return back, 'window'
        if back[w] > world.end[w] + eps:
            return back, 'late home'
    return back, None


def _leg_sum(world, w, seq):
    return sum(world.go(*leg) for leg in _legs(world, w, seq))


def repair(world, seqs, rounds=2):
    """Each job left out (the most important first) goes in wherever the plan still keeps every rule, where it
    adds least travel; then each person's jobs are moved to where they cut travel, if every rule still holds.
    (Each try re-times only the person it changes and whoever waits on their jobs, so a company's day of hundreds
    of jobs stays quick. The answer is the same as re-timing everyone.)"""
    seqs = [list(s) for s in seqs]
    for _ in range(rounds):
        done = {j for s in seqs for j in s}
        left = sorted(set(range(world.n)) - done, key=lambda j: (-world.pri[j], j))
        changed = False
        when = groups = total = None
        for j in left:
            if any(d not in done for d in world.after[j]):
                continue
            if when is None:
                when, groups, total = timeline(world, seqs)[0], _waiters(world, seqs), travelled(world, seqs)
            best = None
            for w in range(world.m):
                if not world.can[w, j]:
                    continue
                trial = list(seqs)
                for k in range(len(seqs[w]) + 1):
                    trial[w] = seqs[w][:k] + [j] + seqs[w][k:]
                    back, bad = _retime(world, trial, groups[w], when)
                    if bad:
                        continue
                    key = (total - _leg_sum(world, w, seqs[w]) + _leg_sum(world, w, trial[w]) + 0.01 * back[w], w, k)
                    if best is None or key < best[0]:
                        best = (key, w, trial[w])
            if best:
                seqs[best[1]] = best[2]
                done.add(j)
                changed = True
                when = None                                   # (the day changed: time it again for the next job)
        if not changed:
            break
    return tidy(world, seqs)


def tidy(world, seqs):
    """Move single jobs to a better place in the same person's day, while that cuts travel and keeps the rules."""
    seqs = [list(s) for s in seqs]
    groups = _waiters(world, seqs)                               # (moving a job within a day doesn't change who waits on whom)
    better = True
    while better:
        better = False
        for w in range(world.m):
            when = timeline(world, seqs)[0]
            now = _leg_sum(world, w, seqs[w])
            for a in range(len(seqs[w])):
                for b in range(len(seqs[w])):
                    if a == b:
                        continue
                    seq = list(seqs[w])
                    seq.insert(b, seq.pop(a))
                    t = _leg_sum(world, w, seq)
                    if t >= now - 1e-9:
                        continue
                    trial = list(seqs)
                    trial[w] = seq
                    if not _retime(world, trial, groups[w], when)[1]:
                        seqs[w], now, better = seq, t, True
    return seqs


def why_left(world, seqs):
    """{job: why it's left out}, in words."""
    done = {j for s in seqs for j in s}
    out = {}
    for j in range(world.n):
        if j in done:
            continue
        name = world.jobs[j]
        if not world.can[:, j].any():
            out[j] = 'nobody here can do %s' % world.skill[j]
        elif any(d not in done for d in world.after[j]):
            out[j] = 'it comes after %s, which couldn\'t be fitted in' % ', '.join(
                world.jobs[d]['name'] for d in world.after[j] if d not in done)
        elif not any(world.start[w] <= world.late[j] - world.hours[j] and world.end[w] >= world.early[j] + world.hours[j]
                     for w in range(world.m) if world.can[w, j]):
            out[j] = 'nobody who can do it is working during its window'
        else:
            out[j] = 'there isn\'t time for it (%d min) in anyone\'s day' % round(name['hours'] * 60)
    return out


# ── the day changes: re-plan the rest of it ─────────────────────────────────────────────────────────────
def replan(world, seqs, now, late=None, new=()):
    """The rest of the day, from `now` (hours): what's started carries on with whoever has it (late: {job: extra
    hours it's running over}); everyone else starts from where they are, when they're free; what's not started
    yet, the jobs `new` (indexes in world that weren't known this morning) included, is planned again.
    Returns (the rest of the day as a World, the old index of each of its jobs, what was started: {job: (person,
    start, end)})."""
    late = late or {}
    new = set(new)
    # the morning as it really went: a job running over pushes back whatever that person had after it
    real = World([dict(job, hours=float(world.hours[i]) + late.get(i, 0.0)) for i, job in enumerate(world.jobs)], world.crew, world.travel)
    when, _ = timeline(real, seqs)
    started = {}
    for w, seq in enumerate(seqs):
        for j in seq:
            if j in when and j not in new and when[j][1] < now - 1e-9:
                started[j] = when[j]
    crew = []
    for w in range(world.m):
        c = dict(world.crew[w])
        mine = sorted((v[2], j) for j, v in started.items() if v[0] == w)
        free = max([now, float(world.start[w])] + [e for e, _ in mine])
        last = [j for _, j in mine if world.place[j] >= 0]
        c['start'] = free
        c['at'] = int(world.place[last[-1]]) if last else int(world.begin[w])
        # someone a job kept past the end of their day: they still have to get back (no more jobs for them)
        c['end'] = max(float(world.end[w]), free + world.go(c['at'], int(world.home[w])))
        crew.append(c)
    rest = [j for j in range(world.n) if j not in started]
    index = {j: k for k, j in enumerate(rest)}
    jobs = []
    for j in rest:
        d = dict(world.jobs[j])
        d['after'] = [index[a] for a in world.after[j] if a in index]       # (one that's under way will be finished)
        d['place'] = int(world.place[j])
        if j in new:
            d['early'] = max(float(world.early[j]), now)
        jobs.append(d)
    return World(jobs, crew, world.travel), rest, started
