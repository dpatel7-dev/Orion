"""Running a food drive (or any non-profit handing things out): who gets what, and who works when. Exact
maths, not guesses, so it's the same every time and you can say why.

    share(supply, need)       everyone gets the same share of what they need, as much as there is
    staff(seats, people)      fill every shift you can, with nobody doing more shifts than they have to
    boxes(...)                how many boxes each household's share fills

Both come with a check (check_share, check_staff), and the plan is checked before it's shown.
"""
import math
from collections import deque


def share(supply, need):
    """supply: {item: units on hand}; need: {household: {item: units they need}} (leave an item out, or 0, for
    a household that can't have it: allergies, diet, faith).

    For each item: if there's enough, everyone gets all they need. If not, everyone gets the same fraction of
    their need (rounded down to whole units), and the units left over go one at a time to whoever has the
    smallest share so far (a tie goes to the bigger household, then to whoever's first on the list). Nobody
    gets more than they need, nobody gets what they can't have, and no more is given than there is."""
    out = {h: {} for h in need}
    order = {h: i for i, h in enumerate(need)}
    for item, have in supply.items():
        have = int(have)
        wants = [(h, int(need[h].get(item, 0))) for h in need if int(need[h].get(item, 0)) > 0]
        total = sum(w for _, w in wants)
        if not total:
            continue
        if have >= total:
            for h, w in wants:
                out[h][item] = w
            continue
        got = {h: (have * w) // total for h, w in wants}
        left = have - sum(got.values())
        size = dict(wants)
        while left > 0:
            h = min((h for h, w in wants if got[h] < w), key=lambda h: (got[h] / size[h], -size[h], order[h]))
            got[h] += 1
            left -= 1
        for h, w in wants:
            if got[h]:
                out[h][item] = got[h]
    return out


def check_share(supply, need, given):
    """Why the handing-out is wrong, or None."""
    for item, have in supply.items():
        total = sum(g.get(item, 0) for g in given.values())
        if total > have:
            return 'more %s given (%d) than there is (%d)' % (item, total, have)
        wants = {h: int(need[h].get(item, 0)) for h in need if int(need[h].get(item, 0)) > 0}
        for h, g in given.items():
            if g.get(item, 0) > wants.get(h, 0):
                return '%s got more %s than they need (or can have)' % (h, item)
        if wants and total < min(have, sum(wants.values())):
            return 'some %s was kept back' % item
        if wants:
            fr = {h: given[h].get(item, 0) / w for h, w in wants.items()}
            lo = min(fr, key=fr.get)
            for h, f in fr.items():
                # moving one unit from h to the worst-off household would make things fairer: not allowed
                if given[h].get(item, 0) and (given[h][item] - 1) / wants[h] > fr[lo] + 1e-12 and \
                        (given[lo].get(item, 0) + 1) / wants[lo] < f - 1e-12 and given[lo].get(item, 0) < wants[lo]:
                    return '%s could give a unit of %s to %s and it would be fairer' % (h, item, lo)
    return None


def needs(households, items):
    """households: [{'name', 'people', 'avoid': set of words}]; items: [{'item', 'per_person', 'contains': set}].
    What each household needs of each item: people x per_person (rounded up), or nothing if the item contains
    anything they avoid."""
    out = {}
    for h in households:
        out[h['name']] = {}
        for it in items:
            if it['contains'] & h['avoid']:
                continue
            want = math.ceil(h['people'] * it['per_person'] - 1e-9)
            if want > 0:
                out[h['name']][it['item']] = want
    return out


def boxes(given, holds=20):
    """Boxes each household's share fills (holds units a box), at least one."""
    return {h: max(1, math.ceil(sum(g.values()) / holds)) for h, g in given.items()}


# ── volunteers and shifts ──────────────────────────────────────────────────────────────────────────

def _max_flow(cap, s, t):
    """Edmonds-Karp on a dict-of-dicts of capacities (changed in place to the leftover capacities)."""
    flow = 0
    while True:
        prev = {s: None}
        q = deque([s])
        while q and t not in prev:
            u = q.popleft()
            for v, c in cap[u].items():
                if c > 0 and v not in prev:
                    prev[v] = u
                    q.append(v)
        if t not in prev:
            return flow
        v, push = t, math.inf
        while prev[v] is not None:
            push = min(push, cap[prev[v]][v])
            v = prev[v]
        v = t
        while prev[v] is not None:
            u = prev[v]
            cap[u][v] -= push
            cap[v].setdefault(u, 0)
            cap[v][u] += push
            v = u
        flow += push


def _assign(seats, people, limit, lower=()):
    S, T = ('S',), ('T',)
    cap = {S: {}, T: {}}
    for p, (can, most) in people.items():
        cap[S][('p', p)] = min(most, limit - (p in lower))
        cap[('p', p)] = {('s', s): 1 for s in can if s in seats}
    for s, k in seats.items():
        cap.setdefault(('s', s), {})[T] = k
    for p in people:
        for s in people[p][0]:
            if s in seats:
                cap[('s', s)].setdefault(('p', p), 0)
    flow = _max_flow(cap, S, T)
    who = {s: [] for s in seats}
    for p, (can, _) in people.items():
        for s in can:
            if s in seats and cap[('p', p)].get(('s', s), 1) == 0:
                who[s].append(p)
    return flow, who


def staff(seats, people):
    """seats: {shift: people needed}; people: {name: (shifts they can do, most shifts they'll do)}.

    Fills as many seats as can possibly be filled (a maximum flow), and among all the ways of doing that,
    picks one where the busiest volunteer does as few shifts as possible, and as few people as possible do
    that many. Returns {shift: [names]}."""
    seats = {s: int(k) for s, k in seats.items()}
    people = {p: (list(can), int(most)) for p, (can, most) in people.items()}
    best, _ = _assign(seats, people, 10 ** 6)
    for limit in range(1, max([m for _, m in people.values()] + [1]) + 1):
        flow, who = _assign(seats, people, limit)
        if flow == best:
            lower = set()
            for p in people:
                if limit > 1 and _assign(seats, people, limit, lower | {p})[0] == best:
                    lower.add(p)
            who = _assign(seats, people, limit, lower)[1]
            return {s: sorted(w) for s, w in who.items()}
    return {s: [] for s in seats}


def check_staff(seats, people, who):
    """Why the rota is wrong, or None."""
    count = {}
    for s, names in who.items():
        if len(names) > seats.get(s, 0):
            return '%s has more people than it needs' % s
        if len(set(names)) != len(names):
            return 'someone is in %s twice' % s
        for p in names:
            if s not in people[p][0]:
                return '%s can\'t do %s' % (p, s)
            count[p] = count.get(p, 0) + 1
    for p, k in count.items():
        if k > people[p][1]:
            return '%s has more shifts than they offered' % p
    return None
