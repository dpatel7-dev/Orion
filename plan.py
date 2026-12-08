"""Plan real work with Orion: a day's deliveries, picking a warehouse order, running a food drive, or any day
of jobs for a crew (who does what, and when).

    python3 plan.py deliveries examples/deliveries/stops.csv --vans 3 --van-holds 40 --start 9 --end 17
    python3 plan.py pick examples/warehouse/order.csv --cart 20
    python3 plan.py fooddrive examples/fooddrive
    python3 plan.py jobs examples/repairs/jobs.csv examples/repairs/people.csv
    python3 plan.py jobs examples/event/jobs.csv examples/event/people.csv
    python3 plan.py jobs examples/repairs/jobs.csv examples/repairs/people.csv --at 11:30 --add examples/repairs/urgent.csv \
        --late "Replace kitchen tap=45"          # the day changes at 11:30: re-plan the rest of it

Orion's trained dispatcher plans (runs/orion/best.npz, once you've trained one; until then the nearest-stop
rule does), on Hyperion if you say --backend board. Then the plan is repaired (each trip untangled, stops
moved to where they cost least, stops that were left out fitted in where they can still be reached) and
checked: every stop at most once, every one on time, no van over its load, every van back before the end of
its day. A stop no van can reach in time is listed, never quietly dropped. --out saves the plan as a CSV.

The CSVs (see the examples folder for each):
  deliveries   name, lat, lon, boxes, from, to, minutes      (first row: where the vans start; from/to: "13:30")
  pick         item, aisle, metres, qty                      (metres along the aisle from the front)
  fooddrive    a folder: pantry.csv, supplies.csv, households.csv, volunteers.csv, shifts.csv
  jobs         jobs.csv: job, minutes, skill, from, to, priority, after, lat, lon
               people.csv: name, skills, start, end, lat, lon
               (skill empty: anyone can; priority 1-5; after: jobs that must be finished first, separated by ;
               lat/lon: where it is, or where they start from; leave them out for jobs with no travel)
"""
import argparse
import csv
import os

import numpy as np

import hyperion_engine
from orion.fair import boxes, check_share, check_staff, needs, share, staff
from orion.policy import Dispatcher, drive
from orion.routes import cost, from_places, from_shelves, nearest, repair


def hours(text, default):
    text = (text or '').strip()
    if not text:
        return default
    if ':' in text:
        h, m = text.split(':')
        return int(h) + int(m) / 60
    return float(text)


def clock(h):
    m = int(round(h * 60))
    return '%d:%02d' % (m // 60, m % 60)


def read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return [{k.strip().lower(): (v or '').strip() for k, v in row.items() if k} for row in csv.DictReader(f)]


def best_route(m, model, eng):
    """Orion's route and the nearest-stop rule's, both repaired and checked; the better one, and the rule's."""
    plain = repair(m, nearest(m))
    if not model:
        return plain, plain, 'the nearest-stop rule (train Orion to do better: python3 train.py)'
    mine = repair(m, drive(model, eng, [m])[0])
    return (mine if cost(m, mine) <= cost(m, plain) else plain), plain, 'Orion'


def load_model(path):
    if path and os.path.exists(path):
        d, extra = Dispatcher.load(path)
        if extra.get('kind') == 'crew':
            raise SystemExit('%s is a crew dispatcher (for plan.py jobs), not a delivery one' % path)
        return d
    return None


def plural(k, unit):
    return '%d %s' % (k, unit[:-1] if k == 1 and unit.endswith('es') and unit != 'boxes' else (unit[:-2] if k == 1 and unit == 'boxes' else unit))


def show_vans(m, route, unit, names, who=None):
    """Each trip: when the van should leave (late enough not to wait at its first stop), each stop with when
    it gets there (and any wait for a place to open), and when it's back."""
    lines = []
    for v, trip, times, back in m.schedule(route):
        load = sum(int(m.demand[s]) for s in trip[1:-1])
        driver = who[v] if who else 'Van %d' % (v + 1)
        lines.append('%s, leaves %s with %s, back %s:' % (driver, clock(times[0] - m.dist[0, trip[1]] / m.speed), plural(load, unit), clock(back)))
        prev, ready = trip[1], times[0]
        for i, (s, t) in enumerate(zip(trip[1:-1], times)):
            note = []
            if not (m.open[s] <= m.start + 1e-9 and m.close[s] >= m.shift - 1e-9):
                note.append('open %s-%s' % (clock(m.open[s]), clock(m.close[s])))
            if i:
                wait = t - (ready + m.dist[prev, s] / m.speed)
                if wait > 1 / 60:
                    note.append('waits %d min for it to open' % round(wait * 60))
            lines.append('   %s  %-22s %s%s' % (clock(t), names[s], plural(int(m.demand[s]), unit), ('   (%s)' % '; '.join(note)) if note else ''))
            prev, ready = s, t + m.service[s]
    return lines


def checked(m, route):
    why = m.check(route, allow_missing=True)
    if why:
        raise SystemExit('the plan failed its check (this is a bug; please report it): ' + why)
    return 'checked: every stop at most once, all on time, no van over its load, every van back in time'


def write_routes(path, m, route, names, who=None):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['van', 'trip', 'order', 'stop', 'arrive', 'load'])
        for k, (v, trip, times, back) in enumerate(m.schedule(route)):
            for i, (s, t) in enumerate(zip(trip[1:-1], times)):
                w.writerow([who[v] if who else v + 1, k + 1, i + 1, names[s], clock(t), int(m.demand[s])])


# ── deliveries ──────────────────────────────────────────────────────────────────────────────────────

def deliveries(args, model, eng):
    rows = read(args.csv)
    names = [r['name'] for r in rows]
    m = from_places(names, [float(r['lat']) for r in rows], [float(r['lon']) for r in rows],
                    demand=[int(float(r.get('boxes') or 0)) for r in rows],
                    open_h=[hours(r.get('from'), args.start) for r in rows],
                    close_h=[hours(r.get('to'), args.end) for r in rows],
                    service_h=[float(r.get('minutes') or args.minutes) / 60 for r in rows],
                    vans=args.vans, capacity=args.van_holds, speed_kmh=args.kmh, start=args.start, end=args.end)
    route, plain, by = best_route(m, model, eng)
    print('%d stops, %d vans holding %s boxes each, %s-%s, %g km/h. Planned by %s.\n'
          % (m.n, m.vans, args.van_holds or 'any number of', clock(args.start), clock(args.end), args.kmh, by))
    print('\n'.join(show_vans(m, route, 'boxes', names)))
    left = m.missing(route)
    if left:
        print('\nNo van can get to these in time (send them another day, or add a van):')
        for s in left:
            print('   %-22s open %s-%s, %d boxes' % (names[s], clock(m.open[s]), clock(m.close[s]), m.demand[s]))
    print('\n%.1f km of driving (the nearest-stop rule, also repaired: %.1f km)' % (m.length(route), m.length(plain)))
    print(checked(m, route))
    if args.out:
        write_routes(args.out, m, route, names)
        print('saved %s' % args.out)


# ── a warehouse order ───────────────────────────────────────────────────────────────────────────────

def pick(args, model, eng):
    rows = read(args.csv)
    names = ['packing desk'] + [r['item'] for r in rows]
    m = from_shelves(names, [0] + [int(r['aisle']) for r in rows], [0] + [float(r['metres']) for r in rows],
                     [0] + [int(float(r.get('qty') or 1)) for r in rows], args.cart,
                     aisle_gap=args.aisle_gap, aisle_length=args.aisle_length)
    route, plain, by = best_route(m, model, eng)
    print('%d lines to pick, a cart of %d items, %d aisles of %g m. Planned by %s.\n' % (m.n, args.cart, max(int(r['aisle']) for r in rows), args.aisle_length, by))
    for k, trip in enumerate(m.trips(route)):
        print('Trip %d (%d items):' % (k + 1, sum(m.demand[s] for s in trip[1:-1])))
        for s in trip[1:-1]:
            r = rows[s - 1]
            print('   aisle %2s, %4.1f m   %-16s x%d' % (r['aisle'], float(r['metres']), names[s], m.demand[s]))
    print('\n%.0f m of walking (the nearest-shelf rule, also repaired: %.0f m)' % (m.length(route), m.length(plain)))
    print(checked(m, route))
    if args.out:
        write_routes(args.out, m, route, names)
        print('saved %s' % args.out)


# ── a food drive ────────────────────────────────────────────────────────────────────────────────────

def words(text):
    return {w.strip().lower() for w in (text or '').replace(',', ';').split(';') if w.strip()}


def fooddrive(args, model, eng):
    f = lambda name: os.path.join(args.folder, name)                     # noqa: E731
    pantry = read(f('pantry.csv'))[0]
    items = [{'item': r['item'], 'units': int(float(r['units'])), 'per_person': float(r['per_person']), 'contains': words(r.get('contains'))}
             for r in read(f('supplies.csv'))]
    homes = [{'name': r['name'], 'people': int(float(r['people'])), 'avoid': words(r.get('avoid')), 'row': r} for r in read(f('households.csv'))]
    vols = read(f('volunteers.csv'))
    seats = {r['shift']: int(float(r['people'])) for r in read(f('shifts.csv'))}

    # 1. who gets what
    supply = {it['item']: it['units'] for it in items}
    need = needs(homes, items)
    given = share(supply, need)
    why = check_share(supply, need, given)
    if why:
        raise SystemExit('the shares failed their check (this is a bug; please report it): ' + why)
    holds = int(float(pantry.get('box_holds') or 20))
    box = boxes(given, holds)
    print('FOOD: %d households, %d people.' % (len(homes), sum(h['people'] for h in homes)))
    for it in items:
        want = sum(n.get(it['item'], 0) for n in need.values())
        got = sum(g.get(it['item'], 0) for g in given.values())
        print('   %-20s %4d on hand, %4d needed: %s' % (it['item'], it['units'], want,
                                                       'everyone gets all they need' if got >= want else 'everyone gets about %d%% of their need' % (100 * got / max(1, want))))
    print('   (an item is never given to a household that avoids what it contains; leftovers: %s)'
          % (', '.join('%d %s' % (it['units'] - sum(g.get(it['item'], 0) for g in given.values()), it['item'])
                       for it in items if it['units'] > sum(g.get(it['item'], 0) for g in given.values())) or 'none'))

    # 2. who works when
    people = {r['name']: (sorted(words(r.get('can_do'))), int(float(r.get('most_shifts') or 1))) for r in vols}
    seats = {s.lower(): k for s, k in seats.items()}
    rota = staff(seats, people)
    why = check_staff(seats, people, rota)
    if why:
        raise SystemExit('the rota failed its check (this is a bug; please report it): ' + why)
    print('\nVOLUNTEERS (every seat that can be filled is, and nobody does more shifts than they have to):')
    for s, crew in rota.items():
        short = seats[s] - len(crew)
        print('   %-14s %s%s' % (s, ', '.join(crew) or 'nobody', ('   (%d more needed)' % short) if short else ''))

    # 3. deliveries for those who can't come
    deliver = args.deliver_shift or next((s for s in seats if 'deliver' in s), None)
    car = {r['name']: int(float(r.get('car_boxes') or 0)) for r in vols}
    drivers = [p for p in rota.get(deliver, []) if car.get(p, 0) > 0]
    out = [h for h in homes if h['row'].get('pick_up', 'yes').lower() in ('no', 'n', 'false', '0')]
    print('\nDELIVERIES: %d households can\'t come to the pantry.' % len(out))
    route, m = None, None
    if out and not drivers:
        print('   nobody with a car is on the %s shift: no deliveries can be planned' % deliver)
    elif out:
        start, end = hours(pantry.get('open'), 10), hours(pantry.get('close'), 15)
        names = [pantry['name']] + [h['name'] for h in out]
        rows = [pantry] + [h['row'] for h in out]
        m = from_places(names, [float(r['lat']) for r in rows], [float(r['lon']) for r in rows],
                        demand=[0] + [box[h['name']] for h in out],
                        open_h=[start] + [hours(h['row'].get('home_from'), start) for h in out],
                        close_h=[end] + [hours(h['row'].get('home_to'), end) for h in out],
                        service_h=[0] + [args.minutes / 60] * len(out),
                        vans=len(drivers), capacity=min(car[p] for p in drivers), speed_kmh=args.kmh, start=start, end=end)
        route, plain, by = best_route(m, model, eng)
        print('   %d drivers (%s); every car is loaded to at most %d boxes (the smallest car). Planned by %s.'
              % (len(drivers), ', '.join(drivers), m.capacity, by))
        print('\n'.join('   ' + line for line in show_vans(m, route, 'boxes', names, who=drivers)))
        for s in m.missing(route):
            print('   can\'t be reached in time: %s (home %s-%s, %d boxes): call them, or ask someone to take it by hand'
                  % (names[s], clock(m.open[s]), clock(m.close[s]), m.demand[s]))
        print('   %.1f km of driving in all (the nearest-house rule, also repaired: %.1f km)' % (m.length(route), m.length(plain)))
        print('   ' + checked(m, route))

    os.makedirs(os.path.join(args.folder, 'plan'), exist_ok=True)
    with open(os.path.join(args.folder, 'plan', 'boxes.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['household', 'people', 'boxes', 'picks up'] + [it['item'] for it in items])
        for h in homes:
            w.writerow([h['name'], h['people'], box[h['name']], h['row'].get('pick_up', 'yes')] + [given[h['name']].get(it['item'], 0) for it in items])
    with open(os.path.join(args.folder, 'plan', 'rota.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['shift', 'volunteer'])
        for s, crew in rota.items():
            for p in crew:
                w.writerow([s, p])
    if route is not None:
        write_routes(os.path.join(args.folder, 'plan', 'routes.csv'), m, route, names, who=drivers)
    print('\nsaved the plan: %s (boxes.csv, rota.csv%s)' % (os.path.join(args.folder, 'plan'), ', routes.csv' if route is not None else ''))


# ── a crew's jobs ───────────────────────────────────────────────────────────────────────────────────

def _place(r):
    try:
        return float(r['lat']), float(r['lon'])
    except (KeyError, ValueError):
        return None


def read_jobs(jobs_csv, people_csv, kmh=30.0):
    """The World for a jobs.csv and a people.csv (see the top of this file)."""
    from orion.crew import World
    jrows, prows = read(jobs_csv), read(people_csv)
    if not jrows or not prows:
        raise SystemExit('%s needs at least one row' % (jobs_csv if not jrows else people_csv))
    names = [r.get('job') or r.get('name') or 'job %d' % (i + 1) for i, r in enumerate(jrows)]
    index = {n.strip().lower(): i for i, n in enumerate(names)}
    places, lat, lon = [], [], []

    def where(r):
        p = _place(r)
        if p is None:
            return -1
        lat.append(p[0]), lon.append(p[1])
        places.append(p)
        return len(places) - 1
    jobs = []
    for r, name in zip(jrows, names):
        mins = r.get('minutes') or ''
        h = float(mins) / 60 if mins else float(r.get('hours') or 1)
        after = []
        for a in (r.get('after') or '').split(';'):
            if a.strip():
                if a.strip().lower() not in index:
                    raise SystemExit('%s comes after "%s", but there\'s no job called that in %s' % (name, a.strip(), jobs_csv))
                after.append(index[a.strip().lower()])
        jobs.append({'name': name, 'hours': h, 'skill': (r.get('skill') or '').strip().lower(),
                     'early': hours(r.get('from'), 0.0), 'late': hours(r.get('to'), 48.0),
                     'priority': min(5, max(1, int(float(r.get('priority') or 3)))), 'after': after, 'place': where(r)})
    crew = []
    for r in prows:
        crew.append({'name': r['name'], 'skills': words(r.get('skills')), 'start': hours(r.get('start'), 9.0),
                     'end': hours(r.get('end'), 17.0), 'home': where(r)})
    loop = _circle(jobs)
    if loop:
        raise SystemExit('these jobs wait on each other in a circle, so none can start: %s' % ' -> '.join(names[j] for j in loop))
    travel = None
    if places:
        la, lo = np.radians(np.array(lat)), np.radians(np.array(lon))
        d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2))
        travel = d * 1.3 / kmh
    return World(jobs, crew, travel)


def _circle(jobs):
    state = {}

    def visit(j, path):
        state[j] = 1
        for d in jobs[j]['after']:
            if state.get(d) == 1:
                return path[path.index(d):] + [d] if d in path else [j, d, j]
            if not state.get(d):
                got = visit(d, path + [d])
                if got:
                    return got
        state[j] = 2
        return None
    for j in range(len(jobs)):
        if not state.get(j):
            got = visit(j, [j])
            if got:
                return got
    return None


def plan_jobs(world, model, eng):
    """Orion's plan and the plain rule's, both repaired and checked: the better one, the rule's, and who planned."""
    from orion.crew import Rule, plan, repair, value
    plain = repair(world, plan([world], Rule(), eng)[0])
    if not model:
        return plain, plain, 'the plain rule (train Orion to do better: python3 train.py --kind crew)'
    mine = repair(world, plan([world], model, eng)[0])
    return (mine if value(world, mine) >= value(world, plain) else plain), plain, 'Orion'


def changed_day(args, world, model, eng):
    """The day as planned this morning, then changed at --at: jobs that came in (--add), jobs running over (--late).
    Prints what's started already, and returns the rest of the day to plan again."""
    import tempfile
    from orion.crew import World, replan
    new = []
    if args.add:
        rows = read(args.csv) + read(args.add)
        cols = []
        for r in rows:
            cols += [c for c in r if c not in cols]
        with tempfile.TemporaryDirectory() as t:
            both = os.path.join(t, 'jobs.csv')
            with open(both, 'w', newline='') as f:
                w = csv.DictWriter(f, cols)
                w.writeheader()
                w.writerows(rows)
            n0 = world.n
            world = read_jobs(both, args.people, args.kmh)
        new = list(range(n0, world.n))
    names = {j['name'].strip().lower(): i for i, j in enumerate(world.jobs)}
    late = {}
    for item in args.late:
        name, _, mins = item.rpartition('=')
        if name.strip().lower() not in names or not mins.strip().replace('.', '', 1).isdigit():
            raise SystemExit('--late "%s": use "JOB NAME=MINUTES", with a job from the CSV' % item)
        late[names[name.strip().lower()]] = float(mins) / 60
    # this morning's plan: the jobs that hadn't come in yet weren't known (nobody could take them)
    morning = World([dict(j, skill='(not known yet)') if i in new else j for i, j in enumerate(world.jobs)], world.crew, world.travel)
    first, _, _ = plan_jobs(morning, model, eng)
    rest, idx, started = replan(world, first, args.at, late, new)
    print('Re-planned at %s%s%s.' % (clock(args.at), '; %d new job%s' % (len(new), 's' if len(new) != 1 else '') if new else '',
                                     '; %d running over' % len(late) if late else ''))
    if started:
        print('Under way or done by then (they carry on):')
        for j, (w, a, b) in sorted(started.items(), key=lambda x: (x[1][0], x[1][1])):
            print('   %-10s %5s-%5s  %s%s' % (world.crew[w]['name'], clock(a), clock(b), world.jobs[j]['name'], '  (running over)' if j in late else ''))
    print('\nThe rest of the day:')
    return rest


def jobs(args, model, eng):
    from orion.crew import Crew, check, timeline, travelled, why_left, worth
    if args.model == 'runs/orion/best.npz':
        args.model = 'runs/orion/crew.npz'
    model = Crew.load(args.model)[0] if args.model and os.path.exists(args.model) else None
    world = read_jobs(args.csv, args.people, args.kmh)
    if getattr(args, 'at', None) is not None:
        world = changed_day(args, world, model, eng)
    elif getattr(args, 'add', None) or getattr(args, 'late', None):
        raise SystemExit('--add and --late go with --at: the time the day changed (like --at 11:30).')
    seqs, plain, by = plan_jobs(world, model, eng)
    bad = check(world, seqs)
    if bad:
        raise SystemExit('the plan failed its check (this is a bug; please report it): ' + bad)
    when, _ = timeline(world, seqs)
    done = [j for s in seqs for j in s]
    wide = min(40, max(len(j['name']) for j in world.jobs))
    print('%d people, %d jobs (worth %g points: priority 1 is 1 point, 5 is 16). Planned by %s.\n'
          % (world.m, world.n, world.total, by))
    for w, seq in enumerate(seqs):
        c = world.crew[w]
        print('%s (%s), %s-%s:' % (c['name'], ', '.join(sorted(c['skills'])) or 'no special skills', clock(c['start']), clock(c['end'])))
        if not seq:
            print('   nothing to do that fits')
            continue
        prev = world.begin[w]
        for j in seq:
            _, s, e = when[j]
            go = world.go(prev, world.place[j])
            note = []
            if world.skill[j]:
                note.append(world.skill[j])
            if go > 1 / 60:
                note.append('%d min to get there' % round(go * 60))
            if world.early[j] > 0 and world.late[j] < 48:
                note.append('window %s-%s' % (clock(world.early[j]), clock(world.late[j])))
            elif world.early[j] > 0:
                note.append('not before %s' % clock(world.early[j]))
            elif world.late[j] < 48:
                note.append('done by %s' % clock(world.late[j]))
            print('   %5s-%5s  %-*s %s' % (clock(s), clock(e), wide, world.jobs[j]['name'][:wide], '  (%s)' % '; '.join(note) if note else ''))
            if world.place[j] >= 0:
                prev = world.place[j]
        print('   back %s' % clock(when[('back', w)]))
    left = why_left(world, seqs)
    if left:
        print('\nLeft out (move them to another day, or get someone who can):')
        for j, why in sorted(left.items(), key=lambda x: -world.pri[x[0]]):
            print('   %-*s priority %d: %s' % (wide, world.jobs[j]['name'][:wide], world.pri[j], why))
    got = float(worth(world.pri[done]).sum()) if done else 0.0
    print('\nDone: %d of %d jobs, %.0f%% of their worth; %.1f hours of travel (the plain rule, also repaired: %d jobs, %.1f hours).'
          % (len(done), world.n, 100 * got / world.total, travelled(world, seqs), sum(len(s) for s in plain), travelled(world, plain)))
    print('checked: only jobs people have the skill for, every job inside its window and after the jobs it waits on, '
          'everyone back before their day ends')
    if args.out:
        with open(args.out, 'w', newline='') as f:
            w_ = csv.writer(f)
            w_.writerow(['person', 'start', 'end', 'job', 'skill', 'priority'])
            for w, seq in enumerate(seqs):
                for j in seq:
                    w_.writerow([world.crew[w]['name'], clock(when[j][1]), clock(when[j][2]), world.jobs[j]['name'], world.skill[j], world.pri[j]])
            for j in left:
                w_.writerow(['(left out)', '', '', world.jobs[j]['name'], world.skill[j], world.pri[j]])
        print('saved %s' % args.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='job', required=True)
    d = hyperion_engine.add_args(sub.add_parser('deliveries', help='a day of deliveries, several vans, delivery windows'))
    d.add_argument('csv')
    d.add_argument('--vans', type=int, default=2)
    d.add_argument('--van-holds', type=int, default=None, help='boxes a van holds (default: no limit)')
    d.add_argument('--start', type=lambda t: hours(t, 9), default=9.0, help='when the vans leave, e.g. 8:30')
    d.add_argument('--end', type=lambda t: hours(t, 17), default=17.0, help='when they must be back')
    d.add_argument('--kmh', type=float, default=30.0, help='average speed, km/h')
    d.add_argument('--minutes', type=float, default=5.0, help='minutes at each stop, if the CSV doesn\'t say')
    p = hyperion_engine.add_args(sub.add_parser('pick', help='picking a warehouse order with a cart'))
    p.add_argument('csv')
    p.add_argument('--cart', type=int, default=20, help='items the cart holds')
    p.add_argument('--aisle-gap', type=float, default=3.0, help='metres between aisles')
    p.add_argument('--aisle-length', type=float, default=30.0, help='metres from the front to the back')
    fd = hyperion_engine.add_args(sub.add_parser('fooddrive', help='a food drive: fair shares, a volunteer rota, deliveries'))
    fd.add_argument('folder')
    fd.add_argument('--deliver-shift', help='which shift drives the deliveries (default: the one called "...deliver...")')
    fd.add_argument('--kmh', type=float, default=30.0)
    fd.add_argument('--minutes', type=float, default=5.0, help='minutes at each door')
    jb = hyperion_engine.add_args(sub.add_parser('jobs', help='a crew\'s day: who does which job, and when'))
    jb.add_argument('csv', help='the jobs')
    jb.add_argument('people', help='the people (or machines) who do them')
    jb.add_argument('--kmh', type=float, default=30.0, help='average speed between places, km/h')
    jb.add_argument('--at', type=lambda t: hours(t, 12), help='re-plan the rest of the day from this time (like 11:30)')
    jb.add_argument('--add', help='jobs that came in during the day (a CSV like the jobs), with --at')
    jb.add_argument('--late', action='append', default=[], metavar='"JOB=MINUTES"', help='a job running over, with --at')
    for q in (d, p, fd, jb):
        q.add_argument('--model', default='runs/orion/best.npz')
        q.add_argument('--out', help='save the routes as a CSV')
    args = ap.parse_args(argv)
    eng = hyperion_engine.from_args(args)
    model = load_model(args.model) if args.job != 'jobs' else None
    {'deliveries': deliveries, 'pick': pick, 'fooddrive': fooddrive, 'jobs': jobs}[args.job](args, model, eng)
    eng.close()


if __name__ == '__main__':
    main()
