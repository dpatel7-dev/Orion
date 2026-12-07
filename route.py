"""See how Orion drives: its routes against the nearest-stop rule, on their own and repaired.

    python3 route.py                          # 100 new maps of each kind: how long everyone's routes are
    python3 route.py --stops 50               # bigger maps than it learned on
    python3 route.py --draw route.svg         # a picture of one map, Orion's route on it (open it in a browser)

"Repaired" is what plan.py does to every plan: untangle each trip, move single stops to where they cost
least, and fit in any stop that was left out; checked after every change.
"""
import argparse
import os

import numpy as np

import hyperion_engine
from orion.policy import Dispatcher, drive
from orion.routes import KINDS, cost, maps, nearest, repair

COLOURS = ('#7b8cff', '#5fe3c0', '#f5c431', '#ff7aa8', '#e2a35c', '#6fc3ff', '#b48cff', '#8fd16a')


def draw(m, route, path):
    W = 560

    def pt(i):
        return '%.1f,%.1f' % (30 + m.xy[i, 0] * (W - 60), 30 + (1 - m.xy[i, 1]) * (W - 60))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" style="background:#0b0d18">' % (W, W)]
    trip, t = [], 0
    for s in route:
        trip.append(s)
        if s == 0 and len(trip) > 1:
            out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2.5"/>' % (' '.join(pt(i) for i in trip), COLOURS[t % len(COLOURS)]))
            trip, t = [0], t + 1
    for i in range(1, m.n + 1):
        out.append('<circle cx="%s" cy="%s" r="%d" fill="#eef1ff"/>' % (*pt(i).split(','), 3 + int(m.demand[i] * 0.6)))
    x, y = pt(0).split(',')
    out.append('<rect x="%.1f" y="%.1f" width="16" height="16" fill="#0b0d18" stroke="#ffffff" stroke-width="3"/>' % (float(x) - 8, float(y) - 8))
    out.append('</svg>')
    open(path, 'w').write('\n'.join(out))


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--model', default='runs/orion/best.npz')
    ap.add_argument('--maps', type=int, default=100)
    ap.add_argument('--stops', type=int, default=20)
    ap.add_argument('--draw', metavar='SVG')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args(argv)
    if not os.path.exists(args.model):
        raise SystemExit('There\'s no %s yet. Train Orion first: python3 train.py' % args.model)
    d, extra = Dispatcher.load(args.model)
    eng = hyperion_engine.from_args(args)
    print('Orion from generation %s (trained on %s, %s stops, %s)' % (extra.get('generation', '?'), extra.get('backend', '?'), extra.get('stops', '?'), extra.get('kind', '?')))
    what = {'tsp': 'visit them all (tsp)', 'cvrp': 'vans that fill up (cvrp)',
            'deliveries': 'deliveries: several vans, delivery windows', 'warehouse': 'picking in a warehouse'}
    for kind in KINDS:
        ms = maps(args.maps, args.stops, kind, args.seed)
        mine = drive(d, eng, ms)
        bad = [m.check(r, allow_missing=True) for m, r in zip(ms, mine) if m.check(r, allow_missing=True)]
        if bad:
            raise SystemExit('a route that isn\'t allowed: %s' % bad[0])
        plain = [nearest(m) for m in ms]
        rows = {'nearest stop': [cost(m, r) for m, r in zip(ms, plain)],
                'nearest stop, repaired': [cost(m, repair(m, r)) for m, r in zip(ms, plain)],
                'Orion': [cost(m, r) for m, r in zip(ms, mine)],
                'Orion, repaired': [cost(m, repair(m, r)) for m, r in zip(ms, mine)]}
        left = sum(len(m.missing(r)) for m, r in zip(ms, mine))
        base = np.mean(rows['nearest stop'])
        print('%s, %d maps of %d stops%s:' % (what[kind], args.maps, args.stops, (' (Orion left out %d stops no van could reach in time)' % left) if left else ''))
        for name, lengths in rows.items():
            print('   %-26s %6.3f   %+5.1f%%' % (name, np.mean(lengths), 100 * (base / np.mean(lengths) - 1)))
    if args.draw:
        m = maps(1, args.stops, 'deliveries', args.seed)[0]
        draw(m, drive(d, eng, [m])[0], args.draw)
        print('drew one map: %s' % args.draw)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
