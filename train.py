"""Train Orion's dispatcher, with every one of its multiplies on Hyperion.

    python3 train.py                                   # Hyperion's maths on this computer (numpy): the quick way
    python3 train.py --kind deliveries --stops 30      # only one kind of job, 30 stops a map
    python3 train.py --backend fake --generations 2    # a couple of generations through the pretend board
    python3 train.py --backend board --resume          # carry on, on the real Arty
    python3 train.py --backend board --resume --places examples/deliveries/stops.csv --vans 3 --van-holds 40
                                                       # specialise: learn on your own places (on the Arty)

The kinds of job (--kind): tsp (visit them all), cvrp (vans that fill up), deliveries (several vans, delivery
windows, minutes at each stop), warehouse (picking with a cart, walking along aisles), or all (the default:
a mix of every kind, so one dispatcher does them all). With --places, every map is your own depot and a
random handful of your own stops (with their own windows and loads), so it gets good at your town.

It saves to runs/orion/ (last.npz, and best.npz whenever its routes get shorter), and prints how it's going:
how much shorter its routes are than the nearest-stop rule's (+8% means 8% shorter; a stop left out counts
as a long detour).
"""
import argparse
import os
import time

import numpy as np

import hyperion_engine
from orion.es import ES, gain
from orion.policy import Dispatcher, drive
from orion.routes import KINDS, maps


def your_places(args):
    """Maps made of your own places: your depot and a random handful of your stops each time."""
    import plan
    from orion.routes import from_places
    rows = plan.read(args.places)
    start, end = plan.hours(args.start, 9), plan.hours(args.end, 17)
    full = from_places([r['name'] for r in rows], [float(r['lat']) for r in rows], [float(r['lon']) for r in rows],
                       demand=[int(float(r.get('boxes') or 0)) for r in rows],
                       open_h=[plan.hours(r.get('from'), start) for r in rows], close_h=[plan.hours(r.get('to'), end) for r in rows],
                       service_h=[float(r.get('minutes') or 5) / 60 for r in rows],
                       vans=args.vans, capacity=args.van_holds, speed_kmh=args.kmh, start=start, end=end)
    k = min(args.stops, full.n)

    def source(count, seed):
        r = np.random.default_rng(seed)
        return [full.sub(np.sort(r.choice(np.arange(1, full.n + 1), size=int(r.integers(max(2, k // 2), k + 1)), replace=False)))
                for _ in range(count)]
    return source


def train_crew(args, eng):
    """Crews: whoever is free picks their next job. Made-up days (a crew of 2-6, 10-35 jobs, skills, windows,
    priorities, jobs that wait on others); the score is the share of the jobs' worth that gets done, less a
    little for travel and uneven days, against the plain rule "most important, most urgent, nearest first"."""
    from orion.crew import Crew, Rule, made_up, plan, value
    last, best_path = os.path.join(args.out, 'crew-last.npz'), os.path.join(args.out, 'crew.npz')
    c, start, best = Crew(seed=args.seed), 0, -1.0
    es = ES(c, args.pairs, args.sigma, args.lr, seed=args.seed)
    src = next((p for p in (last, best_path) if os.path.exists(p)), None) if args.resume else None
    if src:                                         # (crew.npz may come from hyperion-model-training)
        c, extra = Crew.load(src)
        es = ES(c, args.pairs, args.sigma, args.lr, seed=args.seed + extra.get('generation', 0))
        if os.path.exists(src + '.es.npz'):
            es.load_state(np.load(src + '.es.npz'))
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
        print('carrying on from %s (generation %d)' % (src, start))
    held = [made_up(10 ** 6 + i) for i in range(64)]
    rule = Rule()
    v_rule = float(np.mean([value(w, s) for w, s in zip(held, plan(held, rule, eng))]))
    print('Orion for crews: a dispatcher with %d weights, %d dispatchers a generation, %d made-up days each; on %s'
          % (c.flat().size, 2 * args.pairs, args.maps, args.backend))
    t0 = time.time()
    for g in range(start, args.generations):
        days = [made_up(args.seed * 100003 + g * 1000 + i) for i in range(args.maps)]
        es.step(lambda tries: [float(np.mean([value(w, s) for w, s in zip(days, plan(days, c, eng, c.weights(th)))]))
                               for th in tries])
        if (g + 1) % args.every == 0 or g + 1 == args.generations:
            mine = float(np.mean([value(w, s) for w, s in zip(held, plan(held, c, eng))]))
            print('generation %4d  Orion %.3f, the plain rule %.3f (%+.1f%%)  (%.0fs)'
                  % (g + 1, mine, v_rule, 100 * (mine / v_rule - 1), time.time() - t0), flush=True)
            extra = {'generation': g + 1, 'best': max(best, mine), 'backend': args.backend, 'kind': 'crew', 'rule': v_rule}
            c.save(last, extra)
            np.savez(last + '.es.npz', **es.state())
            if mine > best:
                best = mine
                c.save(best_path, extra)
    print(eng.report())


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--generations', type=int, default=300)
    ap.add_argument('--pairs', type=int, default=12, help='dispatchers in each generation, in pairs')
    ap.add_argument('--maps', type=int, default=24, help='maps each dispatcher drives, each generation')
    ap.add_argument('--stops', type=int, default=20)
    ap.add_argument('--kind', choices=KINDS + ('both', 'all', 'crew'), default='all',
                    help='crew: a crew and their jobs (plan.py tasks), saved as runs/orion/crew.npz')
    ap.add_argument('--places', help='a deliveries CSV (like plan.py deliveries takes): learn on your own places')
    ap.add_argument('--vans', type=int, default=2, help='with --places')
    ap.add_argument('--van-holds', type=int, default=None, help='with --places')
    ap.add_argument('--start', default='9', help='with --places: when the vans leave')
    ap.add_argument('--end', default='17', help='with --places: when they must be back')
    ap.add_argument('--kmh', type=float, default=30.0, help='with --places')
    ap.add_argument('--sigma', type=float, default=None, help='how far each try is nudged (0.05; crews 0.03)')
    ap.add_argument('--lr', type=float, default=None, help='how far it moves each generation (0.02; crews 0.004)')
    ap.add_argument('--every', type=int, default=10, help='check and save every this many generations')
    ap.add_argument('--out', default='runs/orion')
    ap.add_argument('--resume', action='store_true', help='carry on from OUT/last.npz (or OUT/orion.npz from hyperion-model-training)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    crews = args.kind == 'crew'
    args.sigma = args.sigma if args.sigma is not None else 0.03 if crews else 0.05
    args.lr = args.lr if args.lr is not None else 0.004 if crews else 0.02
    os.makedirs(args.out, exist_ok=True)
    eng = hyperion_engine.from_args(args, seed=args.seed)
    if args.kind == 'crew':
        train_crew(args, eng)
        eng.close()
        return
    last = os.path.join(args.out, 'last.npz')
    d, start, best = Dispatcher(seed=args.seed), 0, -1.0
    es = ES(d, args.pairs, args.sigma, args.lr, seed=args.seed)
    src = next((p for p in (last, os.path.join(args.out, 'orion.npz')) if os.path.exists(p)), None) if args.resume else None
    if src:
        d, extra = Dispatcher.load(src)
        es = ES(d, args.pairs, args.sigma, args.lr, seed=args.seed + extra.get('generation', 0))
        if os.path.exists(src + '.es.npz'):
            es.load_state(np.load(src + '.es.npz'))
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
        if args.places:
            best = -1.0                         # your places are a new test: the first check sets the best
        print('carrying on from %s (generation %d)' % (src, start))
    source = None
    if args.places:
        source = your_places(args)
        args.kind = 'your places'
    held = source(64, 10 ** 6) if source else maps(64, args.stops, args.kind, seed=10 ** 6)   # the same maps every check, never trained on
    print('Orion: a dispatcher with %d weights, %d dispatchers a generation, %d maps of %d stops (%s); on %s'
          % (d.flat().size, 2 * args.pairs, args.maps, args.stops, args.kind, args.backend))
    t0, seen = time.time(), []
    for g in range(start, args.generations):
        seen.append(es.generation(eng, args.maps, args.stops, args.kind, seed=args.seed * 100003 + g, source=source))
        if (g + 1) % args.every == 0 or g + 1 == args.generations:
            g_held = gain(held, drive(d, eng, held))
            print('generation %4d  crowd %+5.1f%%  dispatcher %+5.1f%% shorter than nearest-stop  (%.0fs)'
                  % (g + 1, 100 * float(np.mean(seen)), 100 * g_held, time.time() - t0), flush=True)
            seen = []
            extra = {'generation': g + 1, 'best': max(best, g_held), 'backend': args.backend, 'kind': args.kind, 'stops': args.stops}
            d.save(last, extra)
            np.savez(last + '.es.npz', **es.state())
            if g_held > best:
                best = g_held
                d.save(os.path.join(args.out, 'best.npz'), extra)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
