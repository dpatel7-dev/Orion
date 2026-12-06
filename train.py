"""Train Orion's dispatcher, with every one of its multiplies on Hyperion.

    python3 train.py                                   # Hyperion's maths on this computer (numpy): the quick way
    python3 train.py --kind cvrp --stops 30            # only vans with a capacity, 30 stops a map
    python3 train.py --backend fake --generations 2    # a couple of generations through the pretend board
    python3 train.py --backend board --resume          # carry on, on the real Arty

It saves to runs/orion/ (last.npz, and best.npz whenever its routes get shorter), and prints how it's going:
how much shorter its routes are than the nearest-stop rule's (+8% means 8% shorter).
"""
import argparse
import os
import time

import numpy as np

import hyperion_engine
from orion.es import ES, gain
from orion.policy import Dispatcher, drive
from orion.routes import maps


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--generations', type=int, default=300)
    ap.add_argument('--pairs', type=int, default=12, help='dispatchers in each generation, in pairs')
    ap.add_argument('--maps', type=int, default=24, help='maps each dispatcher drives, each generation')
    ap.add_argument('--stops', type=int, default=20)
    ap.add_argument('--kind', choices=('tsp', 'cvrp', 'both'), default='both')
    ap.add_argument('--sigma', type=float, default=0.05)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--every', type=int, default=10, help='check and save every this many generations')
    ap.add_argument('--out', default='runs/orion')
    ap.add_argument('--resume', action='store_true', help='carry on from OUT/last.npz')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    eng = hyperion_engine.from_args(args, seed=args.seed)
    last = os.path.join(args.out, 'last.npz')
    d, start, best = Dispatcher(seed=args.seed), 0, -1.0
    es = ES(d, args.pairs, args.sigma, args.lr, seed=args.seed)
    if args.resume and os.path.exists(last):
        d, extra = Dispatcher.load(last)
        es = ES(d, args.pairs, args.sigma, args.lr, seed=args.seed + extra.get('generation', 0))
        if os.path.exists(last + '.es.npz'):
            es.load_state(np.load(last + '.es.npz'))
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
        print('carrying on from generation %d' % start)
    held = maps(64, args.stops, args.kind, seed=10 ** 6)       # the same maps every check, never trained on
    print('Orion: a dispatcher with %d weights, %d dispatchers a generation, %d maps of %d stops (%s); on %s'
          % (d.flat().size, 2 * args.pairs, args.maps, args.stops, args.kind, args.backend))
    t0, seen = time.time(), []
    for g in range(start, args.generations):
        seen.append(es.generation(eng, args.maps, args.stops, args.kind, seed=args.seed * 100003 + g))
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
