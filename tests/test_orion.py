"""Orion: routes are always allowed (never late, never overloaded), repairing never makes them worse, the
dispatcher learns, and the food drive's shares and rota are fair and exact."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from orion.es import ES, gain, ranks  # noqa: E402
from orion.policy import FEATURES, Dispatcher, drive, features  # noqa: E402
from orion.fair import boxes, check_share, check_staff, needs, share, staff  # noqa: E402
from orion.routes import KINDS, Map, cost, from_places, from_shelves, maps, nearest, repair, two_opt  # noqa: E402
import plan  # noqa: E402

HOST = os.environ.get('HYPERION_HOST') or os.path.join(os.path.dirname(__file__), '..', '..', 'hyperion-hardware', 'host')


class Routes(unittest.TestCase):
    def test_the_ordinary_ways_are_allowed_and_repairing_helps(self):
        for m in maps(24, 15, 'all', seed=1):
            r = nearest(m)
            self.assertIsNone(m.check(r, allow_missing=True))
            for better in (two_opt(m, r), repair(m, r)):
                self.assertIsNone(m.check(better, allow_missing=True))
                self.assertLessEqual(cost(m, better), cost(m, r) + 1e-9)
                self.assertLessEqual(len(m.missing(better)), len(m.missing(r)))
            if m.kind != 'deliveries':
                self.assertEqual(m.missing(r), [])

    def test_repair_fixes_a_broken_plan(self):
        m = Map(12, 'deliveries', seed=4)
        fixed = repair(m, [0, 3, 3, 1, 0, 99 % 13, 0])
        self.assertIsNone(m.check(fixed, allow_missing=True))

    def test_deliveries_are_never_late(self):
        for m in maps(20, 20, 'deliveries', seed=5):
            self.assertGreaterEqual(m.vans, 2)
            r = repair(m, nearest(m))
            for v, trip, times, back in m.schedule(r):
                for s, t in zip(trip[1:-1], times):
                    self.assertLessEqual(t, m.close[s] + 1e-9)
                    self.assertGreaterEqual(t, m.open[s] - 1e-9)
                self.assertLessEqual(back, m.shift + 1e-9)
        m = maps(1, 6, 'deliveries', seed=6)[0]
        m.close[3] = m.open[3] = 0.0001                          # a stop no van can get to in time
        self.assertIn(3, m.missing(nearest(m)))
        self.assertIn('after it closes', m.check([0, 3, 0] + [s for s in range(1, 7) if s != 3] + [0]))

    def test_the_warehouse_walks_along_aisles(self):
        m = from_shelves(['desk', 'a', 'b', 'c'], [0, 1, 1, 2], [0, 10, 20, 10], [0, 1, 1, 1], cart=10, aisle_gap=3, aisle_length=30)
        self.assertAlmostEqual(m.dist[1, 2], 10)                 # the same aisle: straight along it
        self.assertAlmostEqual(m.dist[1, 3], 3 + 20)             # next aisle: round the front (10 + 10), across 3
        self.assertAlmostEqual(m.dist[0, 1], 3 + 10)
        self.assertIsNone(m.check(repair(m, nearest(m))))

    def test_real_places(self):
        m = from_places(['depot', 'a', 'b'], [40.0, 40.0, 40.1], [-74.0, -73.9, -74.0], demand=[0, 2, 3], vans=1, capacity=4)
        self.assertAlmostEqual(m.dist[0, 2], 11.12 * 1.3, delta=0.1)      # 0.1 degrees of latitude is ~11.1 km
        r = nearest(m)
        self.assertEqual(len(m.trips(r)), 2)                     # 2 + 3 boxes don't fit in a van of 4

    def test_check_catches_bad_routes(self):
        m = Map(5, 'cvrp', seed=2)
        self.assertIn('every stop', m.check([0, 1, 2, 3, 0]))
        self.assertIn('depot', m.check([1, 2, 3, 4, 5, 0]))
        m.capacity = 1
        self.assertIn('carry', m.check([0, 1, 2, 3, 4, 5, 0]))

    def test_a_square(self):
        m = Map(3, 'tsp')
        m.xy = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
        m.dist = np.sqrt(((m.xy[:, None] - m.xy[None]) ** 2).sum(-1))
        self.assertAlmostEqual(m.length(two_opt(m, [0, 1, 2, 3, 0])), 4.0)   # the crossed one, untangled


class Dispatching(unittest.TestCase):
    def test_its_routes_are_always_allowed(self):
        eng = he.Engine('numpy')
        ms = maps(16, 18, 'all', seed=3)
        for seed in range(3):
            for m, r in zip(ms, drive(Dispatcher(seed=seed), eng, ms)):
                self.assertIsNone(m.check(r, allow_missing=True), (m.kind, r))

    def test_features(self):
        from orion.routes import Van
        m = Map(10, 'deliveries', seed=4)
        van = Van(m)
        van.go(3)
        cands, arrive = van.choices()
        f = features(m, van, cands, arrive)
        self.assertEqual(f.shape, (len(cands), FEATURES))
        self.assertEqual(f[:, 8].tolist(), [0] * (len(cands) - 1) + [1])  # which one is the depot
        self.assertEqual(f[:, -1].tolist(), [1] * len(cands))
        self.assertTrue((f[:, 14] == 1).all())                               # a map with times

    def test_a_new_dispatcher_drives_like_nearest_stop(self):
        d = Dispatcher(seed=5)
        d.w2[:d.hidden] = 0                                       # only the "nearer is better" part
        for kind in ('tsp', 'cvrp', 'warehouse'):
            ms = maps(6, 15, kind, seed=6)
            for m, r in zip(ms, drive(d, he.Engine('float'), ms)):
                self.assertEqual(r, nearest(m))

    def test_it_learns_with_only_forward_passes(self):
        eng = he.Engine('numpy')
        held = maps(24, 20, 'all', seed=99)
        d = Dispatcher(seed=0)
        before = gain(held, drive(d, eng, held))
        es = ES(d, pairs=6, sigma=0.05, lr=0.03, seed=0)
        for g in range(10):
            es.generation(eng, count=12, n=20, kind='all', seed=g)
        self.assertGreater(gain(held, drive(d, eng, held)), before + 0.02)
        self.assertEqual(ranks([1, 1, 2]).tolist(), [-0.25, -0.25, 0.5])

    @unittest.skipUnless(os.path.exists(os.path.join(HOST, 'hyperion_board.py')), 'hyperion-hardware is not next to this folder')
    def test_the_pretend_board_drives_the_same(self):
        ms = maps(4, 8, 'all', seed=7)
        d = Dispatcher(seed=8)
        self.assertEqual(drive(d, he.Engine('fake', host=HOST), ms), drive(d, he.Engine('numpy'), ms))

    def test_saves_and_loads(self):
        d = Dispatcher(seed=9)
        with tempfile.TemporaryDirectory() as t:
            d.save(os.path.join(t, 'd.npz'), {'generation': 4})
            d2, extra = Dispatcher.load(os.path.join(t, 'd.npz'))
        self.assertEqual(extra, {'generation': 4})
        self.assertTrue(np.array_equal(d.flat(), d2.flat()))


class FoodDrive(unittest.TestCase):
    def test_shares_are_fair_and_exact(self):
        r = np.random.default_rng(0)
        for _ in range(300):
            need = {'h%d' % i: {it: int(r.integers(0, 9)) for it in 'abc' if r.random() < 0.8} for i in range(int(r.integers(1, 10)))}
            supply = {it: int(r.integers(0, 50)) for it in 'abc'}
            given = share(supply, need)
            self.assertIsNone(check_share(supply, need, given))

    def test_what_they_avoid_they_never_get(self):
        homes = [{'name': 'a', 'people': 3, 'avoid': {'peanuts'}}, {'name': 'b', 'people': 1, 'avoid': set()}]
        items = [{'item': 'pb', 'per_person': 1, 'contains': {'peanuts'}}, {'item': 'rice', 'per_person': 1, 'contains': set()}]
        need = needs(homes, items)
        self.assertEqual(need, {'a': {'rice': 3}, 'b': {'pb': 1, 'rice': 1}})
        given = share({'pb': 5, 'rice': 2}, need)
        self.assertEqual(given['a'], {'rice': 1})                 # 2 rice for needs of 3 and 1: 1 each (half and all)
        self.assertNotIn('pb', given['a'])
        self.assertEqual(boxes({'a': {'x': 41}}, holds=20), {'a': 3})

    def test_the_rota(self):
        seats = {'am': 2, 'pm': 2, 'sun': 1}
        people = {'ana': (['am', 'pm'], 2), 'ben': (['am'], 1), 'cy': (['pm', 'sun'], 2), 'di': (['sun', 'pm'], 1)}
        who = staff(seats, people)
        self.assertIsNone(check_staff(seats, people, who))
        self.assertEqual(sum(len(v) for v in who.values()), 5)    # every seat filled
        busy = {}
        for v in who.values():
            for p in v:
                busy[p] = busy.get(p, 0) + 1
        self.assertEqual(sorted(busy.values()), [1, 1, 1, 2])     # only one person does two

    def test_the_example_plans(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as t:
            import shutil
            shutil.copytree(os.path.join(here, 'examples', 'fooddrive'), os.path.join(t, 'fd'))
            plan.main(['fooddrive', os.path.join(t, 'fd'), '--model', 'none'])
            self.assertTrue(os.path.exists(os.path.join(t, 'fd', 'plan', 'routes.csv')))
            plan.main(['deliveries', os.path.join(here, 'examples', 'deliveries', 'stops.csv'), '--vans', '3', '--van-holds', '40', '--model', 'none', '--out', os.path.join(t, 'r.csv')])
            plan.main(['pick', os.path.join(here, 'examples', 'warehouse', 'order.csv'), '--model', 'none'])


if __name__ == '__main__':
    unittest.main()
