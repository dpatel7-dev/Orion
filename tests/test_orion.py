"""Orion: routes are always allowed, untangling never makes them longer, and the dispatcher learns."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from orion.es import ES, gain, ranks  # noqa: E402
from orion.policy import FEATURES, Dispatcher, drive, features  # noqa: E402
from orion.routes import Map, maps, nearest, two_opt  # noqa: E402

HOST = os.environ.get('HYPERION_HOST') or os.path.join(os.path.dirname(__file__), '..', '..', 'hyperion-hardware', 'host')


class Routes(unittest.TestCase):
    def test_the_ordinary_ways_are_allowed_and_untangling_helps(self):
        for m in maps(20, 15, 'both', seed=1):
            r = nearest(m)
            self.assertIsNone(m.check(r))
            u = two_opt(m, r)
            self.assertIsNone(m.check(u))
            self.assertLessEqual(m.length(u), m.length(r) + 1e-9)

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
        ms = maps(12, 18, 'both', seed=3)
        for seed in range(3):
            for m, r in zip(ms, drive(Dispatcher(seed=seed), eng, ms)):
                self.assertIsNone(m.check(r), (m.kind, r))

    def test_features(self):
        m = Map(10, 'cvrp', seed=4)
        f = features(m, 3, set(range(1, 11)) - {3}, 5, [1, 2, 4, 0])
        self.assertEqual(f.shape, (4, FEATURES))
        self.assertEqual(f[:, 8].tolist(), [0, 0, 0, 1])          # which one is the depot
        self.assertEqual(f[:, -1].tolist(), [1, 1, 1, 1])

    def test_a_new_dispatcher_drives_like_nearest_stop(self):
        d = Dispatcher(seed=5)
        d.w2[:d.hidden] = 0                                       # only the "nearer is better" part
        ms = maps(6, 15, 'tsp', seed=6)
        for m, r in zip(ms, drive(d, he.Engine('float'), ms)):
            self.assertEqual(r, nearest(m))

    def test_it_learns_with_only_forward_passes(self):
        eng = he.Engine('numpy')
        held = maps(24, 20, 'both', seed=99)
        d = Dispatcher(seed=0)
        before = gain(held, drive(d, eng, held))
        es = ES(d, pairs=6, sigma=0.05, lr=0.03, seed=0)
        for g in range(10):
            es.generation(eng, count=12, n=20, kind='both', seed=g)
        self.assertGreater(gain(held, drive(d, eng, held)), before + 0.02)
        self.assertEqual(ranks([1, 1, 2]).tolist(), [-0.25, -0.25, 0.5])

    @unittest.skipUnless(os.path.exists(os.path.join(HOST, 'hyperion_board.py')), 'hyperion-hardware is not next to this folder')
    def test_the_pretend_board_drives_the_same(self):
        ms = maps(2, 8, 'both', seed=7)
        d = Dispatcher(seed=8)
        self.assertEqual(drive(d, he.Engine('fake', host=HOST), ms), drive(d, he.Engine('numpy'), ms))

    def test_saves_and_loads(self):
        d = Dispatcher(seed=9)
        with tempfile.TemporaryDirectory() as t:
            d.save(os.path.join(t, 'd.npz'), {'generation': 4})
            d2, extra = Dispatcher.load(os.path.join(t, 'd.npz'))
        self.assertEqual(extra, {'generation': 4})
        self.assertTrue(np.array_equal(d.flat(), d2.flat()))


if __name__ == '__main__':
    unittest.main()
