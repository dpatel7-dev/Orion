"""Re-planning when the day changes, and a company-sized day."""
import time
import unittest

import hyperion_engine
from orion.crew import Rule, check, made_up, plan, repair, replan, timeline


class Replan(unittest.TestCase):
    def test_the_rest_of_the_day(self):
        eng = hyperion_engine.Engine('numpy')
        for seed in range(6):
            w = made_up(700 + seed, people=4, jobs=24)
            first = repair(w, plan([w], Rule(), eng)[0])
            now = 11.5
            rest, idx, started = replan(w, first, now, late={first[0][0]: 0.5} if first[0] else None)
            self.assertEqual(sorted(idx + list(started)), list(range(w.n)))            # every job: under way, or still to plan
            for j, (_, a, b) in started.items():
                self.assertLess(a, now)
            self.assertTrue(((rest.start >= now - 1e-9) | (rest.start >= rest.end - 1e-9)).all())   # from now on (or their day is over)
            seqs = repair(rest, plan([rest], Rule(), eng)[0])
            self.assertIsNone(check(rest, seqs))
            when, _ = timeline(rest, seqs)
            for s in seqs:
                for j in s:
                    self.assertGreaterEqual(when[j][1], now - 1e-9)                    # nothing re-planned into the past

    def test_new_jobs_wait_until_they_came_in(self):
        eng = hyperion_engine.Engine('numpy')
        w = made_up(42, people=3, jobs=12)
        first = repair(w, plan([w], Rule(), eng)[0])
        late_job = 11
        first = [[j for j in s if j != late_job] for s in first]                      # this morning nobody knew of it
        rest, idx, started = replan(w, first, 10.0, new=[late_job])
        self.assertGreaterEqual(rest.early[idx.index(late_job)], 10.0)

    def test_a_company_sized_day(self):
        eng = hyperion_engine.Engine('numpy')
        w = made_up(9, people=30, jobs=250)
        t0 = time.time()
        seqs = repair(w, plan([w], Rule(), eng)[0])
        self.assertIsNone(check(w, seqs))
        self.assertGreater(sum(map(len, seqs)), 100)
        self.assertLess(time.time() - t0, 120)


if __name__ == '__main__':
    unittest.main()
