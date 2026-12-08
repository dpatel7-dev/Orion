"""A company's day: hundreds of jobs and dozens of people. Fitting in what was left out re-times only the people a
change touches, and must give exactly the plan that re-timing everyone gives."""
import time
import unittest

import hyperion_engine
from orion.crew import Crew, Rule, check, made_up, plan, repair, timeline, travelled


def slow_repair(world, seqs, rounds=2):
    """The plain way: every try re-times everyone."""
    seqs = [list(s) for s in seqs]
    for _ in range(rounds):
        done = {j for s in seqs for j in s}
        left = sorted(set(range(world.n)) - done, key=lambda j: (-world.pri[j], j))
        changed = False
        for j in left:
            if any(d not in done for d in world.after[j]):
                continue
            best = None
            for w in range(world.m):
                if not world.can[w, j]:
                    continue
                for k in range(len(seqs[w]) + 1):
                    trial = [list(s) for s in seqs]
                    trial[w].insert(k, j)
                    when, bad = timeline(world, trial)
                    if bad:
                        continue
                    key = (travelled(world, trial) + 0.01 * when[('back', w)], w, k)
                    if best is None or key < best[0]:
                        best = (key, trial)
            if best:
                seqs = best[1]
                done.add(j)
                changed = True
        if not changed:
            break
    now = travelled(world, seqs)
    better = True
    while better:
        better = False
        for w in range(world.m):
            for a in range(len(seqs[w])):
                for b in range(len(seqs[w])):
                    if a == b:
                        continue
                    trial = [list(s) for s in seqs]
                    trial[w].insert(b, trial[w].pop(a))
                    t = travelled(world, trial)
                    if t < now - 1e-9 and not check(world, trial):
                        seqs, now, better = trial, t, True
    return seqs


class BigDays(unittest.TestCase):
    def setUp(self):
        self.eng = hyperion_engine.Engine('numpy')

    def test_same_plan_as_retiming_everyone(self):
        for seed in range(40):
            people, jobs = (None, None) if seed < 25 else (5 + seed % 8, 30 + 2 * seed)
            day = made_up(seed, people, jobs)
            for who in (Rule(), Crew(hidden=8, seed=seed)):
                start = plan([day], who, self.eng)[0]
                self.assertEqual(repair(day, start), slow_repair(day, start), 'day %d' % seed)

    def test_a_company_day(self):
        day = made_up(3, 100, 700)
        t = time.time()
        seqs = repair(day, plan([day], Rule(), self.eng)[0])
        self.assertIsNone(check(day, seqs))
        self.assertLess(time.time() - t, 60)                     # (it took about 100 s re-timing everyone)
        self.assertGreater(sum(len(s) for s in seqs), 500)


if __name__ == '__main__':
    unittest.main()
