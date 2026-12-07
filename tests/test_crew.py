import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import hyperion_engine                                                         # noqa: E402
import plan as planner                                                         # noqa: E402
import train                                                                   # noqa: E402
from orion.crew import Crew, Rule, World, check, made_up, plan, repair, timeline, value, why_left, worth  # noqa: E402

EX = os.path.join(HERE, 'examples')


def small():
    """Two people, four jobs: B waits on A, C needs a skill only Zed has, D has a narrow window."""
    jobs = [{'name': 'A', 'hours': 1.0}, {'name': 'B', 'hours': 1.0, 'after': [0]},
            {'name': 'C', 'hours': 2.0, 'skill': 'weld'}, {'name': 'D', 'hours': 0.5, 'early': 12, 'late': 13}]
    crew = [{'name': 'Yan', 'skills': set(), 'start': 9, 'end': 17}, {'name': 'Zed', 'skills': {'weld'}, 'start': 9, 'end': 12}]
    return World(jobs, crew)


def say(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        planner.main(list(argv))
    return out.getvalue()


class TestRules(unittest.TestCase):
    def test_every_rule_is_checked(self):
        w = small()
        self.assertIsNone(check(w, [[0, 1, 3], [2]]))
        self.assertIn('needs weld', check(w, [[0, 1, 2], []]))
        self.assertIn('waits on', check(w, [[1], [2]]))                    # B, with nobody doing A
        w.jobs[3].update(early=9, late=9.5)
        self.assertIn('outside its window', check(World(w.jobs, w.crew), [[0, 3], [2]]))   # D after A: too late
        self.assertIn('back before', check(w, [[0, 1], [2, 3]]))          # Zed's day ends at 12
        self.assertIn('twice', check(w, [[0, 0], []]))

    def test_after_waits_for_someone_elses_job(self):
        w = small()
        when, bad = timeline(w, [[1], [0]])
        self.assertIsNone(bad)
        self.assertEqual(when[1][1], when[0][2])                         # B starts when A (Zed's) is done

    def test_worth_doubles_with_priority(self):
        self.assertEqual(list(worth([1, 2, 5])), [1, 2, 16])


class TestPlanning(unittest.TestCase):
    def test_plans_keep_every_rule_and_repair_only_adds(self):
        eng = hyperion_engine.Engine('numpy')
        days = [made_up(s) for s in range(30)]
        for who in (Rule(), Crew(seed=1)):
            for w, s in zip(days, plan(days, who, eng)):
                self.assertIsNone(check(w, s))
                r = repair(w, s)
                self.assertIsNone(check(w, r))
                got = lambda q: worth(w.pri[[j for x in q for j in x]]).sum() if any(q) else 0   # noqa: E731
                self.assertGreaterEqual(got(r), got(s))

    def test_why_left_out(self):
        w = small()
        w.crew[1]['skills'] = set()
        w = World(w.jobs, w.crew)
        seqs = repair(w, plan([w], Rule(), hyperion_engine.Engine('numpy'))[0])
        self.assertEqual(why_left(w, seqs), {2: 'nobody here can do weld'})

    def test_value_counts_worth_travel_and_evenness(self):
        w = small()
        self.assertGreater(value(w, [[0, 1, 3], [2]]), value(w, [[0, 1], [2]]))


class TestCommand(unittest.TestCase):
    def test_the_repair_firm(self):
        t = tempfile.mkdtemp()
        try:
            out = say('jobs', os.path.join(EX, 'repairs', 'jobs.csv'), os.path.join(EX, 'repairs', 'people.csv'),
                      '--out', os.path.join(t, 'plan.csv'), '--model', os.path.join(t, 'none.npz'))
            self.assertIn('Gas boiler service at 5 Holly Rd', out.split('Left out')[1])
            self.assertIn('nobody here can do gas', out)
            self.assertIn('checked:', out)
            with open(os.path.join(t, 'plan.csv')) as f:
                rows = f.read().splitlines()
            self.assertEqual(len(rows), 17)                               # a header, and all 16 jobs
        finally:
            shutil.rmtree(t)

    def test_the_event_does_things_in_order(self):
        out = say('jobs', os.path.join(EX, 'event', 'jobs.csv'), os.path.join(EX, 'event', 'people.csv'))
        self.assertIn('Done: 12 of 12 jobs', out)

    def test_mistakes_in_the_csv(self):
        t = tempfile.mkdtemp()
        try:
            people = os.path.join(t, 'p.csv')
            with open(people, 'w') as f:
                f.write('name,skills\nA,\n')
            for body, said in (('job,minutes,after\nX,10,Y\n', 'no job called that'),
                               ('job,minutes,after\nX,10,Y\nY,10,X\n', 'in a circle')):
                jobs = os.path.join(t, 'j.csv')
                with open(jobs, 'w') as f:
                    f.write(body)
                with self.assertRaises(SystemExit) as e:
                    say('jobs', jobs, people)
                self.assertIn(said, str(e.exception))
        finally:
            shutil.rmtree(t)

    def test_training_and_using_a_crew_dispatcher(self):
        t = tempfile.mkdtemp()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                train.main(['--kind', 'crew', '--generations', '2', '--maps', '2', '--pairs', '2', '--every', '1', '--out', t])
            c, extra = Crew.load(os.path.join(t, 'crew.npz'))
            self.assertEqual(extra['kind'], 'crew')
            out = say('jobs', os.path.join(EX, 'event', 'jobs.csv'), os.path.join(EX, 'event', 'people.csv'),
                      '--model', os.path.join(t, 'crew.npz'))
            self.assertIn('checked:', out)
            with self.assertRaises(SystemExit):                          # it isn't a delivery dispatcher
                say('deliveries', os.path.join(EX, 'deliveries', 'stops.csv'), '--model', os.path.join(t, 'crew.npz'))
        finally:
            shutil.rmtree(t)


if __name__ == '__main__':
    unittest.main()
