import unittest
from itertools import product
from random import Random

import check_waiting_pairs as audit
import waiting_pairs as c


class Challenger(unittest.TestCase):
    def test_identical_early_checks_and_packed_fresh_clocks(self):
        a, b = c.base.Contest(), c.Waiting()
        r = Random(7)
        for _ in range(128):
            x = [r.randrange(2) for _ in range(24)]
            self.assertEqual(a.predict(x, 2), b.predict(x, 2))
            report = r.randrange(2)
            self.assertEqual(a.feedback(report), b.feedback(report))
        self.assertFalse(hasattr(b, "last"))
        b.connect([0, 4, 10, 17])
        self.assertEqual(b.last.tolist(), [0]*6)
        self.assertEqual(b.last.itemsize, 2)
        self.assertEqual(b.clock, 0)
        self.assertEqual(b.choose(2)[1], min(i for i in b.cells if i != b.lead))
        self.assertEqual(b.last.tolist().count(1), 2)

    def test_queue_and_bound_under_changing_leaders(self):
        r = Random(23)
        for width in [4, 24]:
            b = c.Waiting()
            b.connect(list(range(width)))
            ids = list(b.cells)
            queue = audit.Queue()
            for t in range(128, 640):
                b.lead = r.choice(ids)
                expected = queue(0, t, ids, b.lead, None)
                self.assertEqual(b.choose(2), [b.lead, expected])
                self.assertLess(b.clock-min(b.last), len(ids))
            self.assertEqual(b.clock, 512)

    def test_forced_once_then_count(self):
        q = c.Replay(131, True)
        q.connect([0, 1, 2, 3])
        first, second, third = list(q.cells)[:3]
        q.cells[third].seen = 100
        q.lead = third
        for _ in range(3):
            self.assertEqual(q.choose(2), [third, first])
        q.lead = second
        self.assertEqual(q.choose(2), [second, third])
        self.assertEqual(q.choose(2), [second, first])

    def test_wait_at_event_uses_prior_checks(self):
        q = c.Replay(129, False)
        q.connect([0, 1, 2, 3])
        first, second, third = list(q.cells)[:3]
        q.lead = second
        self.assertEqual(q.choose(2), [second, first])
        q.lead = third
        self.assertNotIn(q.choose(2)[1], (first, second))

    def test_exit_delay_and_censoring(self):
        def vote(leader, other):
            return [[leader, other], "0001", 0, 0]
        history = [vote(0, 1) for _ in range(640)]
        history[384] = vote(2, 0)
        history[386] = vote(0, 2)
        history[388] = vote(2, 0)
        history[639] = vote(2, 0)
        final = [0, "0001", 0, 0]
        expected = [dict(scene=385, checked=2, back=3), dict(scene=389, checked=251, back=250),
                    dict(scene=640, checked=None, back=None)]
        self.assertEqual(c.exits(history, final, 2), expected)
        self.assertEqual(audit.inspect_exits(history, final, 2), expected)

    def test_primary_gate_requires_every_pooled_gain_and_no_seed_reversal(self):
        reports = {}
        def sample(misses):
            record = dict(broken=dict(errors=misses), calibration=dict(errors=0), acquire=dict(errors=0),
                          receivers=[dict(errors=misses, retained=True)],
                          probes=dict(after=dict(broken_fair=dict(errors=misses))))
            return dict(summary=dict(stats=dict.fromkeys(c.base.ARMS, record),
                checks={a: dict(stream=False, strict=False, fair=False) for a in c.base.ARMS[1:]},
                rescued=[False], fair=dict.fromkeys(c.base.ARMS,[misses])))
        for s, f in product((6401, 6402), ("flips","clean")):
            reports[f"{s}-visible-{f}-2"] = dict(Long=dict(Count=sample(2), Wait=sample(1),
                strict=dict(Adjusted=dict(Count=2, Wait=1))))
        def passes():
            return c.compare_group(reports, [6401,6402], "Long")["passes"]
        self.assertTrue(passes())
        row = reports["6402-visible-clean-2"]["Long"]
        row["strict"]["Adjusted"]["Wait"] = 5
        self.assertFalse(passes())
        row["strict"]["Adjusted"]["Wait"] = 1
        row["Wait"] = sample(4)
        self.assertFalse(passes())


if __name__ == "__main__":
    unittest.main()
