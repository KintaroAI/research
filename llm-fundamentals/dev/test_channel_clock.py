"""F173. Check time matching, paired data, true stop conditions and learning rates."""
import unittest
import torch
import channel_clock as clock


class ClockTest(unittest.TestCase):
    def test_schedules(self):
        self.assertLess(max(clock.clock_check()), .0001)
        for seed in clock.SEEDS:
            ids = clock.draws(seed)
            self.assertTrue(torch.equal(ids[:20000], clock.original.draws(seed)))
            self.assertEqual(ids.unique().numel(), 400000)
        self.assertTrue(torch.equal(clock.rates(0, 500, 0, 743), clock.original.rates()[:500]))
        r = clock.rates(14000, 20000, 520.1, 743)
        self.assertTrue(torch.allclose(r, clock.original.rates()[14000:], rtol=1e-6, atol=0))

    def test_clock_noise(self):
        for step_time in (.0095, .0155):
            sec, k = 0., 0
            milestones = []
            while sec < 743:
                end = clock.next_step(k, sec, 743)
                self.assertTrue(k < end <= clock.CAP)
                sec += (end-k)*step_time*(1.02 if len(milestones)%2 else .98)
                k = end
                milestones.append(k)
            self.assertEqual(milestones[:12], list(clock.original.EVAL[1:]))
            self.assertLess(sec, 743.05)

    def test_actual_stop(self):
        def check(end, elapsed, losses):
            history = [dict(step=end-2000*i, seconds=elapsed, bpb=x)
                       for i, x in enumerate(reversed(losses))][::-1]
            return clock.status(history, 743, 3.298)
        self.assertEqual(check(20000, 194, [1.1, 1.0]), 'running')
        self.assertEqual(check(6000, 56, [3.5]), 'bigram')
        self.assertEqual(check(8000, 120, [1., 1.6, 1.7]), 'regression')
        self.assertEqual(check(78005, 743.01, [.9]), 'complete')
        self.assertEqual(check(78005, 744, [.9]), 'unmatched')
        self.assertEqual(check(100000, 742, [.9]), 'unmatched')


if __name__ == '__main__':
    unittest.main()
