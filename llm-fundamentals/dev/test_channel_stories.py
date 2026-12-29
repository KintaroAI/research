import math
import unittest
import torch
import channel_stories as fit


class StoryTest(unittest.TestCase):
    def test_schedule(self):
        rates = fit.rates()
        self.assertTrue(torch.equal(rates, torch.tensor([
            .0003*min(i/1000, 1.) if i <= 14000 else .00003+.000135*(1+math.cos(math.pi*(i-14000)/6000))
            for i in range(1, 20001)])))
        self.assertEqual(13, len(fit.EVAL))

    def test_score(self):
        x = torch.randint(256, (4, 513))
        self.assertEqual(0, fit.score_errors(x))

    def test_draws(self):
        a, b = (fit.draws(seed) for seed in fit.SEEDS)
        self.assertEqual(a.shape, (20000, 4))
        self.assertEqual(80000, a.unique().numel())
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.equal(b, fit.draws(fit.SEEDS[-1])))

    def test_stop(self):
        def check(steps, values):
            return fit.stop([dict(step=s, bpb=v) for s, v in zip(steps, values, strict=True)], 3.)
        self.assertEqual('bigram', check([6000], [3.1]))
        self.assertEqual('running', check([2000, 4000, 6000], [1., 1.51, 1.5]))
        self.assertEqual('regression', check([2000, 4000, 6000], [1., 1.51, 1.51]))
        self.assertEqual('complete', check([20000], [.95]))


if __name__ == '__main__':
    unittest.main()
