"""C121 artificial sequences. These tests never touch a measured camera or task answer."""
import unittest

import numpy as np

import check_selector_noise as check
import selector_noise as v


class NoiseTests(unittest.TestCase):
    def test_channel(self):
        labels = np.arange(3)[:, None]
        mixed = v.corrupt(labels, np.arange(40))
        for k in range(3):
            count = [1,1,1]
            count[k] = 38
            check.equal(np.bincount(mixed[k]), count)
            self.assertEqual(mixed[k,0], (k+1)%3)
            self.assertEqual(mixed[k,1], (k+2)%3)

    def test_impossible_first_answer(self):
        guesses = np.zeros((40,24),int)
        guesses[1:,1] = 2
        feedback = guesses[:,1].copy()
        feedback[0] = 1
        expected = dict(Soft=1,Wait=0,Retry=1)
        for name in expected:
            record = v.rollout(name,guesses,iter(feedback))
            check.verify_trace(record,guesses,feedback,name)
            self.assertEqual(record["prediction"][0],0)
            self.assertEqual(record["active"][-1],expected[name])
            if name != "Soft":
                self.assertTrue(record["empty"][0])
            else:
                self.assertAlmostEqual(record["evidence"][1,0],191/192)

    def test_absorbing_date_sum(self):
        rng = np.random.default_rng(331)
        proposals = rng.integers(3,size=(192,24))
        observed = np.r_[proposals[:76,0],proposals[76:,19]]
        observed[::8] = (observed[::8]+1)%3
        record = v.rollout("Soft",proposals,iter(observed))
        for test in (check.posterior,v.direct):
            reference = test(proposals,observed)
            np.testing.assert_allclose(reference,record["evidence"],atol=1e-12,rtol=0)
        self.assertEqual(19,record["active"][-1])

    def test_retry_after_a_wrong_installation(self):
        pred = np.zeros((5,24),int)
        pred[0,2] = 1
        pred[1:,3] = 2
        seen = np.array([1,2,2,2,2])
        wait = v.rollout("Wait",pred,iter(seen))
        retry = v.rollout("Retry",pred,iter(seen))
        check.equal(wait["active"],[0,2,2,2,2,2])
        check.equal(retry["active"],[0,2,3,3,3,3])
        check.equal(retry["prediction"],[0,0,2,2,2])

    def test_updates_use_only_the_observed_prefix(self):
        rng = np.random.default_rng(383)
        pred = rng.integers(3,size=(78,24))
        observed = rng.integers(3,size=78)
        for method in v.METHODS:
            record = v.rollout(method,pred,iter(observed))
            counter = observed.copy()
            counter[37:] = (counter[37:]+1)%3
            other = v.rollout(method,pred,iter(counter))
            check.equal(record["prediction"][:38],other["prediction"][:38])
            check.equal(record["evidence"][:38],other["evidence"][:38])
            check.verify_trace(record,pred,observed,method)
            for key,onset in ((0,0),(7,17)):
                metrics = v.metrics(record,method,observed,counter,key,onset)
                check.review(dict(metrics, key=key,onset=onset,arm=method),observed,counter,record)

    def test_true_score_ignores_corruption(self):
        pred = np.zeros((192,24),int)
        goals = np.zeros(192,int)
        seen = goals.copy()
        seen[:25] = 2
        row = v.rollout("Wait",pred,iter(seen))
        scored = v.metrics(row,"Wait",goals,seen,0,0)
        self.assertEqual(scored["flips"],25)
        self.assertEqual(scored["first_empty"],1)
        self.assertEqual(scored["total_errors"],0)

    def test_late_relapse_is_not_stable_recovery(self):
        stream = np.zeros((192,24),int)
        answer = np.zeros(192,int)
        record = v.rollout("Retry",stream,iter(answer))
        record["active"][24:] = 1
        record["active"][104] = 0
        result = v.metrics(record,"Retry",answer,answer,1,17)
        self.assertFalse(v.stable(result,24))
        self.assertEqual(result["installed"],89)
        self.assertEqual(result["departures"],1)
        check.review(dict(result,key=1,onset=17,arm="Retry"),answer,answer,record)


if __name__ == "__main__":
    unittest.main()
