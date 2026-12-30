import unittest
import numpy as np
import switchboard_policy as p


class TestSwitchboard(unittest.TestCase):
    def test_controls(self):
        p.controls()

    def test_equal(self):
        same=np.eye(24)
        result,_=p.use(same,same,dict(threshold=1,local=1,link=1,weight=.6))
        for row in result.values():np.testing.assert_array_equal(row.argmax(1),np.arange(24))

    def test_no_labels(self):
        local,link=np.random.default_rng(102).normal(size=(2,128,24))
        settings=dict(threshold=1.7,local=2,link=.1,weight=.9)
        z,_=p.use(local,link,settings)
        for k in ('Switch','Half','Blend','Reversed'):
            a=p.use(local[::-1],link[::-1],settings)[0][k]
            np.testing.assert_allclose(a,z[k][::-1])

    def test_permutations(self):
        x=np.random.default_rng(40).normal(size=(512,4,4))
        actual=p.task.PATHS[p.path(x).argmax(1)]
        np.testing.assert_array_equal(actual,p.order.solve(x)[0])

    def test_bootstrap(self):
        result=p.order.interval(np.ones(5))
        self.assertEqual(result['ci95'],[1.,1.])


if __name__=='__main__':unittest.main()
