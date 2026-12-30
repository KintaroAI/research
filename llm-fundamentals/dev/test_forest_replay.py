"""F229. Small deterministic controls for the online tree reader."""
import unittest

import numpy as np

import forest_replay as f


class TestForest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(229)

    def test_carry_and_persistent_binary_children(self):
        forest = f.Forest(2)
        saved = []
        for i in range(11):
            original = np.full((128,2,64), float(i))
            before, added = forest.append(original)
            original[:] = -1.
            saved.extend(added)
            self.assertTrue(all(not node.kv.flags.writeable for node in saved))
            self.assertEqual(len(forest.roots),max(i-1,0).bit_count())
            if i == 9:
                self.assertEqual([x.span for x in before],[4,2,1,1])
                self.assertEqual([x.span for x in added],[1,2,4,8])
                self.assertIs(added[-1].children[0],before[0])
                self.assertIs(added[1].children[0],before[2])
        self.assertEqual([n.span for n in forest.roots],[8,1])
        a = forest.roots[0]
        np.testing.assert_equal(a.kv[:,0,0],np.repeat(np.arange(8),16))
        self.assertIs(a.children[0].children[0].children[0],saved[0])
        with self.assertRaises(ValueError):
            a.kv[0] = 23

    def test_weighted_identical_keys_and_duplicate_content(self):
        z = np.zeros((22*128,3,64),np.float32)
        z[:,2] = self.rng.normal(size=(22*128,64))
        for local in (2,5):
            data = f.replay(z,local)
            truth = f.capture.reference(z)
            self.assertLess(np.max(abs(data['out']-truth[:,None])),1e-12)
            self.assertLess(f.audit229.check(z,local,data,f.ARMS,truth),1e-10)
        self.assertGreater(f.hidden(),.9)

    def test_ranker_and_displaced_control(self):
        forest = f.Forest(2)
        for i in range(8):
            x = np.zeros((128,2,64))
            if i<4:
                x[:,0,0] = 1.
            forest.append(x)
        orders = {}
        for rule in f.RULES:
            _, dots, cover, orders[rule] = f.read(np.ones(64),forest.roots,forest.exact,rule,1)
            self.assertEqual((dots,len(cover)),(6*128,5))
        self.assertEqual(orders,dict(Mass=[(0,4)],Recent=[(4,2)],Shift=[(4,2)]))

    def test_audit_rejects_route_work_and_output_changes(self):
        z = self.rng.standard_normal((9*128,3,64), dtype=np.float32)
        truth = f.capture.reference(z)
        data = f.replay(z,2)
        self.assertLess(f.audit229.check(z,2,data,f.ARMS,truth),1e-10)
        k = f.ARMS.index('Mass3')
        for key, pos in [('paths',(-1,k,0,0)),('work',(-1,k,0)),('out',(-1,k,3)),
                         ('build',(-1,f.PARENTS))]:
            old = data[key][pos]
            data[key][pos] += 1
            with self.assertRaises(AssertionError):
                f.audit229.check(z,2,data,f.ARMS,truth)
            data[key][pos] = old

    def test_two_report_starts_decide(self):
        results = {k:dict(passed=True,jointly=False) for k in f.capture.CASES}
        for passed in ('success','inconclusive','negative'):
            self.assertEqual(f.inspect_decision(results),dict(decision=passed,joint_fold='negative'))
            if passed != 'negative':
                results['report-'+('1461' if passed=='success' else '1462')]['passed']=False


if __name__ == '__main__':
    unittest.main()
