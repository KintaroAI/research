"""F439. Verify vector algebra, alignment and gates independently of reader outcomes."""
import unittest

import numpy as np

import timefold_index as tree
import timefold_probe as stats

eq = np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_sum(self):
        rng = np.random.default_rng(4391)
        a,b = [rng.normal(size=(512,128)).astype('f2') for _ in range(2)]
        q = tree.unit(rng.normal(size=(16,128)))
        x,y = map(tree.unit,(a,b))
        np.testing.assert_allclose(q @ (x+y).T, q @ x.T + q @ y.T, atol=1.e-13)
        keys = tree.combine(a,b)
        eq(keys, (x+y).astype('f2'))
        eq(tree.combine(a,b,True),(x+np.roll(y,-1,axis=0)).astype('f2'))
        assert not np.shares_memory(keys,a) and not np.shares_memory(keys,b)
        with self.assertRaises(AssertionError):
            tree.combine(a,-a)

    def test_magnitude(self):
        # The first sum is shorter but points exactly at the query.
        # Normalizing reverses the correct ranking of the two sums.
        a = np.array([[.6,.8],[.8,.6]],dtype='f2')
        b = a.copy()
        b[0,1] *= -1
        q = np.array([[1.,0.]])
        ids = np.array([[1,0]])
        merged = tree.combine(a,b)
        eq(tree.choose(merged,q,ids,'Fold'), [[1,0]])
        eq(tree.choose(merged,q,ids,'Wide'), [[0,1]])
        with self.assertRaises(AssertionError):
            tree.choose(merged,q,ids,'Fold',b)

    def test_shift(self):
        a = np.array([[0.,1.],[0.,1.],[0.,1.]],dtype='f2')
        b = a.copy()
        b[1] = [1.,0.]
        q = np.array([[1.,0.]])
        ids = np.array([[2,1,0]])
        eq(tree.choose(tree.combine(a,b),q,ids,'Fold'), [[1,0]])
        eq(tree.choose(tree.combine(a,b,True),q,ids,'Broken'), [[0,1]])

    def test_margins(self):
        effects = {'Fold-'+k:dict(present=[.001,.0001,.002], missing=[0.,-.0005,.001],
                                    coverage0=[0.,-.009,0.], coverage32=[0.,-.009,0.])
                   for k in ('Wide','Back','Broken','Recent')}
        cost = dict(Fold=dict(total=16875008, comparisons=1214, positions=1302))
        def expect(name):
            self.assertEqual(stats.decide(effects,cost,'Fold'),name)
        expect('success')
        cost['Fold']['total'] += 1
        expect('negative')
        cost['Fold']['total'] -= 1
        effects['Fold-Back']['coverage32'][1] = -.011
        expect('inconclusive')
        effects['Fold-Back']['coverage32'][0] = -.011
        expect('negative')
        effects['Fold-Back']['coverage32'] = [0.,-.009,0.]
        effects['Fold-Wide']['present'][0] = .000999
        expect('negative')
        effects['Fold-Wide']['present'][0] = .001
        effects['Fold-Back']['missing'][1] = -.001
        expect('inconclusive')
        effects['Fold-Back']['missing'][0] = -.001
        expect('negative')
        effects['Fold-Back']['missing'] = [0.,-.001,0.]
        effects['Fold-Back']['present'][0] = -.001
        expect('negative')


if __name__ == '__main__':
    unittest.main()
