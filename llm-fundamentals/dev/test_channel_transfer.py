"""Unit tests for the F170 transfer decision and cluster sampling."""
import unittest
from unittest.mock import patch
import numpy as np
import channel_transfer as task


class Transfer(unittest.TestCase):
    def test_cluster_weighting(self):
        ids = list(range(16))+[0]*4
        hits = np.asarray(ids) == 0
        # One cluster repeated twice alongside 14 singleton clusters.
        draws = np.tile([0,0]+list(range(1,15)),(10,1))
        value, bounds = task.interval(hits,~hits,ids,draws)
        self.assertEqual(value, -.5)
        self.assertEqual(bounds,[-4/24]*2)

    def test_decision(self):
        def fit():
            return dict(ci=[-.1,.1],familiar=dict(stats=[dict(both=113)]),
                        invented=dict(stats=[dict(both=113)]))
        fits = {f'{arm}2048-{s}':fit() for arm in ('Cycle','Dense') for s in task.SEEDS}
        self.assertEqual(task.decision(fits),'retained')
        fits['Cycle2048-1461']['invented']['stats'][0]['both'] = 112
        self.assertEqual(task.decision(fits),'uncertain')
        for seed in task.SEEDS:
            fits[f'Cycle2048-{seed}']['ci'] = [-.3,-.11]
        self.assertEqual(task.decision(fits),'deficit')
        fits['Dense2048-1462']['familiar']['stats'][0]['both'] = 112
        self.assertEqual(task.decision(fits),'weak-control')

    def test_equivalence_and_damage(self):
        data = np.tile(np.eye(2),(task.N,1,1))
        rows = [dict(original=i%2) for i in range(task.N)]
        meta = dict(rows=rows,pair_ids=[i%16 for i in range(task.N)])
        fam = dict(raw=data.tolist(),stats=task.measures(data,rows))
        new = dict(raw=(-data).tolist(),stats=task.measures(-data,rows))
        self.assertEqual([r['both'] for r in fam['stats']],[225,64,89,72])
        draws = np.tile(np.arange(16),(10,1))
        rec = dict(familiar=fam,invented=new)
        self.assertEqual(task.inspect_score(rec,meta,draws),(-1.,[-1.,-1.]))
        new['raw'][0] = data[0].tolist()
        with self.assertRaises(AssertionError):
            task.inspect_score(rec,meta,draws)

    def test_padding(self):
        rows = [dict(i=i) for i in range(3)]
        ids = np.arange(3)[:,None,None]
        def fake(model, batch, x, independent):
            self.assertEqual(batch,rows+rows[-1:])
            self.assertEqual(x[:,0,0].tolist(),[0,1,2,2])
            return x
        with patch.object(task.names,'scores',fake):
            np.testing.assert_array_equal(task.evaluate(None,rows,ids,False),ids)


if __name__ == '__main__':
    unittest.main()
