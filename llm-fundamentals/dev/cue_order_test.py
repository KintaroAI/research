"""CPU-only controls for batch order, dose, data reconstruction and decisions."""
import unittest
import numpy as np

import cue_order as run
import cue_order_verify as verify
import thin_cue as thin


class Order(unittest.TestCase):
    def test_streams(self):
        old = dict(starts={str(seed):dict(Cross=thin.INITIAL[seed,'Cross']) for seed in thin.MAIN},
                   inputs={f'Thin-{seed}-{j}':thin.chunk('Thin',seed,j).identity()
                           for seed in thin.MAIN for j in range(5)})
        setup,obs = run.fixtures(old)
        self.assertEqual(obs['overlap','held suffixes'], (0,192))
        self.assertEqual(len(verify.data_check(setup)),3)
        for seed in run.SEEDS:
            original,swap,mix = [setup['inputs'][f'{o}-{seed}'] for o in run.ORDERS]
            self.assertEqual(swap,original[1::-1]+original[2:])
            self.assertEqual(mix[2:],original[2:])

    def test_alternating(self):
        a,b = (run.chunk('Thin',1551,j) for j in range(2))
        for j in range(2):
            mixed = run.chunk('Mix',1551,j)
            half = slice(j*240,(j+1)*240)
            for i,source in enumerate((a,b)):
                for key in ('x','y','block'):
                    self.assertTrue(np.array_equal(getattr(mixed,key)[i::2],getattr(source,key)[half]))

    def test_decisions(self):
        def example():
            return dict(curve=[dict(passed=True,total=1536,
                              repeated={w:dict(passed=True) for w in ('16','128')})
                               for _ in verify.TIMES])
        data = {str(s):{name:example() for name in run.ORDERS} for s in run.SEEDS}
        result = verify.decide(data)
        self.assertTrue(result['960']['descending_unnecessary'])
        self.assertIsNone(result['960']['advantage'])
        for seed in data:
            for name in ('Swap','Mix'):
                data[seed][name]['curve'][2].update(passed=False,total=1382)
        verdict = verify.decide(data)
        self.assertEqual(verdict['960']['advantage'],'Thin')
        self.assertIsNone(verdict['2400']['advantage'])
        data['1552']['Mix']['curve'][2]['total'] = 1383
        data['1552']['Swap']['curve'][2]['repeated']['128']['passed'] = False
        changed = verify.decide(data)
        self.assertFalse(changed['all_acquired'])
        self.assertIsNone(changed['960']['advantage'])
        del data['1552']
        partial = verify.decide(data)
        self.assertIsNone(partial['960']['reliable'])
        self.assertIsNone(partial['960']['advantage'])


if __name__=='__main__':
    unittest.main()
