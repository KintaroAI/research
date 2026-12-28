"""Synthetic controls for the C65 timing, target and scorer."""
from copy import deepcopy
import unittest

from error_reserve import Local
import parity_links as p


class Parity(unittest.TestCase):
    def test_xor_and_supported(self):
        self.assertEqual(len(p.FUNCTIONS),10)
        for rule in ('0110','0001'):
            cell = Local(True)
            for symbol,bit in enumerate(rule):
                cell.teach(symbol,int(bit))
            self.assertEqual(cell.entries(),rule)
            self.assertEqual(cell.minimum(),0)
            self.assertFalse(cell.retired)

    def test_pooled_signal_cancels(self):
        # Every combination of the two independent draws within each stratum.
        sorter = p.base.Sorter()
        for high in (0,1):
            for a in range(4):
                for b in range(4):
                    x,other = int(a < 1+2*high),int(b < 1+2*high)
                    row = [x,other]+[high]*22
                    sorter.observe(row,x^other,sum(row))
        self.assertEqual(sorter.order()['Adjusted'][:2],[3,3])
        self.assertEqual(sorter.order()['Raw'][:2],[0,0])

    def test_fair_null_has_no_external_signal_but_partner_can_define_group(self):
        # Input A and its twin do not enter this vote. Its partner B still does.
        counts = [[0]*4,[0]*4]
        for a,b in ((0,0),(0,1),(1,0),(1,1)):
            counts[b][2*a+(a^b)] += 1
        self.assertEqual(sum(map(p.base.weigh,counts)),1)
        self.assertEqual(p.base.weigh([1]*4),0)

    def test_exact_fair_population_against_pivotal_votes(self):
        from math import comb
        from check_parity_links import fair_population
        # A doubled partner changes a strict majority of 22 only on 10 or 11
        # active senders among the other six doubled inputs and eight decoys.
        count = sum(comb(6,i)*comb(8,j) for i in range(7) for j in range(9) if 2*i+j in (10,11))
        expected = 32*count/2**14
        self.assertEqual(fair_population(),dict(Adjusted=expected,NoTwin=expected,Neither=0.))

    def test_draws_and_labels(self):
        layout = p.four.setup(1)['layout']
        original = list(p.generate(1,layout,'AND'))
        self.assertEqual(original,list(p.base.stream(1,layout,False)))
        xor = list(p.generate(1,layout,'Rhythm'))
        hidden = list(p.generate(1,layout,'Hidden'))
        for (x,_),(u,b),(v,_) in zip(original,xor,hidden,strict=True):
            self.assertEqual(x,u)
            self.assertEqual(x,v)
            self.assertEqual(b,[x[layout[j]]^x[layout[(j+1)%8]] for j in range(8)])
        probe = list(p.generate(1,layout,'Fair',(False,False)))
        self.assertEqual(probe,list(p.generate(1,layout,'Rhythm',(False,False))))
        self.assertNotEqual(hidden,xor)

    def test_lag_uses_preceding_majority(self):
        cfg = p.four.setup(1)
        rows = [([t%2]*24,[t%2]*8) for t in range(129)]
        before = deepcopy(rows)
        observed = p.delayed(cfg,rows)
        self.assertEqual(rows,before)
        # Low group has the first zero and every one. High has only zeros.
        self.assertEqual(observed['scores'][0]['Lag'],[64/65]*24)
        self.assertEqual(observed['scores'][0]['Raw'],[32]*24)
        rows[-1] = ([0]*24,[1]*8)
        self.assertEqual(p.delayed(cfg,rows),observed)

    def test_recovery_requires_original_pair_and_complete_xor(self):
        layout = list(range(24))
        right = p.base.INDEX[(0,1)]
        alias = p.base.INDEX[(1,8)]
        rec = dict(links=[[0,1,8,9]],trace=[[[[right],'0110'] for _ in range(640)]],
                   snapshots={'384':[[alias,'0110']],'640':[[right,'0110']]})
        rec['trace'][0][384] = [[alias],'0110']
        rec['trace'][0][401] = [[right],'011.']
        self.assertEqual(p.recovery(rec,layout,0,'0110'),dict(alias=True,retained=True,recovery=18))
        rec['snapshots']['640'] = [[right,'0001']]
        self.assertIsNone(p.recovery(rec,layout,0,'0110')['recovery'])


if __name__ == '__main__':
    unittest.main()
