"""F284 controls without a GPU."""
import unittest
import numpy as np
import torch
import adapt_writer as model
import subword_adapt as run
from subword_codec import restore


def fixture():
    view = dict(key=dict(two=dict(estimate=.7,forward=.6,backward=.8)),
                spread={k:dict(collapsed=False) for k in ('query','passage')})
    memory = {k:dict(token=.96 if 'donor' not in k else .1)
              for k in ('on','nn','donor_on','donor_nn')}
    gaps = {k:dict(two=dict(ci95=[.1,.2])) for k in ('fixed','trigram','Shift')}
    return tuple(dict(Synopsis=x) for x in (view,memory,gaps))


class Tests(unittest.TestCase):
    def test_schedule(self):
        x = model.rates()
        self.assertEqual(len(x),8192)
        self.assertEqual(np.argmax(x),255)
        np.testing.assert_allclose(x[[0,255,-1]],[.00005/256,.00005,.000005])

    def test_shift(self):
        x = torch.arange(8).reshape(1,4,2)
        seq = dict(Passage=x+100,Synopsis=x,Next=x+10)
        for k in run.FITS:
            a,b = run.fixed.batch(seq,k,0)
            self.assertTrue(torch.equal(a,x[0]+100))
            self.assertTrue(torch.equal(b,x[0].roll(1,0) if k=='Shift' else seq[k][0]))

    def test_wire(self):
        x = torch.arange(2048).reshape(4,2,-1).float().half().float().requires_grad_()
        self.assertTrue(torch.equal(restore(model.to_numpy(x),'cpu'),x))

    def test_decisions(self):
        for damage in ('none','old','new','donor','projection','collapse','directions'):
            view,mem,gaps = fixture()
            v,r = view['Synopsis'],mem['Synopsis']
            if damage=='old':
                r['on']['token'] = .94
            if damage=='new':
                r['nn']['token'] = .94
            if damage=='donor':
                r['donor_nn']['token'] = .68
            if damage=='projection':
                gaps['Synopsis']['fixed']['two']['ci95'][0] = 0.
            if damage=='collapse':
                v['spread']['query']['collapsed'] = True
            if damage=='directions':
                v['key']['two']['forward'] = .5
            status = run.decision(view,mem,gaps)
            self.assertEqual(status['search'],damage not in ('projection','collapse','directions'))
            self.assertEqual(status['retention'],damage not in ('old','new','donor'))
            self.assertEqual(status['decision']=='success',damage=='none')


if __name__=='__main__':
    unittest.main()
