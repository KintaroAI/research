import unittest
import numpy as np
import torch
import second_visit as sv


class Visit(unittest.TestCase):
    def test_reset(self):
        gate = sv.Rearm()
        for x in [0.]*131 + [2.]*8 + [0.]*131 + [2.]*8:
            gate.tick(x)
        self.assertEqual(gate.times,[132,271])

    def test_stream(self):
        self.assertEqual(sv.labels('GS',True),'S'*173+'G'*257+'S'*317)
        self.assertEqual(sv.labels('SG',False),'G'*747)

    def test_gate(self):
        x = dict(fixed=3., replace=2.91, exact=2.90)
        rows = dict(writes=[181,431],second8=x,both=x,
                    probes={'430':dict(a=x),'747':dict(a=x)})
        self.assertTrue(sv.choose(rows,dict(writes=[]))['passed'])
        self.assertFalse(sv.choose(rows,dict(writes=[177]))['passed'])
        rows['writes']=[182,431]
        self.assertFalse(sv.choose(rows,dict(writes=[]))['passed'])

    def test_scores(self):
        raw=np.random.default_rng(123).random((3,19,4))
        full=sv.score(raw)
        for k,v in sv.score(raw[:2]).items():
            np.testing.assert_array_equal(full[k][:38],v)
        self.assertTrue(np.array_equal(full['live'],raw[:,:,0].ravel()/np.log(2)))

    def test_optimizer(self):
        torch.set_num_threads(2)
        a,b=[sv.te.Model(200,0) for _ in range(2)]
        x=torch.arange(129).view(1,-1)
        opts=[torch.optim.AdamW(net.parameters(),betas=(.9,.99),weight_decay=0) for net in (a,b)]
        sv.update(a,opts[0],x,4097)
        sv.ma.update(b,opts[1],x,4097)
        self.assertEqual(sv.te.model_hash(a),sv.te.model_hash(b))
