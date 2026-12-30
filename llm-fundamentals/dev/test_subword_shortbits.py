"""F367. CPU boundary, schedule and decision tests."""
import unittest

import numpy as np
import torch

import audit367
import audit266
import audit280
import subword_shortbits as app


class Checks(unittest.TestCase):
    def test_every_finite_half(self):
        values = np.arange(65536,dtype='<u2').view('<f2')
        values[~np.isfinite(values)] = 0
        x = torch.as_tensor(values.reshape(-1,2,256)).float()
        for name in app.ARMS:
            if name=='Hybrid':
                raw = app.trit_wire.pack(x,name)
                expected = audit280.pack_reference(x.numpy(),name)
                decoded = app.trit_wire.unpack(raw,name,'cpu')
                y = app.trit_wire.channel(x,name)
            else:
                raw = app.precision.pack(x,2)
                expected = audit266.pack_reference(x.numpy(),2)
                decoded = app.precision.unpack(raw,2,'cpu')
                y = app.two.channel(x,2,torch.tensor(1.))
            np.testing.assert_array_equal(raw,expected)
            self.assertTrue(torch.equal(decoded,y))

    def test_shared_weights(self):
        a,b = map(app.wire_model,app.ARMS)
        b.load_state_dict(a.state_dict())
        self.assertTrue(torch.equal(app.vector(a),app.vector(b)))
        self.assertEqual(float(b.alpha),1.)
        with self.assertRaises(AssertionError):
            app.wire_model('Other')

    def test_schedule(self):
        src = np.arange(5000,dtype='<u2')
        rows,rates,manifest = app.deep.schedule(src,1001)
        direct,again = audit367.draws(src,1001)
        self.assertEqual(direct,manifest)
        self.assertEqual(rows.reshape(-1,64).shape,(1001*32,64))
        np.testing.assert_array_equal(rates,again)

    def test_decision(self):
        h = np.ones((512,256),bool)
        h[:,:22] = False
        base = h.copy()
        base[:,22:30] = False
        names = ('Hybrid-Hybrid','Two-Two')
        traces = {k:dict(reason='complete',steps=30000) for k in app.ARMS}
        scores = {k:dict(acc=h.mean(),shuffle=.01) for k in names}
        hits = {k:base for k in (*app.OLD,'F270-Two')}
        hits.update({k:h for k in names})
        r = app.decide(traces,scores,hits)
        self.assertEqual(r['decision'],'success')
        self.assertTrue(r['quality'][names[0]])
        self.assertFalse(r['quality'][names[1]])
        audit367.decision(dict(arms=scores,training=traces,**r),hits)
        for reference in ('Three3','Four4'):
            self.assertEqual(app.decide(traces,scores,{**hits,reference:h})['decision'],'negative')
            r = app.decide(traces,scores,{**hits,reference:base | ((np.arange(256)[None,:]>=22)&(np.arange(256)[None,:]<29))})
            self.assertEqual(r['decision'],'negative')
        for key in names:
            self.assertEqual(app.decide(traces,{**scores,key:dict(acc=h.mean(),shuffle=.80)},hits)['decision'],'negative')
        self.assertEqual(app.decide({},scores,hits)['decision'],'inconclusive')

    def test_stop(self):
        history = {'5000':dict(acc=.49,donor=.3),'10000':dict(acc=.45,donor=.2)}
        self.assertEqual(app.deep.stop(history,10000,False),'weak')
        history['5000']['acc'] = .5
        self.assertEqual(app.deep.stop(history,10000,False),'complete')
        self.assertEqual(app.deep.stop(history,10000,True),'budget')


if __name__=='__main__':
    unittest.main()
