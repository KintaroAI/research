"""F283. Synthetic CPU checks with no corpus or trained weights."""
import json
import unittest
import numpy as np
import torch

import audit283
from audit276 import credit
import bridge_probe as probe
import subword_bridge as study
import synopsis_gallery as gallery


def labels():
    a = np.array([[3,2,0,1],[2,1,3,0]])
    return dict(truth=a,rival=a[:,[1,0,3,2]],exact=np.array([[1,1,0,0],[0,0,0,0]],bool))


class Bridge(unittest.TestCase):
    def test_order(self):
        a = probe.schedule()
        assert a.shape==(8192,) and a.min()==16 and a.max()==1039
        assert not np.array_equal(a[:1024],a[1024:2048])
        for b in a.reshape(8,1024):
            np.testing.assert_array_equal(np.sort(b),np.arange(16,1040))

    def test_analytic_and_shift(self):
        study.loss.analytic('cpu')
        bank = {k:torch.arange(512).reshape(2,256)+1000*j for j,k in enumerate(probe.FIELDS)}
        for name in probe.FITS:
            x,y = study.batch(bank,name,1)
            assert torch.equal(x,bank['Passage'][1])
            if name=='Shift':
                y = y.roll(-1,0)
                name = 'Synopsis'
            assert torch.equal(y,bank[name][1])

    def test_cs_and_spread(self):
        eye = np.eye(4)
        c = dict(q=np.ones((3,4))*6,p=np.ones((5,4))*3)
        np.testing.assert_array_equal(probe.similarities(eye+6,eye+3,c),eye[None])
        assert probe.spread(np.ones((300,5)))['collapsed']
        assert not probe.spread(np.eye(100))['collapsed']
        x = np.zeros((65,2,256),dtype='<f2')
        x[:,:,2] = 1
        w = x.view('u1').reshape(65,1024)
        np.testing.assert_array_equal(probe.vectors(w),x.reshape(65,-1))
        with self.assertRaises(AssertionError):
            probe.vectors(w*0)

    def test_oracle_wrong_and_tied(self):
        y = labels()
        t,r = y['truth'],y['rival']
        z = np.eye(4)
        p = np.tile(z,(2,1))
        ids = {k:np.arange(8*n).reshape(2,4,n) for k,n in [('query',16),('passage',64)]}
        for q,addr in [(z[t].reshape(8,4),1.),(z[r].reshape(8,4),0.),(p*0,.5)]:
            rec,raw = probe.search(q,p,None,y,ids,ids)
            json.dumps(rec,allow_nan=False)
            for g in ('two','exact_two'):
                assert rec['key'][g]['estimate']==addr
                assert rec['detail'][g]['joint']['estimate']==addr
                assert rec['detail'][g]['gain']['estimate']==addr-.5
            hits = credit(raw['sim'],t,r)
            audit283.check_text(raw,dict(qp=ids['query'],pp=ids['passage']),
                                (ids['passage'],ids['query']),t,r,hits,rec['detail']['two'])
        assert rec['key']['four']['estimate']==.25
        assert rec['detail']['four']['gain']['estimate']==0.

    def test_wrong_address_and_broken_detail(self):
        y = labels()
        t,r = y['truth'],y['rival']
        sim = np.eye(4)[t].copy()
        sim[0,0] = 0
        sim[0,1,r[0,1]] = 2
        # Every decoded query is wrong. Raw destination identity and exact detail must differ.
        ids = {k:np.arange(8*n).reshape(2,4,n) for k,n in [('query',16),('passage',64)]}
        dec = dict(query=np.zeros_like(ids['query']),passage=ids['passage'])
        scores,raw = probe.readout(sim,y,ids,dec)
        assert scores['two']['joint']['backward']==0.
        assert scores['two']['joint']['forward']==6.5/8
        assert scores['exact_two']['joint']['forward']==.25
        audit283.check_text(raw,dict(qp=dec['query'],pp=dec['passage']),
                            (ids['passage'],ids['query']),t,r,credit(sim,t,r),scores['two'])

    def test_random_panel(self):
        y = labels()
        y['rival'].fill(-1)
        y['exact'].fill(False)
        ids = {k:np.arange(8*n).reshape(2,4,n) for k,n in [('query',16),('passage',64)]}
        rec,raw = probe.readout(np.eye(4)[y['truth']],y,ids,ids)
        assert set(rec)=={'four'} and 'two_votes' not in raw
        assert rec['four']['joint']['estimate']==1.
        assert rec['four']['gain']['estimate']==.75

    def test_held(self):
        sim = np.tile(np.eye(4),(1024,1,1))
        sim[:64] *= 0
        rec = probe.held_scores(sim)
        assert rec['batches']==[.25]+[1.]*15
        assert rec['estimate']==(15+.25)/16
        assert rec['ties']==64*8
        assert probe.held_difference(rec,rec)==dict(estimate=0.,ci95=[0.,0.])

    def test_trigram(self):
        pieces = [b'Cat',b'dog',b'cat']
        x = np.array([[[0],[1]]])
        y = np.array([[[2],[1]]])
        np.testing.assert_array_equal(audit283.trigrams(x,y,pieces),np.eye(2)[None])

    def test_gates(self):
        y = labels()
        pos = gallery.evaluate(np.eye(4)[y['truth']],y)
        no = gallery.evaluate(np.eye(4)[y['rival']],y)
        views = {k:dict(key=pos if k=='Synopsis' else no,plain=no,rotated=no) for k in probe.FITS}
        prior = dict(Mean=dict(Root=no,Open=pos))
        for lexical,ok in [(pos,'negative'),(no,'success')]:
            effect = probe.paired(views,prior,dict(trigram=lexical))
            result = probe.decision(pos,effect['Synopsis'])
            assert result['decision']==ok
            assert result['advantages']['shift'] and not result['advantages']['frozen']


if __name__=='__main__':
    unittest.main()
