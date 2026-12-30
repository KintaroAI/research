"""F303. Synthetic CPU comparisons with no learned parameters."""
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit303
import samepacket_probe as probe


def fixture():
    i = np.arange(336)
    pos = 3+8*((i//8+i//4%2)%2)
    truth = np.zeros((336,16),'u2')
    truth[i,pos] = i%8+1
    truth[:,14] = i+10
    pool = np.ones((42,2,4,42),bool)
    pool &= np.arange(42)[:,None,None,None]%2==np.arange(42)%2
    return dict(ids=np.tile(truth,(11,1,1)),pos=pos,pool=pool,text=np.array(['test']*336))


def synthetic_wire(labels):
    i = np.arange(336)
    x = np.zeros((336,2,256),'<f2')
    x[i,0,labels] = 1
    x[i,1,i%256] = np.where(i<256,1,-1)
    return x.view('u1').reshape(336,1024)


def donor(pred):
    return np.stack([np.roll(pred.reshape(84,4,16),-j,axis=1).reshape(336,16) for j in (1,2,3)])


def controls():
    data = fixture()
    x = data['ids'][0]
    good = np.eye(4)[np.arange(336)%4]
    scores = probe.credited(good,data,x,donor(x),x)
    assert scores['address']['estimate']==scores['joint']['estimate']==scores['both_marker']['estimate']==1
    assert scores['swapped_joint']['estimate']==scores['swapped_marker']['estimate']==0
    assert scores['over_uniform']['estimate']==.75
    ties = probe.credited(probe.base.vote(good*0),data,x,donor(x),x)
    assert ties['address']['estimate']==ties['joint']['estimate']==.25
    wrong = probe.credited(good[:,::-1],data,x,donor(x),x)
    assert wrong['address']['estimate']==wrong['joint']['estimate']==0
    # An adjacent wrong address invents the desired marker on every trial.
    swap = donor(x)[0]
    bad = probe.credited(np.roll(good,-1,axis=1),data,swap,donor(swap),x)
    assert bad['false_marker']['estimate']==1 and bad['marker']['estimate']==0
    empty = np.zeros_like(x)
    broken = probe.credited(good,data,empty,donor(empty),x)
    assert broken['address']['estimate']==1 and broken['joint']['estimate']==0
    assert broken['precision_both'] is None


class Tests(unittest.TestCase):
    def test_known_scores(self):
        controls()

    def test_no_score_for_wrong_text_with_correct_marker(self):
        data = fixture()
        y = data['ids'][0].copy()
        y[:,14] = 0
        record = probe.readable(data,y,donor(y))
        self.assertEqual(record['marker']['estimate'],1)
        self.assertEqual(record['token']['estimate'],15/16)
        self.assertEqual(record['other15']['estimate'],0)
        w = np.eye(4)[np.arange(336)%4]
        out = probe.credited(w,data,y,donor(y),data['ids'][0])
        self.assertEqual(out['joint']['estimate'],0)
        self.assertEqual(out['marker']['estimate'],1)
        self.assertEqual(out['over_separate']['estimate'],-1)

    def test_address_bias_and_two_ends(self):
        data = fixture()
        x = data['ids'][0]
        y = x.copy()
        y[np.arange(336)%4!=0] = 0
        w = np.eye(4)[np.zeros(336,int)]
        result = probe.credited(w,data,y,donor(y),x)
        self.assertEqual(result['address']['estimate'],.25)
        self.assertEqual(result['exact_bias']['estimate'],.75)
        self.assertEqual(result['selected_both']['estimate'],.25)
        self.assertEqual(result['precision_both'],1)
        y = x.copy()
        y[np.arange(336)//4%2==1] = 0
        out = probe.credited(np.eye(4)[np.arange(336)%4],data,y,donor(y),x)
        self.assertEqual(out['joint']['estimate'],.5)
        self.assertEqual(out['both_joint']['estimate'],0)
        self.assertIsNone(out['precision_both'])

    def test_unreadable_replay(self):
        data = fixture()
        x = data['ids'][0]
        y = np.zeros_like(x)
        raw = synthetic_wire(np.arange(336)%4)
        view = probe.representations(np.tile(raw,(11,1)),np.zeros(512),data)
        again,rec = probe.replay(view,np.repeat(raw[:1],336,axis=0),data,y,donor(y),x)
        self.assertTrue(rec['spread']['collapsed'])
        self.assertEqual(rec['both']['changed']['estimate'],.75)
        self.assertEqual(rec['candidates']['address']['estimate'],.25)
        self.assertEqual(rec['both']['delta']['address']['estimate'],-.75)
        audit303.replay(view,again,data,y,x,rec)

    def test_post_requires_identical_clean_reencoding(self):
        data = fixture()
        x = data['ids'][0]
        raw = synthetic_wire(np.arange(336)%4)
        view = probe.representations(np.tile(raw,(11,1)),np.zeros(512),data)
        with self.assertRaises(AssertionError):
            probe.replay(view,raw[::-1],data,x,donor(x),x)
        with self.assertRaises(AssertionError):
            probe.readable(data,x,np.tile(x,(3,1,1)))

    def test_primary_requires_both_screens(self):
        from copy import deepcopy
        data = fixture()
        x = data['ids'][0]
        a = np.eye(4)[np.arange(336)%4]
        good = probe.credited(a,data,x,donor(x),x)
        low = probe.credited(a*0+.25,data,x,donor(x),x)
        address = dict(**good['address'],directions=[1,1],orientations=[1,1])
        row = dict(intact=address,pool=dict(p5=good['address']),over_neutral=good['over_uniform'])
        views = dict(Both=dict(full=row,spread=dict(collapsed=False)),BothRoot=dict(spread=dict(collapsed=False)))
        returns = dict(Both=dict(original=good))
        for key in ('Mean','Current','Next','Synopsis','BothRoot'):
            returns[key] = dict(original=low)
        for key in ('Trigram','Frequency','Shift','BothWord'):
            views[key] = dict(full=dict(intact=low['address']))
        prior = dict(views=views)
        def result():
            out = dict(views=views,returns=returns,**probe.decision(views,returns,prior))
            audit303.decision(out,prior)
            return out['decision']
        self.assertEqual(result(),'success')
        views['BothRoot']['spread']['collapsed'] = True
        self.assertEqual(result(),'negative')
        views['BothRoot']['spread']['collapsed'] = False
        returns['Both']['original'] = deepcopy(good)
        returns['Both']['original']['joint']['estimate'] = .2999
        self.assertEqual(result(),'negative')

    def test_complete_cpu_recount(self):
        data = fixture()
        x = data['ids'][0]
        y = x.copy()
        y[::3,14] = 0
        y[1::7] = 0
        raw = synthetic_wire(np.arange(336)%4)
        wire = np.tile(raw,(11,1))
        for k in range(4):
            wire[(k+4)*336:(k+5)*336] = synthetic_wire(np.full(336,k))
        view = probe.representations(wire,np.zeros(512),data)
        aux = dict(decoded=y,swapped=donor(y))
        stat = probe.readable(data,**aux)
        avail = audit303.readback(data,aux,stat)
        r = probe.summarize(view,data,y)
        self.assertEqual(r['full']['fixed']['estimate'],1.)
        template = dict(views=dict(Example=r))
        center = dict(Example=sha256(view['center']).hexdigest())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path/'Example.npz',**view)
            audit303.check_view(path,'Example',template,data,avail,None,center,None)
        # Give equal reconstructed rows equal messages.
        changed = raw.copy()
        changed[y[:,14]==0] = raw[0]
        payload,result = probe.replay(view,changed,data,y,donor(y),x)
        audit303.replay(view,payload,data,y,x,result)
        pieces = [b'!']*400
        shown = ''.join(probe.examples('Example',data,pieces,y,view,payload))
        audit303.examples(StringIO(shown),'Example',data,y,pieces,view,payload)
        payload['votes'][2,0,0] = 0.123
        with self.assertRaises(AssertionError):
            audit303.replay(view,payload,data,y,x,result)


if __name__=='__main__':
    unittest.main()
