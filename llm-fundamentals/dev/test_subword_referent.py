"""F330. Test probes on both the actual edited coordinates and synthetic addresses."""
import unittest

import numpy as np

import lexicon_eval as key
import referent_probe as probe


def oracle(ids,panel,old):
    grouped=np.r_[panel['markers'].ravel(),old.ravel()]
    roles=np.full(10000,-1)
    roles[grouped]=np.arange(64)%32//4
    roles[int(panel['neutral'])]=16
    symbol=roles[ids[:,np.arange(768),panel['pos'].ravel()]]
    assert (symbol>=0).all() and (symbol[0]==probe.LABELS).all()
    assert np.all(symbol[1]==16) and np.all(symbol[2:]==(np.arange(64)%32//4)[:,None])
    # Every gallery shares the same irrelevant ID. All eight dummies have frequency 1/8.
    packets=np.empty((66,768,16),dtype='i4')
    packets[...,0]=symbol
    packets[...,1]=8+np.arange(768)//96
    packets[...,2:]=np.arange(17,31)
    raw=key.binary(key.read(key.pack(packets)))
    selectors=probe.choose(raw[0])
    np.testing.assert_array_equal(selectors,np.arange(8))
    info=probe.measure(raw,selectors)
    assert info['controls']==list(range(8,16)) and info['mismatch']==0
    for name,stat in info['classification'].items():
        assert stat['estimate']==(.125 if name=='neutral' else 1)
    for name,stat in info['retrieval'].items():
        assert stat['estimate']==(.125 if name in ('neutral','selected') else 1)
    assert all(x['transfer'] for x in info['relevance'])
    return dict(oracle=768,ablated=768,matched=768)


def rules():
    x=np.zeros((768,512),dtype='u1')
    assert (probe.choose(x)==0).all() and (probe.search(x)==.125).all()
    x[np.arange(768),probe.LABELS//2]=1
    assert (probe.search(x)==.5).all()
    x[np.arange(768),probe.LABELS+10]=1
    assert (probe.search(x)==1).all()
    assert (probe.search(x,range(10,18))==.5).all()
    # Duplicate selector, descending counts, lower ID tie break and no reused controls.
    counts=np.array([5,5,5,4,6,7])
    assert probe.match(counts,[0,5,0,2]).tolist()==[1,4,1,3]
    good=probe.interval(np.ones(768))
    bad=probe.interval(np.full(768,.125))
    assert probe.delta(bad,good)['ci95']==[-.875,-.875]
    assert probe.delta(good,bad)['ci95']==[.875,.875]
    return 4


def synthetic():
    sampler=probe.sampler()
    words,pos=sampler.schedule()
    markers=np.arange(200,232).reshape(8,4)
    ids=np.zeros(pos.shape+(16,),dtype='u2')
    np.put_along_axis(ids,pos[...,None],markers[np.arange(8),words][...,None],axis=-1)
    return dict(markers=markers,neutral=np.array(99),ids=ids,word=words,pos=pos),markers+100


class Tests(unittest.TestCase):
    def test_oracle(self):
        panel,old=synthetic()
        self.assertEqual(oracle(probe.edits(panel,old),panel,old)['matched'],768)

    def test_wrong_word(self):
        panel,old=synthetic()
        panel['word'][0,1,4]^=1
        with self.assertRaises(AssertionError):
            probe.edits(panel,old)

    def test_repeated_id(self):
        panel,old=synthetic()
        old[2,2]=panel['markers'][2,2]
        with self.assertRaises(AssertionError):
            probe.edits(panel,old)

    def test_rules(self):
        self.assertEqual(rules(),4)

    def test_null(self):
        x=np.zeros((66,768,512),dtype='u1')
        x[:,:,:16]=1
        result=probe.measure(x,probe.choose(x[0]))
        self.assertTrue(all(q['estimate']==.125 for q in result['classification'].values()))
        self.assertFalse(any(q['transfer'] for q in result['relevance']))

    def test_mixed(self):
        pos=probe.interval(np.ones(768))
        tie=probe.interval(np.full(768,.125))
        chance=dict(classification=dict(natural=tie))
        a=dict(classification=dict(natural=pos,fresh=pos,neutral=tie),mismatch=.02,
               relevance=[dict(transfer=j<4) for j in range(8)],
               retrieval=dict(intact=pos,control=pos,selected=tie))
        views=dict(Initial=chance,Rotated=chance,Adjacent=a)
        self.assertEqual(probe.decide(views)['decision'],'success')
        a['mismatch']=.021
        self.assertEqual(probe.decide(views)['decision'],'inconclusive')
        a['mismatch']=0
        a['retrieval']['control']=tie
        self.assertEqual(probe.decide(views)['decision'],'negative')


if __name__=='__main__':
    unittest.main()
