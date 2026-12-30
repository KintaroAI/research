"""F334. Check size, consistency, the matched pairs and intervention controls."""
import unittest

import numpy as np

import lexicon_eval as packet
import signature_probe as probe


def known(labels):
    """Four group IDs, four irrelevant IDs shared by a gallery, eight constant IDs."""
    ids=np.empty((*labels.shape,16),dtype='i4')
    ids[...,:4]=4*labels[...,None]+np.arange(4)
    ids[...,4:8]=32+4*(probe.EXAMPLE//96)[:,None]+np.arange(4)
    ids[...,8:]=np.arange(64,72)
    return packet.binary(packet.read(packet.pack(ids)))


def examples():
    labels=np.empty((66,768),dtype='i4')
    labels[0]=probe.LABELS
    labels[1]=20
    labels[2:]=(np.arange(64)%32//4)[:,None]
    return known(labels),np.arange(768)//192


def oracle(raw,words):
    subset=probe.select(raw[0],words)
    reference=np.arange(32).reshape(8,4)
    for method,order in subset.items():
        np.testing.assert_array_equal(reference,order[:,:4])
    result=probe.condition(raw,reference)
    c=result['classification']
    assert all(v['estimate']==(.125 if k=='neutral' else 1) for k,v in c.items())
    assert result['families']==8 and result['strict']==32
    e=result['deletion']
    assert e['intact']['estimate']==1 and e['mismatch']==0
    assert e['matched']['own']['estimate']==0 and e['matched']['other']['estimate']==0
    assert e['erased']['own']['estimate']==.875 and e['erased']['other']['estimate']==0
    assert e['excess']['ci95']==[.875,.875]
    null=np.ones_like(raw)*0
    null[:,:,:16]=1
    base=probe.condition(null,reference)
    assert all(r['estimate']==(.5 if k=='pair' else .125) for k,r in base['classification'].items())
    assert base['deletion']['intact']['estimate']==.125 and base['deletion']['excess']['estimate']==0
    return dict(oracle=768,null=768,ablation=768)


def rules():
    # One ID associated with just one word wins prevalence but loses consistency.
    support=np.zeros((768,512),dtype='u1')
    words=np.arange(768)//192
    positive=(probe.LABELS==0)
    support[positive&(words==0),4]=1
    support[positive&(np.arange(768)%192<40),7]=1
    orders=probe.select(support,words)
    assert orders['P'][0,0]==4 and orders['C'][0,0]==7
    assert orders['P'][0,2]==0
    # One very strong unrelated word. Related words tie with each other.
    scores=np.zeros((66,768,8))
    scores[2:6,:,0]=1
    scores[6,:,0]=2
    stat=probe.assess(scores)
    assert stat['groups'][0]['strict']==0 and stat['groups'][0]['strongest']==4
    assert stat['groups'][0]['words']==4
    np.testing.assert_allclose(stat['classification']['pair']['families'][0],27/28,rtol=0,atol=1e-12)
    assert stat['classification']['pair']['families'][1]==.5
    # Cosines are invariant to a common scale.
    identity=np.eye(8)[probe.LABELS]
    padded=np.pad(identity,((0,0),(0,504)))
    reference=probe.prototype(2*padded,padded[None])
    np.testing.assert_array_equal(reference[0],identity)
    counts=np.r_[9,9,10,9,9,11,11,12,13,15]
    picks=np.tile([0,2],(8,1))
    controls=probe.matched(counts,picks)
    assert (controls==np.array([3,1])).all()
    losses=probe.effects(np.zeros(768),np.eye(8)[:,probe.LABELS])
    assert losses['specific']['ci95']==[-1,-1]
    return 6


class Tests(unittest.TestCase):
    def test_oracle(self):
        self.assertEqual(oracle(*examples())['ablation'],768)

    def test_rules(self):
        self.assertEqual(rules(),6)

    def test_incorrect_support(self):
        x,words=examples()
        words[0]=3
        with self.assertRaises(AssertionError):
            probe.select(x[0],words)

    def test_no_group_leakage(self):
        x,words=examples()
        order=probe.select(x[0],words)['C']
        self.assertEqual(np.unique(order[:,:4]).size,32)
        controls=probe.matched(x[0].sum(0),order[:,:4])
        self.assertTrue(np.all(controls>=32))

    def test_prototype_norm(self):
        x,words=examples()
        x[0,:,0:]=0
        with self.assertRaises(AssertionError):
            probe.prototype(x[0],x[1:3])

    def test_wrong_context(self):
        x,words=examples()
        labels=np.roll(x[2:34],4,axis=0)
        score=probe.signals(labels,probe.select(x[0],words)['P'][:,:4])
        self.assertTrue(np.all(probe.preference(score)<.5))

    def test_confounded_match(self):
        x,words=examples()
        strong=probe.condition(x,np.arange(32).reshape(8,4))
        empty=probe.condition(x,np.tile([100],(8,1)))
        baselines=dict(C4=empty)
        joint=dict(Adjacent=dict(P1=empty,P4=empty,C4=strong),Initial=baselines,Rotated=baselines)
        self.assertEqual(probe.verdict(joint)['decision'],'success')
        strong['deletion']['mismatch']=.021
        self.assertEqual(probe.verdict(joint)['decision'],'inconclusive')
        strong['families']=3
        self.assertEqual(probe.verdict(joint)['decision'],'negative')


if __name__=='__main__':
    unittest.main()
