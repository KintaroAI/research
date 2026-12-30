"""F312. Synthetic tests for serializer orientation, gallery direction, ties and scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit312 as audit
import breadth_probe as base
import keyrate_codec as codec
import subword_widerate as run
import widerate_data as data


def controls():
    # Orthogonal classes in every gallery. Rotate and erase all labels to break the match.
    x = np.broadcast_to(np.eye(8),(2,48,2,8,8)).copy()
    reference = run.cosine(x)
    exact = np.ones(data.DIMS,bool)
    def accuracy(s):
        return run.measure(s,reference,exact)['intact']['estimate']
    assert accuracy(reference)==1.
    assert accuracy(np.roll(reference,1,axis=-1))==0.
    assert accuracy(np.zeros_like(reference))==.125
    # Reusing the same numbers in reversed fields gives no literal credit.
    ids = np.broadcast_to(np.array([[8,2],[2,8]])[:,None,:],(2,48,2,8,2)).reshape(1536,2)
    count,diff = run.literal(x,ids)
    assert not count.any()
    np.testing.assert_array_equal(reference,diff)

    labels = np.column_stack([np.arange(4096),4095-np.arange(4096)])
    wire = codec.pack(labels)
    encoded = np.unpackbits(wire,axis=1,bitorder='little').reshape(4096,2,12)@(1<<np.arange(12))
    np.testing.assert_array_equal(encoded,labels)
    projection = np.zeros((512,384),dtype='<f4')
    projection[0,:24] = -1
    projection[0,[0,7,9,22]] = 1
    a = np.eye(2,512)
    p = run.encode(a,3,projection,None)
    np.testing.assert_array_equal(p[0],[129,2,64])
    np.testing.assert_array_equal(p[1],[255,255,255])
    # Two identical closest rows, followed by the more distant one.
    samples = np.array([[[2.,1.]]])
    centers = np.array([[[2.,1.],[2.,1.],[1.,1.]]],dtype='<f2')
    assert codec.nearest(samples,centers).item()==0
    return dict(known=4,bits=4)


def labels():
    pos = np.empty(data.DIMS,dtype='i8')
    pos[::2,0] = pos[1::2,1] = 4
    pos[::2,1] = pos[1::2,0] = 11
    ids = np.zeros((9,*data.DIMS,16),dtype='u2')
    cases = np.array([(i,j) for i in range(4) for j in range(4) if i!=j])
    y = np.tile(np.repeat(cases,2,axis=0),(2,1))
    target = 4*np.arange(8)+y[:,:,None]+1
    np.put_along_axis(ids[0],pos[...,None],target[...,None],axis=-1)
    np.put_along_axis(ids[1],pos[...,None],99,axis=-1)
    return ids,pos


class WideRate(unittest.TestCase):
    def test_controls(self):
        controls()

    def test_marker(self):
        with TemporaryDirectory() as tmp:
            x,p = labels()
            root = Path(tmp)
            np.savez(root/'edits.npz',ids=x,pos=p)
            np.testing.assert_array_equal(data.panel(root),x[0])
            x[1,3,0,1,3] += 1
            np.savez(root/'edits.npz',ids=x,pos=p)
            with self.assertRaises(AssertionError):
                data.panel(root)

    def test_lost_source(self):
        rng = np.random.default_rng(32)
        x = codec.normalize(rng.normal(size=(8,512)))
        for width in data.RATES:
            m = width*2//3
            book = rng.normal(size=(m,4096,512//m)).astype('<f2')
            for table in (None,book):
                a = x.copy()
                packet = run.encode(a,width,codec.projection(),table)
                a.fill(0)
                wire = np.frombuffer(packet.tobytes(),dtype='u1').reshape(8,width)
                packet.fill(0)
                v,ids = audit.verify_packet(x,wire,codec.projection(),table,small=True)
                value,c = codec.read(wire,table)
                np.testing.assert_array_equal(ids,c)
                audit.same(value,v)

    def test_votes(self):
        x = np.zeros((2,48,2,8,8))
        x[...,2],x[...,3] = 1-1e-10,1.
        w = base.votes(x)
        assert np.all(w[...,2:4]==.5)
        np.testing.assert_array_equal(w.reshape(2,768,8),audit.voting(x.reshape(2,768,8)))
        assert np.array_equal(audit.DRAWS,base.draws())

    def test_direction(self):
        x = np.broadcast_to(np.eye(8),(2,48,2,8,8)).copy()
        x[0,:,1] = np.roll(x[0,:,1],1,axis=-1)
        ok = np.zeros(data.DIMS,dtype=bool)
        ok[:,1] = True
        p = run.measure(x,base.votes(x),ok)
        assert p['joint']['estimate']==.5 and p['uniform']['estimate']==.0625
        assert p['intact']['directions']==[1.,0.]

    def test_packet_recount(self):
        rng = np.random.default_rng(3121)
        wire = rng.integers(0,256,size=(1536,12),dtype='u1')
        wire[8] = wire[0]
        wire[9] = wire[0]
        x = codec.normalize(rng.normal(size=(1536,512)))
        full = base.votes(run.cosine(x))
        ok = rng.random(data.DIMS)>.5
        for table in (None,rng.normal(size=(8,4096,64)).astype('<f2')):
            metrics = run.deploy(wire,table)
            independent = audit.metrics(*codec.read(wire,table),table is not None)
            for name,sim in metrics.items():
                v = run.measure(sim,full,ok,count=name=='Count')
                r,_,_ = audit.assess(independent[name],full.reshape(2,768,8),ok.ravel(),name=='Count')
                audit.same(v,r)
            s = run.physical(wire,table)
            audit.same(s['intact'],audit.stats(wire[:768]))
            assert s['intact']['pairs']==3 and s['intact']['largest']==3

    def test_gate(self):
        perf = dict(intact=dict(estimate=.25,ci95=[.15,.30]))
        pairs = {k:dict(ci95=[a,.05]) for k,a in [('neutral',.01),('Count',.001),('full',-.049)]}
        assert run.verdict(perf,pairs)['decision']=='success'
        pairs['full']['ci95'][0] = -.05
        assert run.verdict(perf,pairs)['decision']=='negative'

    def test_replay(self):
        with TemporaryDirectory() as tmp:
            p = np.arange(1536*3).astype('u1').reshape(1536,3)
            raw,h = run.handoff(Path(tmp),'toy',p,3,False)
            assert run.handoff(Path(tmp),'toy',raw,3,True)[1]==h
            raw[0,0] ^= 1
            with self.assertRaises(AssertionError):
                run.handoff(Path(tmp),'toy',raw,3,True)


if __name__=='__main__':
    unittest.main()
