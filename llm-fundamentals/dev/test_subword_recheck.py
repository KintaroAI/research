"""CPU checks on synthetic inputs only."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit311 as audit
import recheck_archive as arc
import subword_recheck as run


def controls():
    # Deliberately include valid matches at both extremes, boundaries, repeats,
    # a reversed sequence and a wrong full row with the same eight-ID anchor.
    stream=np.arange(80,dtype='<u2')
    stream[48:56]=stream[:8]
    rows=np.stack([stream[i:i+8] for i in (0,5,72,48)]+[stream[2:10][::-1]])
    pair=np.stack([stream[9:25],stream[9:25],stream[64:]])
    pair[1,10]=99
    result=run.corpus_matches(stream,dict(rows=rows,pair=pair),np.ones(100,'i8'),chunk=6)
    np.testing.assert_array_equal(result['rows'],[1,1,1,1,0])
    np.testing.assert_array_equal(result['pair'],[1,0,1])
    np.testing.assert_array_equal(run.sampled(stream,rows,np.array([[5,48]])),[1,1,0,1,0])
    ids=np.arange(16).reshape(2,8)
    other=ids[::-1]
    spliced=np.column_stack([other[:,:4],ids[:,4:]])
    raw=np.stack([ids,other,spliced,spliced[::-1]])
    assert run.splice(ids,raw)['original']['correct']==16
    assert run.splice(ids,raw[[0,1,3,2]])['original']['correct']==0
    early,late=ids.copy(),ids.copy()
    early[0,0]+=1
    late[1,0]+=1
    out=run.transitions(ids,early,late,np.ones(16))
    assert out['whole']['fixed']==out['whole']['lost']==1
    # One field matching at the wrong location must contribute nothing.
    fields=np.array([[[[2,7],[1,4],[7,2],[8,3]],[[7,2],[1,6],[2,7],[9,5]]]])
    votes,count=run.symbols(fields,np.ones((1,2,4,4,2)))
    assert count[0,0,0,0]==0 and count[0,0,0,2]==2
    assert votes['Count'][0,0,3,3]==.25
    assert votes['Count'][0,0,1,1]==1.
    return dict(overlap=4,damage=4)


class Recheck(unittest.TestCase):
    def test_controls(self):
        controls()

    def test_membership(self):
        rng=np.random.default_rng(311)
        x=rng.integers(0,10000,512,dtype='<u2')
        x[280:288]=x[:8]
        q={}
        for d in (8,16,64,256):
            q[d]=np.stack([x[:d],x[-d:],x[17:17+d],x[:d],x[1:1+d],x[17:17+d]])
            q[d][3,d//2]+=1
        result=run.corpus_matches(x,q,np.bincount(x,minlength=10000),chunk=8)
        for d,rows in q.items():
            full=set(x[i:i+d].tobytes() for i in range(len(x)-d+1))
            truth=np.array([bytes(s) in full for s in rows])
            np.testing.assert_array_equal(result[d],truth)
            np.testing.assert_array_equal(audit.overlap(x,rows,13),truth)
        starts=np.array([[280,1,0,450,280]])
        np.testing.assert_array_equal(run.sampled(x,q[8],starts),audit.drawn(x,q[8],starts))

    def test_prefix(self):
        rows=np.array([[1,2],[1,2],[1,3],[9,9]])
        wire=np.array([[0,2],[0,2],[0,3],[1,1]],dtype='u1')
        for f in (audit.witnesses,run.witness):
            assert f(rows,wire)==dict(pairs=2,first=2,second=0)
            assert f(rows,wire[:,::-1])==dict(pairs=2,first=0,second=2)
            assert f(rows[:2],wire[:2])==dict(pairs=0,first=0,second=0)

    def test_band(self):
        x=np.arange(12).reshape(3,4)
        counts=np.array([0,1,999,1000,1001,9999,10000,10001,999,9999,10000,10**6])
        a=x.copy()
        b=x.copy()
        a[1,:]+=1
        b[2,:]+=1
        row=run.transitions(x,a,b,counts)
        assert [row[k]['n'] for k in arc.BANDS]==[4,4,4]
        audit.same(audit.delta(x,a,b,counts),row)

    def test_coverage(self):
        rng=np.random.default_rng(311)
        for width in (3,12,48):
            packed=rng.integers(0,256,(336,width),dtype='u1')
            packed[4]=packed[0]
            packed[6]=packed[0]
            ids=run.unpack(packed).reshape(42,2,4,-1)
            terms=rng.normal(size=(42,2,4,4,ids.shape[-1]))
            w,c=run.symbols(ids,terms)
            assert w['Count'][0,0,0,0]==.5
            a=run.coverage(w,c)
            audit.same(a,audit.symbol_panel(packed,terms.reshape(336,4,-1)))
            assert sum(a['n'])==336 and sum(a['credit'])<=a['bound']*336+1.e-10

    def test_direction(self):
        # Rendering the reverse lookup with the query's own decode would fail here.
        ids=np.arange(336*16,dtype='u2').reshape(-1,16)
        good=ids.copy()
        good[4,1]+=1
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            values=np.zeros((336,512),dtype='<f2')
            values[np.arange(336),np.arange(336)%4]=1
            values[0]=values[1]
            x=values.reshape(42,2,4,512).astype(float)
            sim=x@x[:,::-1].swapaxes(-1,-2)
            v=run.votes(sim)
            wire=np.tile(values.view('u1'),(3,1))
            for name in arc.SEARCH:
                np.savez(folder/(name+'.npz'),intact=sim,neutral=sim,scramble=sim,wire=wire,
                         center=np.zeros(512))
                np.savez(folder/(name+'-replay.npz'),votes=v.reshape(1,336,4))
                np.savez(folder/(name+'-read.npz'),decoded=good)
            result=run.neighbors({303:folder},ids)
            audit.same(audit.animal({303:folder},ids,{}),result)
            assert result['Both']['joint']==result['Both']['intact']

    def test_reproduction(self):
        z=deepcopy(arc.KNOWN)
        assert arc.verdict(z)['decision']=='success'
        z['middle'][-1]+=1
        assert arc.verdict(z)['decision']=='negative'


if __name__=='__main__':
    unittest.main()
