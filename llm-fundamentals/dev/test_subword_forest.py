"""Preflight for the immutable balanced forest."""
from types import SimpleNamespace
import unittest
import numpy as np

import forest_runs as runs
import forest_probe as probe


def schedule():
    stack=()
    events=[]
    for i in range(1,257):
        n=i&-i
        for h in range(n.bit_length()):
            size=384<<h
            stop=384*i
            v=SimpleNamespace(start=stop-size,end=stop,size=size)
            stack=runs.publish(stack,v,h>0)
            assert runs.layout([j.size for j in stack])==stop
            for width in runs.WIDTHS:
                sizes=[j.size for j in stack]
                layers,leaves=runs.counts(sizes,width)
                assert sum(layers)<=2*len(layers)*width+2*len(sizes) and leaves==3*width
            events.append((i,v.start,size))
            if i==256 and h==0:
                assert tuple(j.size for j in stack)==runs.PRIMARY
        assert [j.size//384 for j in stack]==[1<<e for e in reversed(range(9)) if (1<<e)&i]
    assert len(events)==511
    return events


def delayed():
    # Enter an unequal forest one level late. First batch loses the competition.
    q=np.ones((1,512))/np.sqrt(512)
    source=np.repeat(-q,1152,axis=0)
    source[768:]=q
    a,b,c=[runs.sealed(i,source[i:i+384]) for i in range(0,len(source),384)]
    earlier=runs.join(a,b)
    assert earlier.local_bytes==6160
    assert earlier.children==(a,b)
    earlier.validate()
    with np.testing.assert_raises(AssertionError):
        runs.join(a,c)
    with np.testing.assert_raises(AssertionError):
        runs.publish((a,),c,False)
    with np.testing.assert_raises(ValueError):
        a.order[0,0]=100
    slots,packed=runs.flatten((earlier,c))
    sizes=(768,384)
    for parents in (packed,np.packbits(packed>=0,axis=1,bitorder='little')):
        path,found=runs.search(q,sizes,slots,parents,1)
        assert np.all(found>=768)
        np.testing.assert_array_equal(path[0,:6],[4,5,8,9,12,13])
        _,all_ids=runs.search(q,sizes,slots,parents,512)
        np.testing.assert_array_equal(np.sort(all_ids[0]),np.arange(1152))
    _,missing=runs.search(q,sizes,slots,-packed,1)
    np.testing.assert_array_equal(missing[0],np.arange(3))
    assert np.all(source[missing[0]]@q.T<0)
    return 1152


def bounds():
    assert [probe.cost(runs.PRIMARY,b,1024)['total'] for b in runs.WIDTHS]==[234,430,794]
    probe.scale_probe.controls()
    full=np.ones(768)
    rows=dict(Order=full*.1,Grouped=full,Join=full*.7,Regroup=full*.9)
    assert probe.screen(rows,430)['decision']=='success'
    assert probe.screen(rows,431)['decision']=='negative'
    assert probe.screen(dict(rows,Regroup=full*.89),430)['decision']=='negative'
    assert probe.screen(dict(rows,Regroup=full*.7),430)['decision']=='negative'
    changed=np.repeat([.82,1.],384)
    assert probe.screen(dict(rows,Regroup=changed),430)['decision']=='inconclusive'


class Forest(unittest.TestCase):
    def test_all_publishes(self):
        schedule()

    def test_unequal_runs(self):
        delayed()

    def test_screen_and_budgets(self):
        bounds()


if __name__=='__main__':
    unittest.main()
