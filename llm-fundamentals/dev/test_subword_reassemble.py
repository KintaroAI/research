"""Portable F390 degeneracy, orientation and window checks."""
import numpy as np
import audit390
import reassemble_probe as task


def main():
    task.controls()
    rng=np.random.default_rng(390)
    rank=rng.permuted(np.tile(np.arange(8,dtype='u1'),(35,1)),axis=1)
    text=np.tile(np.arange(288),(35,1))
    for gap,offset in [(0,80),(16,24)]:
        y=task.panel(text,rank,gap)
        for i in range(35):
            for j,k in enumerate(rank[i]):
                start=offset+(16+gap)*int(k)
                np.testing.assert_array_equal(y[i,j],np.arange(start,start+16))
    a=dict(rank=rank)
    for key,c in [('child',task.PAIRS),('low',task.PAIRS),('high',task.QUADS)]:
        x=rng.integers(-1000,1001,size=(35,len(c)),dtype='i4')
        x[0]=0
        x[1]=(np.diff(rank[1,c].astype(int),axis=1)==1).all(1)
        a[key]=x
    raw=task.solve(a['child'],a['low'],a['high'])
    np.testing.assert_array_equal(audit390.solve(a),raw)
    assert raw[0,:5,-1].all() and not raw[1,:5,-1].any()
    assert (raw[0,:5,:8]==np.arange(8)).all()
    assert (raw[1,:5,:8]==rank[1].argsort()).all()
    print('Passed catalog, decision, mixed reorder, ties and independent scoring')


if __name__=='__main__':
    assert __debug__
    main()
