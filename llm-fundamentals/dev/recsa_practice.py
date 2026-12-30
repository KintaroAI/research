"""F446. Paired interruption practice with the same answer, filler and rate."""
import numpy as np

COUNT = 32768
SIZE = 4097
OFFSET = 130_000_000
STEPS = (0,512,2048,8192,16384,COUNT)


def schedule(source,n):
    rng = np.random.default_rng(4461)
    a,b = rng.permutation(source[:COUNT]).T
    start = OFFSET+SIZE*rng.permutation((n-OFFSET)//SIZE)[:COUNT]
    assert len(start)==COUNT
    span = b-a+256
    assert np.all((b-a>=58)&(b-a<=368))
    gap = rng.integers(128,3073,size=COUNT)
    left = rng.integers(0,SIZE-span-gap+1)
    cut = rng.integers(a+24,b-24+1)
    target = left+gap+128+b-a
    step = np.arange(1,COUNT+1)
    lr = .00004*np.minimum(step/512,1)*np.minimum(1,.01+.99*(COUNT-step)/6144)
    return dict(a=a,b=b,start=start,left=left,gap=gap,cut=cut,target=target,rate=lr)


def reference(text,plan,i):
    a,b,start,left,gap,cut,target = [plan[k][i] for k in ('a','b','start','left','gap','cut','target')]
    filler = text[start:start+SIZE-256-(b-a)]
    lead,mid,end = np.split(filler,[left,left+gap])
    before = text[a-128:cut]
    after = text[cut:b+128]
    assert target==left+gap+len(before)+b-cut
    assert 24<=cut-a and 24<=b-cut and 128<=gap<=3072
    return np.r_[lead,mid,before,after,end],np.r_[lead,before,mid,after,end]


def batch(text,plan,check=False):
    """Map each destination index to a source. No deliberate name substitutions."""
    a,b,start,left,gap,cut,target = [plan[k] for k in ('a','b','start','left','gap','cut','target')]
    z = np.arange(SIZE)
    rows = np.empty((2,len(a),SIZE),dtype=np.uint16)
    assert (0<target).all() and (target<SIZE-1).all()
    assert np.all(a>=128) and np.all(b+128<OFFSET)
    for i in range(0,len(a),128):
        sl = slice(i,i+128)
        def col(v):
            return v[sl,None]
        filler = col(start)+z
        block = col(a-128)+z-col(left)
        intact = np.where(z<col(left+gap),filler,block-col(gap))
        changed = np.where(z<col(left),filler,
                     np.where(block<col(cut),block,
                       np.where(block<col(cut+gap),filler-col(cut-a+128),block-col(gap))))
        for k,ids in enumerate([intact,changed]):
            idx = np.where(z<col(left+gap+b-a+256),ids,filler-col(b-a+256))
            np.testing.assert_array_equal(np.take_along_axis(idx,col(target),1),col(b))
            rows[k,sl] = text[idx]
        if check:
            for j in range(i,min(i+128,len(a))):
                ref = reference(text,plan,j)
                assert np.array_equal(rows[:,j],ref)
            np.testing.assert_array_equal(np.sort(rows[0,sl]),np.sort(rows[1,sl]))
    return rows
