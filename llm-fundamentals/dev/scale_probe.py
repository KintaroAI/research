"""F339. Exact fractional recall with no label-based exclusions."""
import numpy as np
from beam_probe import membership
from breadth_probe import interval


def truth(q,bank):
    # A compact reference consists of one cutoff per row. All overlaps use
    # scores of the ACTUALLY selected leaves and this cutoff, including ties.
    cut=np.empty((len(q),2),'f8')
    for start in range(0,len(q),32):
        i=slice(start,start+32)
        sim=q[i]@bank.T
        at=np.partition(sim,-10,axis=1)[:,-10,None]
        count=(sim>at+1e-9).sum(1)
        size=(np.abs(sim-at)<=1e-9).sum(1)
        cut[i,0]=at[:,0]
        cut[i,1]=(10-count)/size
    assert ((cut[:,1]>0)&(cut[:,1]<=1)).all()
    return cut


def word_masks(source,markers):
    # A 32-bit mask saves recomputing membership over raw text for each budget.
    flags=np.zeros(10000,'u4')
    flags[markers.ravel()]=np.left_shift(np.uint32(1),np.arange(32,dtype='u4'))
    return np.bitwise_or.reduce(flags[source],axis=1)


def scores(words,masks,selected,sim,reference):
    marker=np.left_shift(np.uint32(1),words.astype('u4'))[:,None]
    family=np.left_shift(np.uint32(15),(words//4*4).astype('u4'))[:,None]
    labels=masks[selected]
    exact=(labels&marker)!=0
    related=((labels&family)!=0)&~exact
    gap=sim-reference[:,:1]
    ideal=np.where(gap>1e-9,1.,np.where(np.abs(gap)<=1e-9,reference[:,1:],0.))
    picked=membership(sim)
    assert (ideal.sum(1)<=10+1e-8).all()
    return np.column_stack([np.minimum(ideal,picked).sum(1),(picked*exact).sum(1),
                            (picked*related).sum(1)])/10


def report(rows):
    assert rows.shape==(768,3) and (rows>=0).all() and (rows<=1+1e-9).all()
    return dict(**interval(rows[:,0].reshape(48,16)),groups=rows[:,0].reshape(96,8).mean(0).tolist(),
                literal=float(rows[:,1].mean()),related=float(rows[:,2].mean()))


def judge(ours,order,sample):
    gaps={k:interval((ours-value).reshape(48,16)) for k,value in (
        ('half',.5),('ordered',order),('sample',sample))}
    def ok(f):
        return f(gaps['half'])>=-1e-12 and min(f(gaps[j]) for j in ('ordered','sample'))>0
    point=ok(lambda v:v['estimate']) and sample<.01
    bounds=ok(lambda v:v['ci95'][0])
    return dict(decision='negative' if not point else 'success' if bounds else 'inconclusive',gaps=gaps)


def controls():
    markers=np.arange(1,33).reshape(8,4)
    ids=np.array([[1],[4],[5],[30],[32],[19],[18],[31],[1],[5],[6],[8]])
    mask=word_masks(ids,markers)
    x=np.array([0,31])
    s=scores(x,mask,np.tile(np.arange(12),(2,1)),np.ones((2,12)),np.tile([1.,10/12],(2,1)))
    np.testing.assert_allclose(s,[[1.,2/12,1/12],[1.,1/12,2/12]])
    yes=np.ones(768)
    assert judge(yes,yes*0,.005)['decision']=='success'
    assert judge(yes,yes*0,.01)['decision']=='negative'
    assert judge(yes,yes,.005)['decision']=='negative'
    assert judge(yes*.49,yes*0,.005)['decision']=='negative'
    assert judge(yes*.5,yes*0,.005)['decision']=='success'
