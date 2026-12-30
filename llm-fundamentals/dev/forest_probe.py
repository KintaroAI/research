"""F341. Score search at the occupied prefixes only after all routing decisions."""
import numpy as np

import beam_probe
import scale_probe
from breadth_probe import interval
import forest_runs as runs


def exact(q,bank):
    """Exact cutoffs and top-ten mass in each chronological segment."""
    assert len(bank)==runs.SIZE
    boundaries=np.cumsum((0,*runs.PRIMARY[:-1]))
    cut=np.empty((len(q),2))
    mass=np.zeros(len(boundaries))
    for i in range(0,len(q),32):
        sl=slice(i,i+32)
        sim=q[sl]@bank.T
        thresh=np.partition(sim,-10,axis=1)[:,-10,None]
        above=sim>thresh+1e-9
        ties=np.abs(sim-thresh)<=1e-9
        share=(10-above.sum(1))/ties.sum(1)
        cut[sl]=np.column_stack((thresh[:,0],share))
        weights=above+share[:,None]*ties
        np.testing.assert_allclose(weights.sum(1),10,rtol=0,atol=1e-10)
        mass+=np.add.reduceat(weights.sum(0),boundaries)
    assert np.all(mass>0) and abs(mass.sum()-len(q)*10)<1e-8
    return cut,mass


def cost(sizes,width,packet):
    levels,n=runs.counts(sizes,width)
    m=sum(levels)
    return dict(layers=levels,internal=m,leaves=n,total=m+n,
                messages=packet*m+n*48,order=4*n,dictionary=n*1024)


def compare(ids,sim,cut,mass,labels,masks):
    rows=scale_probe.scores(labels,masks,ids,sim,cut)
    score=scale_probe.report(rows)
    delta=sim-cut[:,:1]
    true=np.where(delta>1e-9,1.,np.where(abs(delta)<=1e-9,cut[:,1:],0.))
    hits=np.minimum(beam_probe.membership(sim),true)
    age=np.searchsorted(np.cumsum(runs.PRIMARY),ids,side='right')
    found=np.bincount(age.ravel(),weights=hits.ravel(),minlength=len(mass))
    np.testing.assert_allclose(found.sum(),10*rows[:,0].sum(),rtol=0,atol=1e-9)
    score.update(recovered=found.tolist(),fraction=(found/mass).tolist())
    return score,rows[:,0]


def screen(rows,work):
    chosen=rows['Regroup']
    margins={'retained':chosen-.9*rows['Grouped'],'joined':chosen-rows['Join'],
             'ordered':chosen-rows['Order']}
    gaps={k:interval(v.reshape(48,16)) for k,v in margins.items()}
    def ok(fn):
        return (fn(gaps['retained'])>=-1e-12 and fn(gaps['joined'])>0 and fn(gaps['ordered'])>0)
    fair=work<=430 and work/runs.SIZE<=.01
    valid=ok(lambda x:x['estimate']) and fair
    bounds=ok(lambda x:x['ci95'][0])
    verdict='negative' if not valid else ('success' if bounds else 'inconclusive')
    return dict(gaps=gaps,fair=fair,point=valid,bounds=bounds,decision=verdict,
                ratio=float(chosen.mean()/rows['Grouped'].mean()))


def construction(events,kind):
    """Logical index payload only. Exclude validation hashes, query staging and work arrays."""
    snapshot=len(events)-8
    assert len(events)==511 and events[snapshot-1]['batch']==256
    def section(rows):
        built=[v for v in rows if kind=='Regroup' or not v['parents']]
        return dict(events=len(rows),merges=sum(bool(v['parents']) for v in rows),
                    encoded=sum(v['n'] for v in built),
                    partitions=sum(v['n']//3-1 for v in built),
                    projections=7*sum(v['n']*runs.scale.height(v['n']) for v in built),
                    written=sum(v['written'] for v in rows),peak=max(v['peak'] for v in rows),
                    largest=max(v['written'] for v in rows),live=rows[-1]['live'])
    return dict(before=section(events[:snapshot]),pending=section(events[snapshot:]),
                complete=section(events))
