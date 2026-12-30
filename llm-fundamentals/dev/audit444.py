"""F444. Recount traversal, work, wins and paired decisions without torch."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load


def walk(k,q,arm,seed):
    # Recursive reference. Build only explored nodes, use full sorting on splits.
    k = k.astype('f8')
    order = np.arange(len(k))
    if arm=='Shuffle':
        np.random.default_rng(seed).shuffle(order)
    beam = [(0,order)]
    cost = 0
    for _ in range((len(k)-1).bit_length()):
        nodes = []
        for i,ids in beam:
            x = k[ids]
            if len(ids)>1 and arm=='Group':
                def far(y):
                    return x[np.square(x-y).sum(1).argmax()]
                a = far(x.mean(0))
                ranking = x@(a-far(a))
                mask = np.zeros(len(ids),bool)
                mask[np.argsort(ranking,kind='stable')[:len(ids)//2]] = True
                parts = [ids[mask],ids[~mask]]
            elif len(ids)>1:
                parts = [ids[:len(ids)//2],ids[len(ids)//2:]]
            else:
                parts = [ids]
            for j,child in enumerate(parts):
                z = k[child].sum(0)
                if len(child)>1:
                    z /= max(np.linalg.norm(z),1.e-12)
                nodes.append((-float(z@q),2*i+j,child))
        cost += len(nodes)
        beam = [(i,v) for _,i,v in sorted(nodes,key=lambda r:r[:2])[:8]]
    return np.array([v[0] for _,v in beam]),cost


def main(out,f441):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json')
    assert result['raw']==digest(out/'outputs.npz')
    assert result['setup']==digest(out/'setup.json')
    assert load(out/'setup.json')['f441']==digest(f441/'verified.json')
    raw,old = [dict(np.load(x/'outputs.npz')) for x in [out,f441]]
    sample = np.random.default_rng(4412).integers(128,size=(5000,128))
    for case,name in enumerate(('Lead4096','Gap4096','Lead16384','Gap16384')):
        p = name+'_'
        addr = old[p+'positions']
        cue = old[p+'cue']
        bounds = old[p+'borders']
        start = old[p+'Learned_index']
        summary = {}
        for arm in ('Scan','Time','Shuffle','Group'):
            if arm=='Scan':
                pick,costs,scores = start,np.diff(bounds),old[p+'Learned_scores']
            else:
                a = p+arm+'_'
                pick,costs,scores = [raw[a+k] for k in ('index','cost','scores')]
                for i,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
                    idx,c = walk(raw[p+'keys'][lo:hi],raw[p+'queries'][i],arm,4441+128*case+i)
                    np.testing.assert_array_equal(pick[i],idx+lo)
                    assert c==costs[i]
                assert (raw[a+'parents']==addr[pick[:,0],None,None,None,None]//8).any(-1).all()
                same = addr[pick[:,0]]//8==addr[start[:,0]]//8
                np.testing.assert_array_equal(scores[same],old[p+'Learned_scores'][same])
            win = ((scores[:,0,0]>scores[:,0,1])&(scores[:,1,1]>scores[:,1,0])).astype(int)
            hit = addr[pick]//8==cue[:,None]//8
            summary[arm] = dict(hits=hit[:,0].astype(int),wins=win)
            assert result[name][arm]==dict(hits=hit[:,0].sum(),wins=win.sum(),
                    work=costs.sum(),eight=hit.any(1).sum(),agreement=(pick[:,0]==start[:,0]).sum())
        for arm in ('Scan','Time','Shuffle'):
            for key,v in summary['Group'].items():
                delta = v-summary[arm][key]
                assert result[name]['change'][arm][key]==[delta.sum(),
                        *np.quantile(delta[sample].sum(1),[.025,.975])]
    gap,lead = result['Gap16384'],result['Lead16384']
    g,s = gap['Group'],gap['Scan']
    scan = (g['hits']*5>=s['hits']*4 and g['wins']*4>=s['wins']*3 and
            g['work']*4<=s['work'] and lead['Group']['wins']*10>=lead['Scan']['wins']*9)
    grouping = 'success'
    for arm in ('Time','Shuffle'):
        if g['hits']<gap[arm]['hits']+5 or g['wins']<gap[arm]['wins']:
            grouping = 'negative'
        elif grouping=='success' and gap['change'][arm]['hits'][1]<=0:
            grouping = 'inconclusive'
    assert result['decision']==dict(scan='success' if scan else 'negative',grouping=grouping)
    print('F444 independent CPU reconstruction passed')


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[-1]))
