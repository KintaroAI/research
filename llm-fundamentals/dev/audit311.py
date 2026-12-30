"""Independent F311 CPU recount. Shared code is limited to frozen identities and file handling."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

import recheck_archive as arc
from recheck_archive import ARMS, BANDS, CODES, SEARCH, digest, load


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    else:
        assert np.shape(a)==np.shape(b)
        np.testing.assert_allclose(a,b,atol=1e-9,rtol=0,equal_nan=False)


def overlap(train,queries,size=1<<20):
    """Scan each width independently. Index the four IDs at each end.
    Require complete byte equality after filtering and retain chunk-crossing windows.
    """
    _,width = queries.shape
    assert train.dtype==queries.dtype==np.dtype('<u2') and width>=8
    wanted = set(map(bytes,queries))
    def index(rows):
        a = rows[:,:4].view('<u8').ravel()
        b = rows[:,-4:].view('<u8').ravel()
        return ((a*np.uint64(0x1d872b41bfdccb43))^(b*np.uint64(0x3df75b11a2fe74ef)))>>45
    keep = np.zeros(1<<19,dtype=bool)
    keep[index(queries)] = True
    found = set()
    windows = np.lib.stride_tricks.sliding_window_view(train,width)
    for i in range(0,len(windows),size):
        part = windows[i:i+size]
        found.update(wanted.intersection(map(bytes,part[keep[index(part)]])))
    return np.array([bytes(row) in found for row in queries])


def drawn(train,queries,starts):
    choices = set(map(bytes,queries))
    found = set()
    for base in np.array_split(starts.ravel(),100):
        examples = train[base[:,None]+np.arange(8)]
        found.update(choices.intersection(map(bytes,examples)))
    return np.array([bytes(row) in found for row in queries])


def membership(paths,stored,train,observed):
    rows={}
    for name,n,k in (('windows',259,'Mean'),('short',263,'Mean'),('long',279,'Copied'),('animals',290,'panel')):
        with np.load(paths[n]/(k+'.npz')) as f:
            rows[name] = (f['ids'][0] if n==290 else f['ids']).astype('<u2')
    for name,q in rows.items():
        np.testing.assert_array_equal(overlap(train,q),stored[name],strict=True)
    totals={k:int(stored[k].sum()) for k in rows}
    observed['in_train']=list(totals.values())
    results={}
    sampled=[]
    for n,models in ARMS.items():
        with np.load(paths[n]/(models[0]+'-updates.npz')) as f:
            pulled = drawn(train,rows['windows'],f['starts'])
        np.testing.assert_array_equal(pulled,stored['sampled'+str(n)],strict=True)
        sampled.append(int(pulled.sum()))
        assert stored['windows'][pulled].all()
        label = stored['windows'].astype('i4')+pulled
        for k in models:
            with np.load(paths[n]/(k+'.npz')) as f:
                np.testing.assert_array_equal(rows['windows'],f['ids'])
                errors = np.count_nonzero(f['pred'][0]!=f['ids'],axis=1)
            rec = results[k] = {}
            for j,name in enumerate(('absent','present_only','sampled','total')):
                miss = errors if j==3 else errors[label==j]
                rec[name] = dict(n=len(miss),tokens=8*len(miss),correct=int(8*len(miss)-miss.sum()),
                                 exact=int(len(miss)-np.count_nonzero(miss)))
    observed.update(sampled=sampled,
                    absent_whole=[results[k]['absent']['exact'] for k in ('Mean','G1','G2','G4')],
                    absent_G4_tokens=results['G4']['absent']['correct'],
                    G1_exact=[results['G1'][k]['exact'] for k in ('sampled','total')])
    return totals,results,rows


def witnesses(ids,packet):
    groups=defaultdict(list)
    side=ids.shape[1]//2
    for j,row in enumerate(ids):
        groups[tuple(row[:side])].append(j)
    total=left=right=0
    for rows in groups.values():
        if len(rows)<2:
            continue
        for j,i in enumerate(rows[1:],1):
            prior=rows[:j]
            valid=(ids[prior,side:]!=ids[i,side:]).any(1)
            equal=(packet[prior]==packet[i]).reshape(j,2,-1).all(2)
            total+=int(valid.sum())
            left+=int((equal[:,0]&valid).sum())
            right+=int((equal[:,1]&valid).sum())
    return dict(pairs=total,first=left,second=right)


def swaps(paths,observed):
    prefix,summary={},{}
    observed['splice']=[]
    for n,key in ((263,'Mean'),(263,'Vector'),(279,'Trained')):
        with np.load(paths[n]/(key+'.npz')) as f:
            x,y=f['ids'],f['pred'][-1]
            if n==263:
                prefix[key]={str(d):witnesses(x.reshape(-1,d),f['wire'+str(j)])
                             for j,d in enumerate((8,16,32,64))}
        # Score the complementary second-slot replacement from the donor row.
        count,width=x.shape
        own=np.arange(count)
        partner=(own+count//2)%count
        rec=summary[key]={}
        for category,target in [('intact',x),('original',x),('decoded',y[0])]:
            if category=='intact':
                bad=y[0]!=target
            else:
                pred=y[3,partner]
                mid=width//2
                bad=np.column_stack([pred[:,:mid]!=target[partner,:mid],pred[:,mid:]!=target[:,mid:]])
                np.testing.assert_array_equal(pred,y[2])
            r=rec[category]=dict(n=count,tokens=x.size,correct=int(x.size-bad.sum()),
                                 exact=int(count-bad.any(1).sum()))
            if category!='intact':
                r['halves']=(x.size//2-bad.reshape(count,2,-1).sum((0,2))).tolist()
        observed['splice'].append([rec['original']['correct'],rec['decoded']['correct']])
    return summary,prefix


def delta(x,p,q,freq):
    def bins(v):
        miss,repaired,lost,right=np.bincount(v.ravel(),minlength=4).tolist()
        return dict(n=v.size,before=lost+right,after=repaired+right,lost=lost,fixed=repaired,
                    wrong=miss,right=right)
    a,b=x==p,x==q
    full=2*a+b
    values=freq[x]
    row=dict(all=bins(full),whole=bins(2*a.all(1)+b.all(1)))
    for band,lo,hi in zip(BANDS,[0,1000,10000],[1000,10000,max(freq)+1],strict=True):
        row[band]=bins(full[(values>=lo)&(values<hi)])
    return row


def changes(paths,rows,freq,observed):
    with np.load(paths[279]/'Copied.npz') as a,np.load(paths[279]/'Trained.npz') as b:
        early,late=a['pred'][3,0],b['pred']
    with np.load(paths[294]/'trace.npz') as f:
        position = f['RootTop'].reshape(-1,4,64).mean(-1).argmin(-1)
        opened = late[5,0].copy().reshape(-1,4,64)
        opened[np.arange(len(opened)),position]=f['RootProbReads'][:,0]
    result={}
    for k,y in [('Trained64',late[3,0]),('Trained256',late[5,0]),('Opened',opened.reshape(early.shape))]:
        result[k]=delta(rows['long'],early,y,freq)
    for name in ('Both','Current'):
        with np.load(paths[289]/(name+'-report.npz')) as f:
            for kind in ('on','nn'):
                result[name+'-'+kind]=delta(rows['short'],f['oo'],f[kind],freq)
    m=result['Trained64'][BANDS[1]]
    c=result['Trained64'][BANDS[2]]
    o=result['Both-on']['whole']
    observed.update(middle=[m['n'],m['before'],m['after'],m['lost'],m['fixed']],
                    common_net=c['after']-c['before'],
                    middle_long=[result[k][BANDS[1]]['after'] for k in ('Trained256','Opened')],
                    old_perfect=[o['before'],o['lost'],o['fixed']])
    return result


def training_pairs(paths,observed):
    vocab=load(paths[257]/'pieces.json')
    marks=[vocab.index((' '+k).encode().hex()) for k in arc.ANIMALS]
    with np.load(paths[281]/'pairs.npz') as f:
        occurrences={}
        for name,d in (('Passage',64),('Next',16),('Synopsis',16)):
            a=f[name].reshape(-1,d)[4096:]
            occurrences[name]=[set(np.flatnonzero(a==m)//d) for m in marks]
    p=occurrences['Passage']
    tables={}
    for name in ('Next','Synopsis'):
        q=occurrences[name]
        tables[name]=[[len(p[i]&q[j+4])+len(q[i]&p[j+4]) for j in range(4)] for i in range(4)]
    observed['Synopsis']=[row[j] for j,row in enumerate(tables['Synopsis'])]
    return tables


def ranking(s):
    assert np.isfinite(s).all()
    top=(s.max(-1,keepdims=True)-s)<=1e-9
    return top/top.sum(-1,keepdims=True)


ROW=np.arange(336)
OTHER=(ROW//8*8+4*((ROW//4+1)%2))[:,None]+np.arange(4)
TARGET=OTHER[ROW,ROW%4]


def by_class(values):
    return [float(values[i::4].sum()) for i in range(4)]


def animal(paths,ids,observed):
    results={}
    for name in SEARCH:
        with np.load(paths[303]/(name+'-read.npz')) as f:
            exact=(f['decoded'][TARGET]==ids[TARGET]).all(-1)
        rec=results[name]={}
        with np.load(paths[303]/(name+'.npz')) as f:
            x=f['wire'][:336*3].view('<f2').astype(float)-f['center']
            x/=np.linalg.norm(x,axis=1,keepdims=True)
            for tag,group in zip(('intact','neutral','scramble'),np.split(x,3),strict=True):
                sim=np.einsum('ij,ikj->ik',group,group[OTHER])
                same(sim,f[tag].reshape(336,4))
                correct=ranking(sim)[ROW,ROW%4]
                rec[tag]=by_class(correct)
                if tag=='intact':
                    rec['joint']=by_class(correct*exact)
    observed['Both']=[results['Both'][tag] for tag in ('intact','neutral','scramble')]
    return results


def symbol_panel(wire,terms):
    bits=np.unpackbits(wire,axis=1,bitorder='little').reshape(336,-1,12)
    fields=bits@(2**np.arange(12))
    equal=fields[:,None,:]==fields[OTHER]
    overlap=equal.sum(-1)
    full=ranking(terms.sum(-1))
    remainder=ranking((terms*(~equal)).sum(-1))
    count=ranking(overlap)
    classes=np.where(overlap[ROW,ROW%4]>0,0,np.where(overlap.any(-1),1,2))
    def hits(x):
        return x[ROW,ROW%4]
    totals=np.bincount(classes,minlength=3).tolist()
    credits=np.bincount(classes,weights=hits(count),minlength=3).tolist()
    limits=np.choose(classes,[1.,0.,.25])
    assert np.all(hits(count)<=limits)
    return dict(n=totals,credit=credits,cases_by_family=[by_class(classes==j) for j in range(3)],
                by_family=dict(Cosine=by_class(hits(full)),Different=by_class(hits(remainder)),
                               Count=by_class(hits(count))),bound=float(limits.mean()),
                changed=int((full!=remainder).any(-1).sum()))


def symbols(paths,observed):
    rows={}
    for key in CODES:
        with np.load(paths[290]/(key+'.npz')) as a, np.load(paths[306]/(key+'.npz')) as b:
            wire=a['wire'][:672]
            terms=b['terms'].reshape(672,4,-1)
            rows[key]={tag:symbol_panel(wire[i:i+336],terms[i:i+336])
                       for tag,i in [('intact',0),('neutral',336)]}
    primary=rows['Synopsis48']['intact']
    observed.update(coverage=primary['n'],credit=primary['credit'],changed=primary['changed'])
    return rows


def audit(out,paths):
    cfg=arc.bind(paths)
    data=load(out/'verified.json')
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    setup=load(out/'setup.json')
    observations=setup.pop('observations')
    assert cfg==setup and len(observations)==6
    spec=load(arc.SPEC)
    for o,g in zip(observations,spec['input']+spec['control']+spec['measurement'],strict=True):
        assert (o['group'],o['metric'],o['value'])==(g['group'],g['metric'],0)
        assert o['count']>=g['min_count']
    assert data['raw']=={'membership':digest(out/'membership.npz')}
    train=np.memmap(paths[257]/'train.bin',dtype='<u2',mode='r')
    freq=sum(np.bincount(chunk,minlength=10000) for chunk in np.array_split(train,128))
    same(freq,load(paths[257]/'verified.json')['splits']['train']['frequencies'])
    observed={}
    with np.load(out/'membership.npz') as stored:
        assert set(stored)=={'windows','short','long','animals','sampled259','sampled264'}
        totals,phrases,rows=membership(paths,stored,train,observed)
    swap,prefix=swaps(paths,observed)
    measurements=dict(in_train=totals,phrases=phrases,swaps=swap,prefix=prefix,
                      changes=changes(paths,rows,freq,observed),markers=training_pairs(paths,observed),
                      animals=animal(paths,rows['animals'],observed),literal=symbols(paths,observed))
    checks={k:bool(np.allclose(v,arc.KNOWN[k],atol=1e-9,rtol=0)) for k,v in observed.items()}
    assert checks.keys()==arc.KNOWN.keys()
    assert data['post_hoc'] and checks==data['checks']
    assert data['decision']==('success' if all(checks.values()) else 'negative')
    same(observed,data['observed'])
    for k,v in measurements.items():
        same(v,data[k])
    print('F311 independent CPU recount passed.',data['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2+len(arc.PINS)
    audit(Path(sys.argv[1]),dict(zip(arc.PINS,map(Path,sys.argv[2:]),strict=True)))
