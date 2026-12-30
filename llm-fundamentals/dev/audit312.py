"""F312 CPU audit. Independent assignments, packet arithmetic, flat-row scoring and decisions."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import widerate_data as data

ROW = np.arange(768)
LABEL = ROW%8
CANDIDATES = (16*(ROW//16)+8*(1-(ROW//8)%2))[:,None]+np.arange(8)
CORRECT = CANDIDATES[ROW,LABEL]
RNG = np.random.default_rng(3101)
DRAWS = np.column_stack([RNG.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])


def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            same(a[k],b[k])
    else:
        assert np.shape(a)==np.shape(b)
        np.testing.assert_allclose(a,b,atol=1e-11,rtol=0,equal_nan=False)


def unit(x):
    lengths = np.sqrt((x*x).sum(1))
    assert np.isfinite(lengths).all() and lengths.min()>0
    return x/lengths[:,None]


def verify_packet(x,wire,projection,book,small=False):
    """Read bits independently. Check every assignment against the original input."""
    bits = np.unpackbits(wire,axis=1,bitorder='little')
    if book is None:
        raw = projection[:,:bits.shape[1]].astype(float)
        np.testing.assert_array_equal(bits,(raw.T@x.T).T>=0)
        return unit(bits.astype(float)-.5),bits
    codes = bits.reshape(len(x),-1,12) @ (1<<np.arange(12))
    columns = []
    assert len(book)==codes.shape[1]
    for j,table in enumerate(book.astype(float)):
        a = x.reshape(len(x),len(book),-1)[:,j]
        if small:
            # Direct squared distances at preflight, including equal centers.
            best = ((a[:,None]-table)**2).sum(2).argmin(1)
        else:
            # ||a||² drops out of the minimization. Chunk to bound audit memory.
            bias = np.einsum('ij,ij->i',table,table)[:,None]
            best = np.concatenate([(bias-2*(table@part.T)).argmin(0)
                                   for part in np.array_split(a,12)])
        np.testing.assert_array_equal(best,codes[:,j])
        columns.append(table[codes[:,j]])
    return unit(np.column_stack(columns)),codes


def similarities(x):
    z = x.reshape(2,768,-1)
    return np.einsum('bnd,bnkd->bnk',z,z[:,CANDIDATES])


def metrics(y,ids,fit):
    """Use Hamming distance on signs. Compute nonmatching terms by subtraction."""
    fields = ids.reshape(2,768,-1)
    same_id = fields[:,:,None,:]==fields[:,CANDIDATES]
    if not fit:
        return dict(Sketch=-(~same_id).sum(-1))
    z = y.reshape(2,768,ids.shape[1],-1)
    partial = np.einsum('bnfd,bnkfd->bnkf',z,z[:,CANDIDATES])
    sim = similarities(y)
    same(sim,partial.sum(-1))
    return dict(Fit=sim,Count=same_id.sum(-1),Different=sim-(same_id*partial).sum(-1))


def interval(x):
    g = x.reshape(48,-1).sum(1)/(x.size//48)
    sample = g[DRAWS].mean(1)
    return dict(estimate=float(x.mean()),episodes=g.tolist(),
                ci95=np.percentile(sample,[2.5,97.5]).tolist())


def voting(s):
    assert s.shape==(2,768,8) and np.isfinite(s).all()
    best = s.max(-1,keepdims=True)-s<=1e-9
    return best/best.sum(-1,keepdims=True)


def assess(s,full,exact,count):
    w = voting(s)
    hit = w[:,ROW,LABEL]
    rec = {}
    for g,panel in enumerate(data.PANELS):
        i = hit[g]
        r = rec[panel] = dict(**interval(i),
                              directions=[float(i[ROW//8%2==j].mean()) for j in range(2)],
                              families=[float(i[j::8].mean()) for j in range(8)],
                              ties=int(((w[g]>0).sum(-1)>1).sum()),
                              vote_overlap=float(1-.5*np.abs(w[g]-full[g]).sum(-1).mean()))
        if count:
            target = s[g,ROW,LABEL]>0
            active = s[g].any(-1)
            bound = np.where(target,1.,np.where(active,0.,.125))
            assert (i<=bound).all()
            r['coverage'] = dict(target=int(target.sum()),distractors=int((active&~target).sum()),
                                 none=int((~active).sum()),bound=float(bound.mean()))
    joint = hit[0]*exact[CORRECT]
    uniform = exact[CORRECT]/8
    rec.update(joint=interval(joint),uniform=interval(uniform),over_uniform=interval(joint-uniform))
    return rec,hit,joint


def paired(scores):
    tables = {}
    for name,(hit,joint) in scores.items():
        z = tables[name] = dict(full=interval(hit[0]-scores['Full'][0][0]),
                                neutral=interval(hit[0]-hit[1]),
                                full_joint=interval(joint-scores['Full'][1]))
        if name.startswith('Fit'):
            for policy in ('Count','Sketch','Different'):
                z[policy] = interval(hit[0]-scores[name.replace('Fit',policy)][0][0])
    return tables


def stats(packet):
    c = Counter(map(bytes,packet))
    return dict(unique=len(c),extra=sum(n-1 for n in c.values()),
                pairs=sum(n*(n-1)//2 for n in c.values()),largest=max(c.values()),
                share=max(c.values())/len(packet))


def inspect(f286,f310,out,result):
    source = data.panel(f310)
    projection = np.random.default_rng(2864).normal(size=(512,384)).astype('<f4')
    np.testing.assert_array_equal(projection,data.projection(f286))
    physical = {}
    for name in ('Synopsis','Next','Both','Adjacent','Protected'):
        with np.load(f310/(name+'.npz')) as f:
            raw = f['wire'][:1536]
            x = unit(raw.view('<f2').astype(float)-f['center'])
            exact = (f['decoded']==source).reshape(768,16).all(1)
            sim = similarities(x)
            same(sim,f['sim'][:2].reshape(sim.shape))
        full = voting(sim)
        baseline,a,b = assess(sim,full,exact,False)
        scores = {'Full':(a,b)}
        views = {'Full':baseline}
        files = dict(Full=dict(intact=stats(raw[:768]),neutral=stats(raw[768:])))
        for width in (3,12,48):
            for method in (('Fit','Sketch') if name in ('Synopsis','Next') else ('Sketch',)):
                tag = method+str(width)
                path = out/f'{name}-{tag}.bin'
                physical[path.name] = digest(path)
                packet = np.fromfile(path,dtype='u1').reshape(1536,width)
                fit = method=='Fit'
                book = data.book(f286,name,width) if fit else None
                y,ids = verify_packet(x,packet,projection,book)
                files[tag] = dict(bytes_per_key=width,bytes=path.stat().st_size,one_panel=768*width,
                                  dictionary=4194304 if fit else 0,projection=0 if fit else 16384*width,
                                  center=4096,intact=stats(packet[:768]),neutral=stats(packet[768:]))
                for policy,s in metrics(y,ids,fit).items():
                    k = policy+str(width)
                    rec,h,j = assess(s,full,exact,policy=='Count')
                    scores[k] = h,j
                    views[k] = rec
        pairs = paired(scores)
        same(views,result['views'][name])
        same(files,result['storage'][name])
        same(pairs,result['paired'][name])
        if name=='Synopsis':
            hit = scores['Fit48'][0]
            level = interval(hit[0])
            tests = dict(rate=level['estimate']>=.25,chance=level['ci95'][0]>.125,
                         neutral=interval(hit[0]-hit[1])['ci95'][0]>0,
                         literal=interval(hit[0]-scores['Count48'][0][0])['ci95'][0]>0,
                         retained=interval(hit[0]-scores['Full'][0][0])['ci95'][0]>-.05)
            assert tests==result['checks'] and result['primary']=='Synopsis/Fit48'
            assert result['decision']==('success' if all(tests.values()) else 'negative')
    assert physical==result['raw'] and len(physical)==21


def audit(out,f286,f310):
    setup = load(out/'setup.json')
    spec = load(data.SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    for o,g in zip(setup.pop('observations'),gates,strict=True):
        assert (o['group'],o['metric'],o['value'])==(g['group'],g['metric'],0)
        assert o['count']>=g['min_count']
    assert data.bind(f286,f310)==setup
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    inspect(f286,f310,out,result)
    print('F312 independent recount passed.',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    audit(*map(Path,sys.argv[1:]))
