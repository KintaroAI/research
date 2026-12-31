"""F533 CPU audit by sorted split membership, retained children and whole matched pairs."""
import sys
from pathlib import Path
import numpy as np
import torch
import audit519_search as partition
from audit529 import pool,traverse
from subword_common import digest,load,HERE

eq = np.testing.assert_array_equal
IX = np.random.default_rng(5331).choice(192,size=(5000,192))
STYLES = ('Raw','Key')


def memberships(k,i):
    keys,layers,storage = partition.rebuild(k,'G',i)
    path = []
    for groups,links in layers:
        edges = np.array([(m[0],m[1] if len(m)==2 else -1) for m in links],dtype=np.int64)
        vectors = np.stack([keys[g].sum(0) for g in groups])
        many = np.array([len(g)>1 for g in groups])
        vectors[many] /= np.maximum(1.e-12,np.linalg.norm(vectors[many],axis=1,keepdims=True))
        path.append((edges,vectors))
    order = np.concatenate(layers[-1][0])
    return path,order,[storage[3]-len(k),storage[3],sum(storage[:3]),len(k)-2]


def check_trees(a,f528,f529):
    state = torch.load(f529/'Residual-4096.pt',map_location='cpu',weights_only=True)
    with np.load(f528/'outputs.npz') as source:
        for key in ('positions','borders'):
            eq(a[key],source[key])
        for s in STYLES:
            for m,orig in [('Mean','HardGroup'),('Scan','HardFull')]:
                eq(a[m+s+'_idx'],source[orig+s])
                for key in ('_slots','_first','_scores'):
                    eq(a[m+s+key],source[orig+s+key])
        for name in ('Oracle','Age4'):
            for key in ('_slots','_first','_scores'):
                eq(a[name+key],source[name+key])
        k,q,scalar = source['Hard_keys'],source['Hard_queries'],source['value']
    for i,query in enumerate(q):
        l,r = a['borders'][i:i+2]
        path,order,price = memberships(k[l:r],i)
        eq(a['layout'][i],price)
        representations = pool(path,state)
        for m in ('Mean','Residual','Damaged'):
            vectors = [v for _,v in path] if m=='Mean' else representations
            ids,work = traverse(path,order,vectors,query,m=='Damaged')
            eq(a[m+'Raw_idx'][i],ids+l)
            assert work==a[m+'_work'][i]
            extra = [(float(k[j].astype(float)@query)/.07+scalar[j],int(j)) for j in ids+l]
            eq(a[m+'Key_idx'][i],[j for _,j in sorted(extra,key=lambda z:-z[0])])
    return sum(v.numel() for v in state.values())


def triple(mask):
    return [m.sum() for m in (mask,mask[::2],mask[1::2])]


def paired(x,y):
    delta = x.astype(int)-y
    e,l = delta[::2],delta[1::2]
    def ci(v):
        return [v.sum(),*np.quantile(v[IX].sum(1),(.025,.975))]
    return dict(total=ci(l+e),early=ci(e),later=ci(l),difference=ci(e-l),
                same=triple(x&y),added=triple(delta==1),lost=triple(delta==-1))


def solved(z):
    return (z[:,0,0]>z[:,0,1])&(z[:,1,1]>z[:,1,0])


def outcomes(a,r):
    labels = {}
    served = solved(a['Oracle_scores'])
    for label,row in r['rows'].items():
        v = labels[label] = {}
        if label not in ('Age4','Oracle'):
            ids = a[label+'_idx']
            pos = a['positions'][ids]
            exact = pos==a['cue'][:,None]
            right = pos-pos%8==(a['cue']-a['cue']%8)[:,None]
            found = right[:,0]
            seen = np.max(right,axis=1)
            v.update(eight=seen,first_hit=found,exact=exact[:,0],oracle_hit=found&served,
                     oracle_beam=seen&served,scan_leaf=(ids==a['Scan'+label[-3:]+'_idx'][:,:1]).any(1))
        if not label.startswith('Damaged'):
            v['wins'] = solved(a[label+'_scores'])
            v['first'] = a[label+'_first']==a['tgt']
            v['both'] = np.all(v['first'],axis=1)
            if label not in ('Age4','Oracle'):
                v.update(miss_win=v['wins']&~found,unused=found&~v['wins'])
                for suffix in ('_scores','_first'):
                    eq(a[label+suffix][found],a['Oracle'+suffix][found])
    for name,values in labels.items():
        expected = {k:triple(v) for k,v in values.items()}
        if name.startswith(('Residual','Mean')):
            for k in ('first_hit','wins','both'):
                expected['same_scan_'+k] = triple(values[k]&labels['Scan'+name[-3:]][k])
        assert expected==r['rows'][name]
    costs = {k:a[k+'_work'].sum() for k in ('Mean','Residual','Damaged')}
    costs['Scan'] = len(a['positions'])
    assert r['work']==costs
    for order in STYLES:
        for k in ('eight','first_hit','wins','both'):
            d = paired(labels['Residual'+order][k],labels['Mean'+order][k])
            assert r['change'][order][k]==d
            if k=='both' or order=='Key' and k=='eight':
                continue
            minimum = {'eight':15,'first_hit':10,'wins':8}[k]
            point = (d['total'][0]>=minimum and d['later'][0]>=0
                     and costs['Residual']<=1.02*costs['Mean'])
            outcome = 'negative' if not point else ('success' if d['total'][1]>0 else 'inconclusive')
            assert outcome==r['decision'][order+k]
    for m in ('Mean','Residual'):
        for k in ('wins','both','first_hit'):
            assert paired(labels[m+'Key'][k],labels[m+'Raw'][k])==r['change'][m+'Correction'][k]


@torch.no_grad()
def main(out,root):
    torch.set_num_threads(1)
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert digest(out/'outputs.npz')==r['raw']
    for m,h in cfg['code'].items():
        assert h==digest(HERE/(m+'.py'))
    f528,f529 = root/'exp_00528/001_openings',root/'exp_00529/001_branch'
    for f,n in [(f528,528),(f529,529)]:
        assert digest(f/'verified.json')==cfg['f'+str(n)]
    a = dict(np.load(out/'outputs.npz'))
    with np.load(f528/'panel.npz') as raw:
        for key in ('q','cue','tgt'):
            eq(raw[key][32:],a[key])
    assert check_trees(a,f528,f529)==r['model']
    unique = set()
    for term in STYLES:
        name = 'Residual'+term
        src,dst,slot = a[name+'_slots'].T
        selected = a['positions'][a[name+'_idx'][:,0]]
        eq(src,selected-selected%8)
        eq(dst,a['q']-128)
        eq(slot<0,src>=a['q']-a['q']%128-512)
        unique.update((i,s if p>=0 else -1) for i,(s,p) in enumerate(zip(src,slot)))
    assert len(unique)==r['physical']
    outcomes(a,r)
    print('F533 independent partition, frozen message, ranking, work and paired reader audit passed')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
