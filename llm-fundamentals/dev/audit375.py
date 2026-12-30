"""F375. CPU reconstruction of restored roles, actor matches, decisions and exclusions."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

import audit372 as old
from subword_common import HERE,digest,load,fingerprint

SPEC=HERE.parent/'tasks/00363-subword-actors.json'
eq=np.testing.assert_array_equal


def gates(h):
    tests=h['Matched']
    gap=tests['rate']-max(h[k]['rate'] for k in ('Displaced','Initial'))
    g=dict(total=tests['rate']>=.75,actor=tests['actor']>=.90,
           order=min(tests['orders'])>=.7,lead=gap>=.10)
    return dict(gates=g,gap=gap,passed=all(g.values()))


def qualified(tok,observed,name,source,read):
    expected=source.reshape(-1,8)
    loc=int(name=='Shift')
    words='bow wave match trunk club line crane spring'.split()
    exact=0
    for i,(x,y) in enumerate(zip(expected,read,strict=True)):
        assert x[loc]==y[loc]
        noun,=tok.encode(' '+words[8*i//len(expected)]).ids
        j=x.tolist().index(noun)
        assert y[j]==noun
        exact+=int(tuple(x)==tuple(y))
    assert exact>=.99*len(read)
    for k,value in (('actors',0),('nouns',0),('complete',exact/len(read))):
        row=observed[name+'-'+k]
        assert row['count']==len(expected) and row['value']==value


def subset(masks,h,metrics):
    # The Bill/Joe crane block is 13 word/set pairs followed by two actor pairs.
    first=(13*8+2)*16
    eq(np.flatnonzero(masks['Block']),np.arange(first,first+16))
    eq(masks['Block'],~masks['Clean'])
    assert masks['Clean'].sum()==2032
    changed={(child-512)//2 for child in (2216,2221)}
    for i in range(2048):
        side_base=i//8*4
        opposite=side_base+(-4 if side_base%8 else 4)
        targets={side_base+i//4%2*2+i%2}
        targets.update([opposite+i//2%2*2+x for x in (0,1)])
        assert masks['Direct'][i]==bool(changed.intersection(targets))
        assert masks['Aligned'][i]==(i%8 in (0,1,6,7))
    for category,views in metrics.items():
        rows=np.flatnonzero(masks[category])
        for arm,score in views.items():
            hits=h[arm+'-hit'][rows]
            match=h[arm+'-actor'][rows]
            aligned=np.isin(rows%8,[0,1,6,7])
            assert score==dict(rate=float(hits.mean()),actor=float(match.mean()),
                               n=len(rows),orders=[float(hits[aligned].mean()),float(hits[~aligned].mean())])


def audit(out,root):
    setup=load(out/'setup.json')
    scores=load(out/'scores.json')
    assert digest(out/'setup.json')==scores['setup'] and load(out/'verified.json')==scores
    assert digest(SPEC)==setup['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    f=root/'exp_00372/001_binding'
    source=load(f/'setup.json')
    assert digest(f/'setup.json')==setup['f372'] and setup['checks']==source['checks']
    old.blocked(source,f,root)
    data={}
    for name,h in scores['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==h
        with np.load(path) as z:
            data[name]=dict(z)
        assert all(np.isfinite(x).all() for x in data[name].values())
    p,d,c,v,a,masks=[data[k] for k in ('panels','data','children','evaluation','heads','subsets')]
    for b,e in ((p,source['panels']),(d,source['data']),(v,source['checks']['stamp']),(masks,setup['subsets'])):
        assert {k:fingerprint(x) for k,x in b.items()}==e
    old.sources(root,p,d,setup['counts'])
    old.fits(a,c,v,d,scores['pilot'])
    observed={r['group']:r for r in setup['observations']}
    tok=Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    passes=[]
    for name,start,n in (('Original',0,256),('Fresh',256,1024),('Shift',1280,1024)):
        rows=np.arange(2*start,2*(start+n)).reshape(n,2)
        qualified(tok,observed,name,p[name],v['read'][rows.ravel()])
        flip=p['shuffle'][start:start+n]==1
        rows[flip]=rows[flip,::-1]
        subject=p[name][:,:,int(name=='Shift')].copy()
        subject[flip]=subject[flip,::-1]
        addr={k:a[k][rows] for k in old.LEARNED}
        addr.update(First=v['read'][rows,0],Supplied=subject,Raw=v['packet'][rows])
        views=scores['views'][name]
        for k,x in addr.items():
            old.recount(data[name],k,views[k],v['key'][rows],x,subject)
        if name!='Shift':
            assert views['First']==views['Supplied']
            check=gates(views)
            passes.append(check['passed'])
            assert scores['result']['panels'][name]==check
        else:
            assert views['First']['actor']==.5
        print('Recounted',name,n*2,'decisions,',len(addr),'methods')
    subset(masks,data['Fresh'],scores['strata'])
    clean=gates(scores['strata']['Clean'])
    assert clean==scores['result']['clean']
    verdict='negative' if not all(passes) else 'success' if clean['passed'] else 'inconclusive'
    assert scores['result']['decision']==scores['decision']==verdict
    print('F375 CPU checks passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
