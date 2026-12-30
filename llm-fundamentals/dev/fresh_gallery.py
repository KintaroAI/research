"""F328. Pooled and local cross-word retrieval with no exact-word candidates."""
from importlib import util
from pathlib import Path
import re
import sys

import numpy as np

from breadth_probe import interval,delta

HERE=Path(__file__).resolve().parent
TITLES=('Wild animals','Fruit','Plants','Body parts','Containers','Water','Royalty','Toys')
BANK=(('lion','monkey','tiger','elephant'),('apple','pear','banana','peach'),
      ('tree','leaf','flower','bush'),('hand','foot','arm','leg'),('box','bag','jar','basket'),
      ('river','pond','lake','ocean'),('king','queen','prince','princess'),('doll','kite','ball','puzzle'))
WORDS=sum(BANK,())
PLURAL=dict(leaf='leaves',bush='bushes',foot='feet',box='boxes',peach='peaches',princess='princesses')
SHARDS=tuple(f'data{i}.json' for i in (33,34,35))
TOL=1e-9


def sampler():
    """Reuse the F309 selector without changing its global configuration elsewhere."""
    name='_subword_fresh_cases'
    spec=util.spec_from_file_location(name,HERE/'subword_categories.py')
    s=util.module_from_spec(spec)
    sys.modules[name]=s
    spec.loader.exec_module(s)
    assert not set(s.WORDS).intersection(WORDS)
    s.WORDS,s.GROUPS,s.LABELS,s.SEED=WORDS,BANK,TITLES,3281
    s.ALL_FORMS=set(WORDS)|{PLURAL.get(w,w+'s') for w in WORDS}
    s.POSSIBLE=re.compile(r' (?:'+'|'.join(WORDS)+r')\b')
    return s


def layout(fields):
    ids=fields['ids']
    pos=fields['pos']
    assert ids.shape==(48,2,8,16) and pos.shape==ids.shape[:3]
    actual=np.take_along_axis(ids,pos[...,None],3)[...,0]
    np.testing.assert_array_equal(actual,fields['markers'][np.arange(8),fields['word']])
    assert np.all(actual!=actual[:,::-1,:])
    return actual.reshape(-1),pos.reshape(-1)


def clean_and_neutral(fields):
    plain=fields['ids']
    changed=plain.copy()
    np.put_along_axis(changed,fields['pos'][...,None],int(fields['neutral']),3)
    assert np.all((plain!=changed).sum(-1)==1)
    return np.stack((plain,changed)).reshape(2,768,16)


def cosine(x,center):
    v=x.astype('f8')-center
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    assert np.isfinite(n).all() and (n>0).all()
    v/=n
    return v@v.swapaxes(-1,-2)


def topk(scores,positive,k):
    """Fractional membership for score ties at the kth position."""
    cut=np.partition(scores,-k,axis=-1)[:,-k,None]
    over=scores>cut+TOL
    at=np.abs(scores-cut)<=TOL
    fraction=(k-over.sum(1))/at.sum(1)
    assert np.all((fraction>=0)&(fraction<=1))
    return ((over&positive).sum(1)+fraction*(at&positive).sum(1))/k


def scores(matrix,fields):
    assert matrix.shape==(2,768,768) and np.isfinite(matrix).all()
    items,pos=layout(fields)
    bank=np.arange(768)
    local=bank[:,None]//16*16+8*(1-bank[:,None]//8%2)+np.arange(8)
    eligible=(pos[:,None]!=pos)&(items[:,None]!=items)
    assert np.all(eligible.sum(1)==372)
    related=bank[:,None]%8==bank%8
    assert ((eligible&related).sum(1)==36).all()
    def one(sim):
        ix=(bank[:,None],local)
        a=topk(sim[ix],related[ix],1)
        p=topk(sim[eligible].reshape(768,372),related[eligible].reshape(768,372),10)
        return dict(local=interval(a.reshape(48,16)),precision=float(p.mean()),
                    classes=p.reshape(96,8).mean(0).tolist(),local_classes=a.reshape(96,8).mean(0).tolist()),a,p
    result={}
    trace=[]
    for k,sl in zip(('intact','neutral'),matrix,strict=True):
        result[k],a,p=one(sl)
        trace.append(np.stack((a,p)))
    return result,np.stack(trace)


def judge(views):
    a=views['Counts']['intact']
    comparisons={'rotated':views['CountsRotate']['intact'],'neutral':views['Counts']['neutral']}
    paired={k:delta(a['local'],b['local']) for k,b in comparisons.items()}
    tests=dict(level=a['local']['estimate']>.125, local=min(q['estimate'] for q in paired.values())>0,
               precision=a['precision']>max(36/372,*(b['precision'] for b in comparisons.values())),
               classes=sum(v>36/372 for v in a['classes'])>=6)
    bounds=a['local']['ci95'][0]>.125 and all(q['ci95'][0]>0 for q in paired.values())
    verdict='negative' if not all(tests.values()) else ('success' if bounds else 'inconclusive')
    return dict(decision=verdict,paired=paired,checks={**tests,'bounds':bounds})


def controls(fields):
    base=np.eye(8)[np.arange(768)%8]
    sim=base@base.T
    _,tr=scores(np.stack((sim,np.ones_like(sim))),fields)
    assert np.all(tr[0]==1)
    np.testing.assert_allclose(tr[1,0],1/8)
    np.testing.assert_allclose(tr[1,1],36/372)
    bad=dict(fields,word=(fields['word']+1)%4)
    try:layout(bad)
    except AssertionError:return
    raise AssertionError('Accepted shifted words')
