"""F275. Separate inputs from labels. Compare rankings in both directions."""
from collections import Counter
from functools import lru_cache
import math
import re
import numpy as np

from subword_holdout import FORMS, STOP

SEED = 2751
SPLITS = ('random','hard','random_pilot','hard_pilot')
HEROES = ('Lily','Tim','Timmy','Tom','Lucy','Max')
STARTERS = set('''The She He Her His They Them After Then But So When One At As It In There A
Soon Once Sometimes Suddenly And I You On Every That While An We This Now All'''.split())
GENERIC = set('''say make want find look learn help talk know discover ask give tell see named like
go little boy girl new happy day love play take big good friend small get come upon once have
share mom mommy dad daddy'''.split())
METHODS = ('word','stem_count','content_count','stem_jaccard','id_count','weighted_id','trigram')


def words(text):
    return tuple(re.findall('[a-z]+',text.casefold()))


def stem(w):
    """A finite overlap rule for this test. It does not attempt full lemmatization."""
    if w in FORMS:
        return FORMS[w]
    if w.endswith('ies') and len(w)>4:
        return w[:-3]+'y'
    if w.endswith('s') and not w.endswith('ss') and len(w)>3:
        return w[:-1]
    if w.endswith('ed') and len(w)>4:
        return w[:-2]
    if w.endswith('ing') and len(w)>5:
        return w[:-3]
    return w


def content(text, hero):
    kept = {w for w in words(text) if len(w)>=3 and w not in STOP and w!=hero.lower()}
    return frozenset(kept),frozenset(map(stem,kept))


def load_fields(out, split):
    """Only these plain token arrays reach the learned system."""
    assert split in SPLITS
    with np.load(out/'inputs.npz') as data:
        return data[split+'_queries'],data[split+'_passages']


def load_labels(out, split):
    assert split in SPLITS
    with np.load(out/'labels.npz') as data:
        return {k:data[split+'_'+k] for k in ('truth','rival','exact')}


@lru_cache(maxsize=8)
def draws(n):
    return np.random.default_rng(SEED).integers(n,size=(5000,n))


def interval(episodes,counts):
    """A resampled episode carries all its eligible questions and directions."""
    keep = counts > 0
    full = episodes[keep]*counts[keep]
    total = counts[keep]
    idx = draws(len(total))
    sample = full[idx].sum(1)/total[idx].sum(1)
    return dict(estimate=float(full.sum()/total.sum()),ci95=np.quantile(sample,[.025,.975]).tolist())


def _measure(votes, hits, mask):
    weights = mask.sum(axis=(1,2))
    rates = (hits*mask).sum(axis=(1,2))/np.maximum(weights,1)
    return dict(**interval(rates,weights),episodes=rates.tolist(),counts=weights.tolist(),
                queries=int(mask.sum()),groups=int((weights>0).sum()),
                strict=int((hits[mask]==1).sum()),ties=int((votes.max(axis=-1)[mask]<1).sum()),
                forward=float(hits[:,0][mask[:,0]].mean()),backward=float(hits[:,1][mask[:,1]].mean()))


def evaluate(sim, labels):
    """Pass [N,4,4] query-by-passage scores or [N,2,4,4] with separate reverse scores."""
    t,r,exact = (np.asarray(labels[k]) for k in ('truth','rival','exact'))
    assert t.shape == r.shape == exact.shape == (len(t),4) and len(t)>0
    assert np.all(np.sort(t,axis=1)==np.arange(4))
    sim = np.asarray(sim,dtype='f8')
    if sim.ndim==3:
        sim = np.stack((sim,sim.transpose(0,2,1)),axis=1)
    assert sim.shape == (len(t),2,4,4) and np.isfinite(sim).all()
    reverse = np.argsort(t,axis=1)
    correct = np.stack((t,reverse),axis=1)
    def votes(x):
        tied = x >= x.max(axis=3,keepdims=True)-1e-9
        return tied/tied.sum(axis=3,keepdims=True)
    def select(x,idx):
        return np.take_along_axis(x,idx[...,None],axis=3)[...,0]
    v = votes(sim)
    mask = np.ones(correct.shape,dtype=bool)
    out = dict(four=_measure(v,select(v,correct),mask))
    if np.all(r == -1):
        assert not exact.any()
        return out
    assert np.all(np.sort(r,axis=1)==np.arange(4)) and np.all(r!=t)
    twin = np.take_along_axis(reverse,r,axis=1)
    assert np.all(np.take_along_axis(twin,twin,axis=1)==np.arange(4))
    assert np.array_equal(exact,np.take_along_axis(exact,twin,axis=1))
    rival = np.stack((r,np.argsort(r,axis=1)),axis=1)
    v = votes(np.stack((select(sim,correct),select(sim,rival)),axis=3))
    out['two'] = _measure(v,v[...,0],mask)
    if exact.any():
        keep = np.stack((exact,np.take_along_axis(exact,reverse,axis=1)),axis=1).astype(bool)
        out['exact_two'] = _measure(v,v[...,0],keep)
    return out


def paired(result, baseline):
    out = {}
    for name in result:
        a,b = result[name],baseline[name]
        assert a['counts']==b['counts']
        out[name] = interval(np.asarray(a['episodes'])-b['episodes'],np.asarray(a['counts']))
    return out


def lexical(queries,passages,labels,pieces,counts):
    """Inputs are presented in their actual shuffled order. Labels enter only evaluation."""
    weight = np.log((sum(counts)+1)/(np.asarray(counts,dtype='f8')+1))
    def features(row):
        text = b''.join(pieces[t] for t in row).decode().casefold()
        bag = set(words(text))
        hero, = (h for h in HEROES if h.lower() in bag)
        surface,stems = content(text,hero)
        tf = {i:n*weight[i] for i,n in Counter(row).items()}
        norm = math.sqrt(sum(v*v for v in tf.values()))
        return bag,surface,stems,{text[i:i+3] for i in range(len(text)-2)},tf,norm
    def jaccard(a,b):
        return len(a&b)/len(a|b)
    sims = np.empty((len(METHODS),len(queries),4,4))
    for k,(q,p) in enumerate(zip(queries,passages,strict=True)):
        left,right = [list(map(features,x)) for x in (q,p)]
        for i,(a,u,c,m,x,h) in enumerate(left):
            for j,(b,v,d,n,y,z) in enumerate(right):
                shared = x.keys()&y.keys()
                sims[:,k,i,j] = (jaccard(a,b),len(c&d),len(u&v),jaccard(c,d),len(shared),
                                 sum(x[t]*y[t] for t in shared)/(h*z),jaccard(m,n))
    return {name:evaluate(sim,labels) for name,sim in zip(METHODS,sims,strict=True)}
