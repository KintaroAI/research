"""F330. Select one ID per familiar group and evaluate new words with frozen choices."""
from importlib import util
from pathlib import Path
import re
import sys

import numpy as np

from breadth_probe import delta,interval,votes

BANK=(('bus','ship','bike','airplane'), ('jacket','sweater','scarf','shoe'),
      ('trumpet','flute','bell','whistle'), ('sofa','desk','bench','shelf'),
      ('cookie','muffin','pie','pastry'), ('thunder','lightning','breeze','cloud'),
      ('father','mother','aunt','uncle'), ('plate','cup','mug','napkin'))
WORDS=sum(BANK,())
PLURALS=dict(bus='buses',scarf='scarves',bench='benches',shelf='shelves',pastry='pastries')
SHARDS=tuple(f'data{i}.json' for i in (46,47,48))
LABELS=np.arange(768)%8
FRESH=slice(2,34)
FAMILIAR=slice(34,66)


def sampler():
    """Keep F309's stem exclusion and sample assignments local to this study."""
    name='_referent_cases'
    src=Path(__file__).with_name('subword_categories.py')
    spec=util.spec_from_file_location(name,src)
    s=util.module_from_spec(spec)
    sys.modules[name]=s
    spec.loader.exec_module(s)
    assert len(set(s.WORDS+WORDS))==64 and s.SHAPE==(48,2,8)
    s.WORDS,s.GROUPS,s.SEED=WORDS,BANK,3301
    s.ALL_FORMS=s.ALL_FORMS|set(WORDS)|{PLURALS.get(w,w+'s') for w in WORDS}|{'scarfs'}
    s.POSSIBLE=re.compile(r' (?:'+'|'.join(WORDS)+r')\b')
    return s


def edits(panel,old):
    """One natural view, one neutral and 64 single-coordinate interventions."""
    plain=panel['ids'].reshape(768,16)
    markers=np.r_[panel['markers'].ravel(),old.ravel()]
    neutral=panel['neutral'].item()
    assert len(set(markers))==64 and neutral not in markers
    p=panel['pos'].ravel()
    assert set(p)=={4,11} and np.all(p.reshape(48,2,8).sum(1)==15)
    assert np.array_equal(plain[np.arange(768),p],panel['markers'][LABELS,panel['word'].ravel()])
    variants=np.tile(plain,(66,1,1))
    variants[1:,np.arange(768),p]=np.r_[neutral,markers][:,None]
    assert np.all((variants[2:]!=variants[1]).sum(-1)==1)
    assert np.all((variants[0]!=variants[1]).sum(-1)==1)
    target=variants[2:34].reshape(8,4,768,16)
    np.testing.assert_array_equal(plain,target[LABELS,panel['word'].ravel(),np.arange(768)])
    return variants


def choose(raw):
    """All eight support groups have equal size. Keep group order and any duplicates."""
    assert raw.shape==(768,512)
    counts=raw.reshape(96,8,512).sum(0,dtype='i4')
    return (8*counts-counts.sum(0)).argmax(1)


def match(counts,selectors):
    """Label-blind controls, one per distinct selected ID, on the intact test rates."""
    selected=set(map(int,selectors))
    free=set(range(len(counts)))-selected
    pairs={}
    for i in sorted(selected,key=lambda k:(-int(counts[k]),k)):
        target=int(counts[i])
        other=min(free,key=lambda k:(abs(target-int(counts[k])),k))
        pairs[i]=other
        free.remove(other)
    return np.array([pairs[int(i)] for i in selectors])


def search(raw,erase=()):
    """Erase evidence on both sides without electing a replacement."""
    a=raw.reshape(48,2,8,512).copy()
    a[...,list(erase)]=0
    pair=a @ a[:,::-1].swapaxes(-2,-1)
    return votes(pair).diagonal(axis1=-2,axis2=-1).reshape(768)


def brief(y):
    assert y.shape==(768,)
    return dict(**interval(y),directions=y.reshape(48,2,8).mean((0,2)).tolist(),
                families=y.reshape(96,8).mean(0).tolist())


def measure(raw,selected):
    assert raw.shape==(66,768,512) and selected.shape==(8,)
    counts=raw[0].sum(0,dtype='i4')
    controls=match(counts,selected)
    y=raw[...,selected]
    cand=votes(y)
    correct=cand[:2,np.arange(768),LABELS]
    classify=dict(natural=brief(correct[0]),neutral=brief(correct[1]))
    response={}
    for section,which in (('fresh',FRESH),('familiar',FAMILIAR)):
        # Preserve every paired context before averaging across insertions.
        hit=cand[which][np.arange(32),:,np.arange(32)//4]
        classify[section]=interval(hit.mean(0))
        classify[section]['by_word']=hit.mean(1).tolist()
        response[section]=y[which].mean(1).T.tolist()
    relevance=[]
    for i in range(8):
        rates=y[FRESH,:,i].sum(1)
        belongs=np.arange(32)//4==i
        total=int(rates[~belongs].sum())
        hits=int(y[1,:,i].sum())
        other=total/(768*28)
        neutral=hits/768
        wins=(rates[belongs]>hits)&(28*rates[belongs]>total)
        true=int(y[0,LABELS==i,i].sum())
        false=int(y[0,LABELS!=i,i].sum())
        relevance.append(dict(positive=true,other=false,neutral=float(neutral),unrelated=float(other),
                              lifts=wins.tolist(),transfer=bool(wins.sum()>=3 and 7*true>false)))
    search_scores=dict(intact=brief(search(raw[0])),neutral=brief(search(raw[1])),
                       selected=brief(search(raw[0],selected)),control=brief(search(raw[0],controls)))
    single=[]
    for i,(s,c) in enumerate(zip(selected,controls,strict=True)):
        erased=search(raw[0],[s])[i::8]
        matched=search(raw[0],[c])[i::8]
        single.append(dict(selected=float(erased.mean()),control=float(matched.mean())))
    unique=np.unique(selected,return_index=True)[1]
    mismatch=np.abs(counts[selected]-counts[controls])[unique].mean()/768
    return dict(selected=selected.tolist(),counts=counts[selected].tolist(),
                controls=controls.tolist(),control_counts=counts[controls].tolist(),
                mismatch=float(mismatch),classification=classify,response=response,
                relevance=relevance,retrieval=search_scores,single=single)


def decide(views):
    adj=views['Adjacent']
    c=adj['classification']
    r=adj['retrieval']
    gaps=dict(neutral=delta(c['natural'],c['neutral']),
              deletion=delta(r['intact'],r['selected']),matched=delta(r['control'],r['selected']))
    for arm in ('Initial','Rotated'):
        gaps[arm]=delta(c['natural'],views[arm]['classification']['natural'])
    families=sum(v['transfer'] for v in adj['relevance'])
    transfer=dict(natural=c['natural']['ci95'][0]>.125,fresh=c['fresh']['ci95'][0]>.125,
                  breadth=families>=4,**{k:gaps[k]['ci95'][0]>0 for k in ('Initial','Rotated','neutral')})
    use=dict(level=r['intact']['ci95'][0]>.125,deletion=gaps['deletion']['ci95'][0]>0,
             matched=gaps['matched']['ci95'][0]>0)
    balanced=adj['mismatch']<=.02
    if not all(transfer.values()):
        decision='negative'
    elif not balanced:
        decision='inconclusive'
    else:
        decision='success' if all(use.values()) else 'negative'
    return dict(gaps=gaps,transfer=transfer,use=use,balanced=balanced,families=families,decision=decision)
