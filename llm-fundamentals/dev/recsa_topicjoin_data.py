"""F589. A fresh stream, the 11 frozen schedules and exact text overlap diagnostics."""
import re
import numpy as np
from tokenizers import Tokenizer
from story_corpus import BASE,canonical
from subword_common import digest,load
from subword_recheck import corpus_matches
from recsa_permute_data import H,eq,NAMES as BASELINES,TRIPLE,predict as original
from recsa_changeprice_model import deploy,RULES
from recsa_changeprice_score import forecast

NAMES=(*BASELINES,*RULES)
START=65536
COUNT=768


def inputs(root,out,cfg,pilot):
    path=root/'exp_00582/001_changeprice'
    info=load(path/'verified.json')
    assert info==load(path/'scores.json') and info['setup']==digest(path/'setup.json')
    assert info['files']['fit']==digest(path/'fit.npz')
    cfg.update(f582=digest(path/'verified.json'),fit=info['files']['fit'])
    rule=dict(np.load(path/'fit.npz'))
    limits=info['budget']['threshold']
    eq(rule.pop('cuts'),[limits[k] for k in RULES])
    src=root/'exp_00257/001_corpus'
    assert digest(src/'setup.json')==load(src/'verified.json')['setup']
    cfg['tokenizer']=digest(src/'tokenizer.json')
    assert cfg['tokenizer']==load(src/'setup.json')['artifacts']['tokenizer.json']
    shard=BASE/'data43.json'
    cfg['shard']=digest(shard)
    assert cfg['shard']=='e51ad414839354bcf547f72fc9661918e2479ec8d4b9a690e53ff79e6d1a75ec'
    file=out/'stream.bin'
    if pilot:
        seen={}
        for row in load(shard):
            s=row['story'].strip()
            if s:
                seen.setdefault(canonical(s),s)
            if len(seen)==32000:
                break
        assert len(seen)==32000
        tok=Tokenizer.from_file(str(src/'tokenizer.json'))
        assert tok.encode('\n\n',add_special_tokens=False).ids==[2311]
        ids=tok.encode_batch(list(seen.values()),add_special_tokens=False)
        np.concatenate([np.asarray(r.ids+[2311],dtype='<u2') for r in ids])[:-1].tofile(file)
    text=np.fromfile(file,dtype='<u2')
    cfg['stream']=digest(file)
    assert START+COUNT*512<=len(text) and text.max()<10000
    assert digest(src/'pieces.json')==load(src/'setup.json')['artifacts']['pieces.json']
    pieces=list(map(bytes.fromhex,load(src/'pieces.json')))
    layout=choose(text,pieces)
    assert np.count_nonzero(text==2311)==31999
    layout=shift(text,pieces,layout)
    return text,(rule,limits),layout


def duplicates(root,panel,text,phase,center):
    center=center+phase
    q={k:text[center[:,None]+j+np.arange(128)] for k,j in [('source',-128),('return',0)]}
    src=root/'exp_00257/001_corpus'
    hits={}
    for split in ('train','report'):
        path=src/(split+'.bin')
        assert digest(path)==load(src/'verified.json')['splits'][split]['sha']
        data=np.memmap(path,mode='r',dtype='<u2')
        freq=np.bincount(data[:1000000],minlength=10000)
        hits[split]={k:int(v.sum()) for k,v in corpus_matches(data,q,freq).items()}
    endings=set(map(bytes,np.asarray(panel['target'],dtype='<u2')))
    hits['endings']={k:sum(bytes(row) in endings for row in rows) for k,rows in q.items()}
    return hits


def predict(lib,r,x,model):
    out=original(lib,r,x)
    selected,_=deploy(r,*model)
    inputs=r|out
    for k,v in selected.items():
        cost=forecast(lib,inputs,k,v)
        assert (cost-out['Anchor']).cumsum(1).max()<=-np.log2(.95)+1.e-8
        out.update({k:cost,k+'Calls':v})
    return out


def choose(text,pieces):
    stop=np.array([p.endswith(b'.') for p in pieces])[text]
    initial=np.array([bool(re.match(rb'^\s+[A-Z]',p)) for p in pieces])[text]
    order=sorted(range(96,161),key=lambda w:(abs(w-128),w))
    rng=np.random.default_rng(5881)
    layout=[]
    for center in range(START,len(text)-511,512):
        proposal=int(rng.integers(384))
        valid=np.flatnonzero(stop[center-1:center+383]&initial[center:center+384])
        for p in sorted(valid,key=lambda i:(abs(i-proposal),i)):
            j=center+p
            if 2311 in text[j-96:j+128]:
                continue
            w=next((w for w in order if stop[j-w-1] and 2311 not in text[j-w:j]),None)
            if w is not None:
                layout.append((center,p,w))
                break
        if len(layout)==32+COUNT:
            return np.asarray(layout,dtype='i8')
    raise ValueError('insufficient clean joins')


def shift(text,pieces,layout):
    separator=np.flatnonzero(text==2311)
    periods=np.flatnonzero(np.asarray([p.endswith(b'.') for p in pieces])[text])
    start=layout[:,0]+layout[:,1]-layout[:,2]
    previous=separator[np.searchsorted(separator,start)-1]
    end=periods[np.searchsorted(periods,previous)-1]+1
    assert np.all((end<=previous)&(previous<start))
    distance=start-end
    assert np.all(layout[:,0]>H+distance+layout[:,2])
    return np.c_[layout,distance]


def blocks(text,layout):
    center,phase,width,distance=layout.T
    x=text[center[:,None]+np.arange(-H,512)]
    swap=x.copy()
    blank=x.copy()
    for i,(c,p,w,d) in enumerate(layout):
        z=H+p
        start=z-4096-w
        assert 0<start and start+w<=15744 and d>0
        chunk=text[c-H-d:c+p-w-d]
        swap[i,:start]=chunk[:start]
        swap[i,start:start+w]=x[i,z-w:z]
        swap[i,start+w:z]=chunk[start:]
        blank[i,:z]=swap[i,:z]
        blank[i,start:start+w]=text[c-H-d-w:c-H-d]
        eq(swap[i,start:start+w],x[i,z-w:z])
        eq(swap[i,start+w:z],text[c+p-w-d-4096:c+p-w-d])
        assert np.any(blank[i,start:start+w]!=swap[i,start:start+w])
    eq(blank[:,-1024:],swap[:,-1024:])
    for i,p in enumerate(phase):
        eq(swap[i,H+p:],x[i,H+p:])
    assert np.all(np.diff(center+phase)>=128)
    return dict(Interrupted=swap,Removed=blank,Intact=x),phase,center,width
