"""F522. Prepare a forced-present training task and untouched open shortlists."""
import numpy as np
import torch

import recsa_locator as locator
import recsa_mentions as corpus
import recsa_hitcheck as replay
from subword_common import load,stream

TRAIN,VALID = 65_536,4096
TOTAL = TRAIN+VALID
REGIONS = [(310_000_000,328_000_000),(328_000_000,330_000_000)]
EQ = np.testing.assert_array_equal


def positive(text,lex):
    chunks = []
    for start in range(135_000_000,285_000_000,10_000_000):
        rows = corpus.matches(text[start:start+10_000_000],lex,not chunks)
        chunks.append(rows+start)
        if sum(map(len,chunks))>=TOTAL:
            break
    pairs = np.concatenate(chunks)[:TOTAL]
    a,b = pairs.T
    assert len(a)==TOTAL and np.all(b-32>a+24)
    assert lex['pairs'].max()+1<135_000_000<=a.min()-24 and b.max()+1<285_000_000
    assert b[:TRAIN].max()+1<a[TRAIN:].min()-24
    labels = lex['labels'][text[a]]
    assert labels.all() and np.array_equal(labels,lex['labels'][text[b]])
    return pairs


def positions(text,lex,left,right):
    x = text[left+24:right-23]
    good = (lex['labels'][x[:-1]]>0)&lex['complete'][x[1:]]
    return np.flatnonzero(good)+left+24


def schedule(offsets):
    rng = np.random.default_rng(5221)
    pools = []
    start = TOTAL
    for offset,n in zip(offsets,[TRAIN,VALID],strict=True):
        pools.extend([rng.choice(len(offset),512,replace=False)+start for _ in range(n//32)])
        start += len(offset)
    return np.stack(pools),rng.integers(8,size=TOTAL),np.stack(
        [rng.permutation(TRAIN) for _ in range(2)]).reshape(-1,32)


def arrange(hard,slots):
    keys = np.empty((len(slots),8),dtype=np.int64)
    positive = np.arange(8)[None,:]==slots[:,None]
    keys[positive] = np.arange(len(keys))
    keys[~positive] = hard.ravel()
    return keys


@torch.no_grad()
def lists(f257,lex,model):
    text = stream(f257,'train')
    pairs = positive(text,lex)
    offsets = [positions(text,lex,*region) for region in REGIONS]
    draws,slot,rows = schedule(offsets)
    source = np.concatenate([pairs[:,0],*offsets])
    assert source[TOTAL]-24>=310_000_000 and source.max()+24<330_000_000
    split = TOTAL+len(offsets[0])
    assert draws[:TRAIN//32].max()<split<=draws[TRAIN//32:].min()
    key = corpus.mask(text[source[:,None]+corpus.OFFSETS],lex)
    query = corpus.mask(text[pairs[:,1,None]+corpus.QUERY],lex)
    print('fresh',pairs[0],pairs[-1],'training and validation decoys',list(map(len,offsets)),flush=True)
    bank = locator.embed(model,key,0)[0]
    h = locator.embed(model,query,1)[0]
    hard = []
    for i in range(0,len(draws),16):
        ids = draws[i:i+16]
        x = h[i*32:(i+len(ids))*32].reshape(len(ids),32,-1)
        sims = torch.bmm(x,bank[ids].transpose(1,2))
        top = torch.argsort(sims,dim=2,descending=True,stable=True)[:,:,:7].cpu().numpy()
        hard.append(ids[np.arange(len(ids))[:,None,None],top])
    selected = arrange(np.concatenate(hard).reshape(TOTAL,7),slot)
    cosine = (bank[selected]*h[:,None,:]).sum(2).cpu().numpy()
    assert np.isfinite(cosine).all()
    EQ(selected[np.arange(TOTAL),slot],np.arange(TOTAL))
    assert np.all((selected<TOTAL).sum(1)==1)
    rate = float(np.mean(cosine[TRAIN:].argmax(1)==slot[TRAIN:]))
    assert rate>.20
    print('forced-present original validation',rate,flush=True)
    return dict(pairs=pairs,source=source,draws=draws,slot=slot,order=rows,selected=selected,
                bank=bank.cpu().numpy(),h=h.cpu().numpy(),key=key[selected],query=query,cos=cosine)


def exchanges(chosen):
    strata = np.minimum(chosen//128,2)
    EQ(np.bincount(strata),[96,96,192])
    swap = np.empty(384,dtype=int)
    for label in range(3):
        ids = np.flatnonzero(strata==label)
        swap[ids] = np.roll(ids,len(ids)//2)
    EQ(swap[swap],np.arange(384))
    assert np.all(swap!=np.arange(384))
    EQ(strata[swap],strata)
    return swap


def open_lists(f452,f514,f257,f520,lex):
    (keys,query,borders),target = replay.stories(f452,f514,f257,lex)
    with np.load(f452/'outputs.npz') as prev:
        chosen = prev['chosen']
    scoring = dict(target,chosen=chosen,swap=exchanges(chosen))
    report = load(f520/'verified.json')['summary']
    inputs = {}
    # Group scored its leaf keys in float64. Scan used the saved float32 dot products.
    with np.load(f520/'outputs.npz') as saved:
        for k,v in target.items():
            EQ(saved[k],v)
        for arm in ('Hard','Base'):
            bank,h = saved[arm+'_keys'],saved[arm+'_queries']
            for method in ('Group','Scan'):
                label = arm+method
                ids = saved[arm+'_'+method]
                assert np.all((ids>=borders[:-1,None])&(ids<borders[1:,None]))
                if method=='Group':
                    cos = (bank[ids].astype('f8')@h[...,None])[...,0]
                else:
                    cos = saved[arm+'_remote'][ids].astype('f8')
                assert np.isfinite(cos).all() and np.all(cos.argmax(1)==0)
                hit = target['positions'][ids]//8==target['cue'][:,None]//8
                expected = report[method][arm]
                assert hit[:,0].sum()==expected['hits'] and hit.any(1).sum()==expected['eight']
                assert (target['oracle']&hit[:,0]).sum()==expected['oracle']
                if label=='HardGroup':
                    assert 180<=hit.any(1).sum()<=384-150
                scoring[label+'_ids'] = ids
                inputs[label] = dict(key=keys[ids],query=query,cos=cos)
    return inputs,scoring
