"""F677. New lengths and positions with the unchanged F674 event interface."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from . import boundaries, duo, features, pair_record as pairs, panel, pointer, record, windows
from .common import configure, dump, gate, sha

LENGTHS = range(7,12)
GAPS = (0,7,16)
N = 16*8*6
LABELS = ('8','4','2','1','edges')


def render(k,words):
    rng = np.random.default_rng(677)
    actors = np.array([rng.choice(len(panel.NAMES), size=3,replace=False) for _ in range(16)])
    assert len(np.unique(actors,axis=0)) == 16
    tri,item,t = np.indices((16,8,6)).reshape(3,-1)
    names = np.array([words[w] for w in panel.NAMES])
    things = np.array([words[w] for w in panel.OBJECTS])
    a,b,c = names[actors[tri]].T
    o = things[item]

    def event(giver,recipient,template):
        clause = panel._render(panel.TEMPLATES,template,words,a=giver,b=recipient,o=o)
        if k == 7:
            clause = clause[:,1:]
        if k >= 9:
            extras = ('little',) if k == 9 else ('little','red')
            mod = np.broadcast_to([words[s] for s in extras],(N,len(extras)))
            clause = np.c_[clause[:,:4],mod,clause[:,4:]]
        if k == 11:
            clause = np.insert(clause,7,words['again'],axis=1)
        left = int(k>7)
        obj = 3 if k==7 else min(k-4,6)
        slots = np.tile([left,obj,k-2],(N,1))
        flip = template%2 == 1
        slots[flip] = slots[flip,::-1]
        assert np.array_equal(np.take_along_axis(clause,slots,1), np.stack([giver,o,recipient],1))
        return clause,slots

    def filler(m):
        result = panel._render(panel.FILLERS,np.ones(N,dtype=int),words,
                               a=rng.choice(names,N),o=rng.choice(things,N))
        if m == 7:
            return np.delete(result,5,axis=1)
        if m == 9:
            return np.insert(result,7,words['again'],axis=1)
        return result

    first = event(a,b,t)
    second = event(b,c,(t+3)%6)
    lefts = (filler(8),filler(9))
    gaps = [np.empty((N,0),dtype=int),filler(7),np.c_[filler(8),filler(8)]]
    continuation = np.hstack([filler(8) for _ in range(6)])
    seq,truth = [],[]
    for (x,u),(y,v) in ((first,second),(second,first),(first,first)):
        for left in lefts:
            start = left.shape[1]
            for gap in gaps:
                end = start+k+gap.shape[1]
                seq.append(np.c_[left,x,gap,y,continuation][:,:64])
                truth.append(np.stack((u+start,v+end),1))
    return np.vstack(seq).astype('i2'),np.vstack(truth).astype('u1')


def starts(x,dot):
    # The example generator holds punctuation fixed within each batch.
    # Generate once per pattern, independent of which sentences contain events.
    masks,mapping = np.unique(x[:,:56]==dot,axis=0,return_inverse=True)
    options = []
    for m in masks:
        points = [0,*(1+np.flatnonzero(m))]
        schedule = dict.fromkeys([*points,*(s+1 for s in points if s<56),*range(0,57,4)])
        options.append(sorted(list(schedule)[:15]))
    return np.array(options,dtype='u1')[mapping.reshape(-1)]


def coverage(indices,truth):
    lo,hi = truth.min(2), truth.max(2)
    return ((indices[:,:,None] <= lo[:,None,:]) &
            (indices[:,:,None] + 8 > hi[:,None,:])).any(1).all(1)


def verify_tokens(x,words,tokenizer):
    table = {v:k for k,v in words.items()}
    for batch in np.array_split(x,12):
        sent = [' '+' '.join(table[w] for w in row).replace(' .','.') for row in batch]
        got = tokenizer.encode_batch_fast(sent,add_special_tokens=False)
        assert np.array_equal([y.ids for y in got],batch)


def check(prior,base,e5,out,spec):
    out.mkdir(exist_ok=False,parents=True)
    cfg = configure(677)
    tok = base/'exp_00257/001_corpus'
    words = panel.vocab(tok)
    vocab = Tokenizer.from_file(str(tok/'tokenizer.json'))
    obs,samples = [],[]
    for k in LENGTHS:
        x,truth = render(k,words)
        verify_tokens(x,words,vocab)
        assert x.shape == (13824,64)
        obs.append(('tokens',str(k),len(x),1))
        covered = coverage(np.arange(57)[None,:],truth)
        obs.append(('cover',str(k),len(x),covered.mean()))
        samples.append(windows.windows(x[::72]).reshape(-1,8))
    old = duo.data(prior,base)
    x,truth = duo.arrange(old,'forward',3,True)
    ids = features.distinct([*samples,duo.blocks(x,2).reshape(-1,8)])
    cache = ids,*record.encode(prior,base,e5,ids)
    wire,at = duo.extract(x,2,cache)
    top = pairs.reduce_pairs(record.strength(wire),pairs.key3(at,64),2)
    both = duo.score(at,truth,top)[0].sum()
    obs.append(('prior','full',len(x),both))
    # Two real occurrences and a duplicate path, tested with perfect role proposals.
    x,truth = render(8,words)
    truth = truth[-N:]
    at = np.broadcast_to(np.arange(29)[None,:,None]*2,(N,29,3)).copy()
    at[:,[4,5,17]] = truth[:,[0,0,1]]
    weight = np.zeros((N,29),dtype='f4')
    weight[:,[4,5,17]] = [3,2,1]
    for name,records in [('lossless',at),('damaged',at[:,:,::-1])]:
        selected = pairs.reduce_pairs(weight,pairs.key3(records,64),2)
        ok = duo.score(records,truth,selected)[0]
        obs.append(('fixture',name,N,ok.mean()))
    dump(out/'config.json',dict(config=cfg,features=cache[-1]))
    gate(out,spec,obs)


def evaluate_set(x,truth,starts15,ids,wire,offsets):
    row = np.arange(len(x))[:,None]
    leaves = windows.windows(x)
    lookup = boundaries.positions(leaves.reshape(-1,8),ids).reshape(len(x),57)
    assert np.array_equal(ids[lookup],leaves)
    at = (offsets[lookup] + np.arange(57)[None,:,None]).astype('u1')
    wire = wire[lookup]
    scores = record.strength(wire)
    keys = pairs.key3(at,64)
    report,winners = {},[]
    for name in LABELS:
        ix = starts15 if name=='edges' else np.broadcast_to(np.arange(0,57,int(name)),(len(x),1+56//int(name)))
        ranks = pairs.reduce_pairs(scores[row,ix],keys[row,ix],2)
        chosen = ix[row,ranks]
        both = duo.score(at,truth,chosen)[0]
        cover = coverage(ix,truth)
        available = (at[row,ix][:,:,None]==truth[:,None]).all(3).any(1).all(1)
        assert (both<=available).all() and (available<=cover).all()
        counts = both.reshape(3,2,3,N)
        report[name] = dict(covered=int(cover.sum()),available=int(available.sum()),both=int(both.sum()),
                            by_stream=counts.sum((1,2,3)).tolist(),by_gap=counts.sum((0,1,3)).tolist(),
                            by_prefix=counts.sum((0,2,3)).tolist(),
                            by_template=counts.reshape(-1,6).sum(0).tolist())
        winners.append(chosen)
    raw = dict(x=x,truth=truth,starts=starts15,wire=wire,at=at,
               winner=np.stack(winners,1).astype('u1'))
    return report,raw


def evaluate(prior,base,e5,out,audit):
    configure(677)
    words = panel.vocab(base/'exp_00257/001_corpus')
    started = perf_counter()
    panels = {k:render(k,words) for k in LENGTHS}
    distinct = [features.distinct([windows.windows(x).reshape(-1,8)]) for x,_ in panels.values()]
    ids = features.distinct(distinct)
    # Match the same token rows across schedules and fit the GPU cache in chunks.
    print('shared distinct windows',len(ids))
    records,offsets,sigs = [],[],[]
    for group in np.array_split(ids,(len(ids)+79999)//80000):
        w,ix,h = record.encode(prior,base,e5,group)
        records.append(w)
        offsets.append(ix)
        sigs.append(h)
        print('encoded',len(group),'windows')
    wire,at = np.concatenate(records),np.concatenate(offsets)
    after = perf_counter()
    results = dict(size=len(ids),signatures=sigs)
    for k,(x,truth) in panels.items():
        summary,raw = evaluate_set(x,truth,starts(x,words['.']),ids,wire,at)
        if k == 11:
            assert all(v['both'] == 0 for v in summary.values())
        results[str(k)] = summary
        print(k,{name:(v['covered'],v['available'],v['both']) for name,v in summary.items()})
        path = out/f'size{k}.npz'
        if audit:
            with np.load(path) as prior_data:
                assert all(np.array_equal(prior_data[f],r) for f,r in raw.items())
        else:
            np.savez(path,**raw)
    if audit:
        assert results==json.loads((out/'results.json').read_text())
    else:
        dump(out/'results.json',results)
        dump(out/'timing.json',dict(encode_seconds=after-started,total_seconds=perf_counter()-started))


def run(cmd,prior,base,e5,out,spec):
    if cmd=='check':
        return check(prior,base,e5,out,spec)
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    assert cmd in ('fit','audit')
    evaluate(prior,base,e5,out,cmd=='audit')


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
