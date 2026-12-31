"""F469. Open F348 windows, fresh interior stories and matched listener offsets."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers

from audit257 import digest,load
from recall_panel import BLANK
from resume_panel import ids
from subword_recheck import corpus_matches
import suffix_panel as old

N = 8192
PILOT = 512
STEPS = 8192
BATCH = 256
SOURCE = 'data44.json'


def fresh(root,cache):
    corpus = root/'exp_00257/001_corpus'
    hashes,_,info = old.inputs(root,cache)
    pieces = [bytes.fromhex(z) for z in load(corpus/'pieces.json')]
    known = sorted(set(load(cache/'manifest.json')['shards'])|{'data42.json','data43.json'})
    assert SOURCE not in known and 'data49.json' in known
    seen = set()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in pool.map(old.canonicalized,[(k,hashes[k]) for k in known]):
            seen.update(group)
    count = Counter(excluded_documents=len(seen))
    print('Excluded documents',len(seen))
    stories = old.read((SOURCE,hashes[SOURCE]))
    assert len(stories)==100000
    messages,tails = set(),set()
    rng = np.random.default_rng(4692)
    rows,locations = [],[]
    batch = 512
    jobs = [(corpus/'tokenizer.json',stories[k:k+batch]) for k in range(0,len(stories),batch)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,group in enumerate(pool.map(ids,jobs)):
            for t,x in enumerate(group):
                pos = batch*j+t
                key = old.canonical(stories[pos])
                if key in seen:
                    count['duplicate_document'] += 1
                    continue
                seen.add(key)
                if len(x)<216:
                    count['short'] += 1
                    continue
                start = int(rng.integers(1,len(x)-214))
                row = x[start:start+214]
                if BLANK.search(b''.join(pieces[i] for i in row)):
                    count['blank'] += 1
                    continue
                a,b = row[:192].tobytes(),row[-24:].tobytes()
                if a in messages or b in tails:
                    count['repeat'] += 1
                    continue
                messages.add(a)
                tails.add(b)
                rows.append(row.copy())
                locations.append((pos,start))
    count['candidates'] = len(rows)
    assert sum(count.values())-count['excluded_documents']==len(stories)
    selection = rng.permutation(len(rows))[:9216]
    assert len(selection)==9216
    return (dict(count),{k:hashes[k] for k in known+[SOURCE]},np.stack(rows)[selection],
            np.array(locations,dtype='i4')[selection],np.asarray(info['frequencies']),pieces)


def overlaps(train,rows,freq):
    requests = dict(leaf=rows[:,:192].reshape(-1,48).copy(),end=rows[:,-24:].copy())
    hits = corpus_matches(train,requests,freq)
    return np.column_stack([hits['leaf'].reshape(-1,4),hits['end']])


def exclude(rows,starts):
    forbidden = np.vstack([x[:,:192].reshape(-1,48)[:,:8] for x in rows])
    banned = np.unique(np.ascontiguousarray(forbidden).view('V16').ravel())
    for history in starts:
        indexes = np.minimum(np.searchsorted(banned,history),len(banned)-1)
        yield banned[indexes]==history


def examples(train,pieces,held,rows):
    first = 212000000
    invalid = np.array([bytes([10,10]) in s for s in pieces])
    invalid[held] = True
    bad = invalid[train[first:]]
    broken = np.array([q.endswith(bytes([10])) for q in pieces])[train[first-1:-1]]
    broken &= np.array([q.startswith(bytes([10])) for q in pieces])[train[first:]]
    bad |= broken
    bad[:-1] |= broken[1:]
    total = np.empty(len(bad)+1,dtype='i4')
    total[0] = 0
    np.cumsum(bad,dtype='i4',out=total[1:])
    starts = np.flatnonzero(total[118::4]==total[:-118:4]).astype('i4')*4+first
    print('Whole training windows',len(starts))
    prefixes = (train[starts[:,None]+j+np.arange(8)].view('V16').ravel() for j in (0,48))
    valid = starts[~np.logical_or.reduce(list(exclude(rows,prefixes)))]
    chosen = np.random.default_rng(4691).permutation(valid)[:STEPS*BATCH]
    assert len(np.unique(chosen))==STEPS*BATCH
    return len(valid),chosen


def prepare(out,root,cache):
    out.mkdir(exist_ok=True,parents=True)
    counts,hashes,reserve,coords,freq,pieces = fresh(root,cache)
    print('Fresh',counts)
    corpus = root/'exp_00257/001_corpus'
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    gap = root/'exp_00348/001_gap/panel.npz'
    with np.load(gap) as z:
        all_rows = z['windows'][z['arrival'].ravel(),10:]
    assert all_rows.shape==(N+PILOT,214)
    pilot,base = all_rows[:PILOT],all_rows[PILOT:]
    all_hits = overlaps(train,np.vstack([all_rows,reserve]),freq)
    hits,filtration = np.split(all_hits,[len(all_rows)])
    other = reserve[~filtration.any(1)][:N]
    assert other.shape==(N,214)
    print('Exact train hits, F348 then fresh reserve',hits.sum(0),filtration.sum(0))
    with np.load(root/'exp_00440/001_courier/inputs.npz') as z:
        eligible,starts = examples(train,pieces,z['held'],(all_rows,other))
    with (out/'selection.npz').open('xb') as f:
        np.savez(f,pilot=pilot,base=base,other=other,starts=starts,reserve=coords,hits=all_hits)
    meta = dict(sources=hashes,counts=counts,tokenizers=tokenizers.__version__,
                cache=digest(cache/'manifest.json'),packet=digest(out/'selection.npz'),
                original=digest(gap),eligible=eligible)
    with (out/'source.json').open('x') as f:
        json.dump(meta,f,sort_keys=True)
    print('Accepted',len(starts),'of',eligible)


if __name__=='__main__':
    assert __debug__
    prepare(*map(Path,sys.argv[1:]))
