"""F497. New open panel. Read one raw shard and compare exact ID arrays."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers

from audit257 import digest,load
from bitmerge_panel import overlaps
from recall_panel import BLANK
from resume_panel import ids
from story_corpus import canonical
from suffix_panel import read

# F235 open selection manifest. The source list is deliberately a singleton.
SOURCE = ('data39.json','d1f3af9a536232e752c772b5d9ad7b9218afafc3115727853f47f55f92828187')


def prior(root):
    one,two = root/'exp_00469/001_bitmerge',root/'exp_00484/001_edgepack'
    for path in (one,two):
        assert digest(path/'selection.npz')==load(path/'source.json')['packet']
    with np.load(one/'selection.npz') as a,np.load(two/'selection.npz') as b:
        return np.vstack((a['pilot'],a['base'],a['other'],b['novel']))


def select(old,pieces,items):
    """Consider unique canonical stories in original file order."""
    leaves = set(map(bytes,old[:,:192].reshape(-1,48)))
    ends = set(map(bytes,old[:,-24:]))
    rng = np.random.Generator(np.random.PCG64(4971))
    docs,tails,spans = set(),set(),set()
    records,coords = [],[]
    count = Counter()
    for pos,(story,tokens) in enumerate(items):
        key = canonical(story)
        if key in docs:
            count['duplicate'] += 1
            continue
        docs.add(key)
        if len(tokens)<216:
            count['short'] += 1
            continue
        start = int(rng.integers(1,len(tokens)-214))
        row = tokens[start:start+214]
        if BLANK.search(b''.join(pieces[i] for i in row)):
            count['blank'] += 1
            continue
        head,end = bytes(row[:192]),bytes(row[-24:])
        if end in ends or any(bytes(part) in leaves for part in row[:192].reshape(4,48)):
            count['prior'] += 1
            continue
        if end in tails or head in spans:
            count['repeat'] += 1
            continue
        tails.add(end)
        spans.add(head)
        records.append(row.copy())
        coords.append((pos,start))
    count['eligible'] = len(records)
    pick = rng.permutation(len(records))[:9216]
    return dict(count),np.stack(records)[pick],np.asarray(coords,dtype='i4')[pick]


def prepare(out,root):
    out.mkdir(exist_ok=True,parents=True)
    corpus = root/'exp_00257/001_corpus'
    stats = load(corpus/'verified.json')['splits']['train']
    assert digest(corpus/'train.bin')==stats['sha']
    pieces = [bytes.fromhex(p) for p in load(corpus/'pieces.json')]
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    older = prior(root)
    stories = read(SOURCE)
    assert len(stories)==100000 and older.shape==(25088,214)
    jobs = ((corpus/'tokenizer.json',stories[k:k+512]) for k in range(0,len(stories),512))
    with ProcessPoolExecutor(max_workers=4) as pool:
        tokens = (x for group in pool.map(ids,jobs) for x in group)
        counts,rows,loc = select(older,pieces,zip(stories,tokens,strict=True))
    print('Open shard 39 selection',counts)
    assert sum(counts.values())==len(stories) and rows.shape==(9216,214)
    hits = overlaps(train,rows,np.asarray(stats['frequencies']))
    valid = rows[~hits.any(1)][:8192]
    assert valid.shape==(8192,214)
    with (out/'selection.npz').open('xb') as f:
        np.savez(f,fresh=valid,hits=hits,reserve=loc)
    meta = dict(packet=digest(out/'selection.npz'),counts=counts,sources=dict([SOURCE]),
                tokenizers=tokenizers.__version__)
    with (out/'source.json').open('x') as f:
        json.dump(meta,f,sort_keys=True)
    print('Exact training matches',hits.sum(0))


if __name__=='__main__':
    assert __debug__
    prepare(*map(Path,sys.argv[1:]))
