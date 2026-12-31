"""F484. Select new open stories before any message or forecast is computed."""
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
from bitmerge_panel import overlaps
import suffix_panel as old

N = 8192
SOURCE = 'data40.json'


def fresh(root,cache):
    corpus = root/'exp_00257/001_corpus'
    hashes,_,info = old.inputs(root,cache)
    pieces = [bytes.fromhex(z) for z in load(corpus/'pieces.json')]
    known = sorted(set(load(cache/'manifest.json')['shards'])|{'data42.json','data43.json','data44.json'})
    assert SOURCE not in known and 'data49.json' in known and 'data01.json' not in known
    seen = set()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in pool.map(old.canonicalized,[(k,hashes[k]) for k in known]):
            seen.update(group)
    count = Counter(excluded_documents=len(seen))
    print('Excluded documents',len(seen))
    stories = old.read((SOURCE,hashes[SOURCE]))
    assert len(stories)==100000
    messages,tails = set(),set()
    rng = np.random.default_rng(4841)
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


def prepare(out,root,cache):
    out.mkdir(exist_ok=True,parents=True)
    counts,hashes,rows,coordinates,freq,_ = fresh(root,cache)
    train = np.memmap(root/'exp_00257/001_corpus/train.bin',mode='r',dtype='<u2')
    hits = overlaps(train,rows,freq)
    panel = rows[~hits.any(1)][:N]
    assert panel.shape==(N,214) and hits.shape==(9216,5)
    with (out/'selection.npz').open('xb') as f:
        np.savez(f,novel=panel,reserve=coordinates,hits=hits)
    meta = dict(sources=hashes,counts=counts,tokenizers=tokenizers.__version__,
                cache=digest(cache/'manifest.json'),packet=digest(out/'selection.npz'))
    with (out/'source.json').open('x') as f:
        json.dump(meta,f,sort_keys=True)
    print('Shard 40',counts,'exact training hits',hits.sum(0))


if __name__=='__main__':
    assert __debug__
    prepare(*map(Path,sys.argv[1:]))
