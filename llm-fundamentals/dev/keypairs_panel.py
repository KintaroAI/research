"""F466. Select an open replication panel and pairs with identical ordered Rare IDs."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers

from audit257 import digest, load
from envelope_wire import keywords
from recall_panel import BLANK
from resume_panel import ids
from subword_recheck import corpus_matches
import suffix_panel as old

SOURCE = 'data43.json'
GENERAL = 9216
PAIRED = 2560
N = 8192
P = 2048


def candidates(root,cache):
    hashes,_,training = old.inputs(root,cache)
    corpus = root/'exp_00257/001_corpus'
    vocab = corpus/'tokenizer.json'
    parts = [bytes.fromhex(z) for z in load(corpus/'pieces.json')]
    known = sorted(set(load(cache/'manifest.json')['shards'])|{'data42.json'})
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
    rng = np.random.default_rng(4661)
    rows,items = [],[]
    batch = 512
    jobs = [(vocab,stories[k:k+batch]) for k in range(0,len(stories),batch)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,group in enumerate(pool.map(ids,jobs)):
            for t,tokens in enumerate(group):
                i = batch*j+t
                key = old.canonical(stories[i])
                if key in seen:
                    count['duplicate_document'] += 1
                    continue
                seen.add(key)
                if len(tokens)<88:
                    count['short'] += 1
                    continue
                start = int(rng.integers(1,len(tokens)-86))
                row = tokens[start:start+86]
                if BLANK.search(b''.join(parts[v] for v in row)):
                    count['blank'] += 1
                    continue
                a,b = row[:48].tobytes(),row[46:70].tobytes()
                if a in messages or b in tails:
                    count['repeat'] += 1
                    continue
                messages.add(a)
                tails.add(b)
                rows.append(row.copy())
                items.append((i,start))
    count['candidates'] = len(rows)
    assert sum(count.values())-count['excluded_documents']==len(stories)
    order = rng.permutation(len(rows))
    return (dict(count),{k:hashes[k] for k in known+[SOURCE]},np.stack(rows)[order],
            np.array(items,dtype='i4')[order],np.asarray(training['frequencies']))


def pair_groups(keys):
    by_key = defaultdict(list)
    for i,z in enumerate(keys):
        by_key[tuple(z)].append(i)
    return np.array([v[:2] for v in by_key.values() if len(v)>=2],dtype='i8').reshape(-1,2)


def select(rows,freq):
    keys = keywords(rows[GENERAL:,:48],freq)
    pairs = pair_groups(keys)
    assert len(pairs)>=PAIRED
    return GENERAL+pairs[:PAIRED],len(pairs)


def order(omit,n=GENERAL,p=PAIRED,full=N,paired=P):
    assert len(omit)==n+p*2
    left = np.flatnonzero(~omit[:n])[:full]
    candidates = np.arange(n,n+2*p).reshape(-1,2)
    choices = candidates[~omit[n:].reshape(-1,2).any(1)][:paired]
    assert len(left)==full and len(choices)==paired
    return np.concatenate((left,choices.T.ravel()))


def prepare(out,root,cache):
    out.mkdir(exist_ok=True,parents=True)
    counts,hashes,rows,items,freq = candidates(root,cache)
    pair,count = select(rows,freq)
    seq = np.concatenate((np.arange(GENERAL),pair.ravel()))
    source = rows[seq]
    print('Candidates',counts,'eligible keyword tuples',count)
    train = np.memmap(root/'exp_00257/001_corpus/train.bin',mode='r',dtype='<u2')
    requests = dict(first=source[:,:48].copy(),last=source[:,46:70].copy())
    hits = corpus_matches(train,requests,freq)
    omit = hits['first']|hits['last']
    idx = order(omit)
    data = source[idx]
    assert data.shape==(N+P*2,86)
    loc = items[seq]
    with (out/'selection.npz').open('xb') as f:
        np.savez(f,reserve=loc,positions=idx,rows=data,**hits)
    result = dict(sources=hashes,counts=counts,groups=count,tokenizers=tokenizers.__version__,
                  cache=digest(cache/'manifest.json'),file=digest(out/'selection.npz'),
                  excluded={k:int(v.sum()) for k,v in hits.items()})
    with (out/'source.json').open('x') as f:
        json.dump(result,f,sort_keys=True)
    print('Training hits',result['excluded'],'accepted',len(data))


if __name__=='__main__':
    assert __debug__
    prepare(*map(Path,sys.argv[1:]))
