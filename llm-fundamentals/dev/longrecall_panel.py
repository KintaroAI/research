"""F360. Fresh pairs of an active story and two memories, with three passage ages."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers

from audit257 import digest, load
import gap_panel as previous
from recall_panel import BLANK
from resume_panel import ids
from subword_recheck import corpus_matches

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00348-subword-longrecall.json'
ACTIVE, FILLER, PILOT = 1792, 24064, 256
SIZES, GAPS = (6144, 24576), (0, 32, 96)


def code():
    return dict(previous.code(), longrecall_panel=digest(HERE/'longrecall_panel.py'))


def inputs(data, cache):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    return previous.inputs(data, cache)


def extract(candidates, background, train, freq):
    """Find exact training hits in either role with one scan of F257."""
    requests = {}
    if candidates:
        x = np.stack([z for _,z in candidates])
        requests = {str(g):x[:,96-g:160-g].copy() for g in GAPS}
        requests.update(query=x[:,160:256].copy(), continuation=x[:,160:].copy())
    if background:
        requests['fill'] = np.stack([z for _,z in background])
    hits = corpus_matches(train, requests, freq)
    summary = {k:int(v.sum()) for k,v in hits.items()}
    if background:
        mask = hits.pop('fill')
        background = [v for j,v in enumerate(background) if not mask[j]]
    if candidates:
        bad = np.stack(list(hits.values())).any(0)
        summary['any_active'] = int(bad.sum())
        candidates = [v for j,v in enumerate(candidates) if not bad[j]]
    return candidates, background, summary


def separate(active, fillers):
    """Retain qualified active stories first, then unique distractors from other documents."""
    docs, records, queries = set(),set(),set()
    selected, shared = [],[]
    for row,x in active:
        keys = {bytes(x[96-g:160-g]) for g in GAPS}
        q = bytes(x[160:256])
        if len(keys) < 3 or not records.isdisjoint(keys) or q in queries or row['doc'] in docs:
            continue
        selected.append((row,x))
        records.update(keys)
        queries.add(q)
        docs.add(row['doc'])
        if len(selected) == ACTIVE:
            break
    for row,x in fillers:
        if bytes(x) in records or row['doc'] in docs:
            continue
        shared.append((row,x))
        docs.add(row['doc'])
        records.add(bytes(x))
        if len(shared) == FILLER:
            break
    return selected, shared


def collect(data, cache):
    shards, seen, stats = inputs(data, cache)
    f = previous.recent.paths(data)[257]
    train = np.memmap(f/'train.bin', mode='r', dtype='<u2')
    pieces = [bytes.fromhex(t) for t in load(f/'pieces.json')]
    freq = np.asarray(stats['frequencies'])
    names = [f'data{k:02d}.json' for k in (*range(46),49)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for hashes in pool.map(previous.old.canonicalized, [(k,shards[k]) for k in names]):
            seen.update(hashes)
    reserved = len(seen)
    print('Reserved',reserved,'canonical stories')
    rng = [np.random.default_rng(k) for k in (3601,3602)]
    active, fillers = [],[]
    metadata = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i in range(46,49):
            name = f'data{i}.json'
            strings = previous.old.read((name,shards[name]))
            jobs = [(f/'tokenizer.json', strings[j:j+512]) for j in range(0,len(strings),512)]
            s = Counter()
            a, b = [],[]
            for idx, batch in enumerate(pool.map(ids, jobs)):
                for j, token in enumerate(batch):
                    line = idx*512+j
                    s['read'] += 1
                    if len(token) < 194:
                        s['short_both'] += 1
                        continue
                    doc = previous.old.canonical(strings[line])
                    if doc in seen:
                        s['repeated'] += 1
                        continue
                    seen.add(doc)
                    for random, rows, width in zip(rng, (a,b), (288,64), strict=True):
                        if len(token) <= width+1:
                            s['short_active'] += 1
                            continue
                        cut = int(random.integers(1,len(token)-width))
                        x = token[cut:cut+width].copy()
                        if BLANK.search(b''.join(pieces[t] for t in x)):
                            s['blank_'+str(width)] += 1
                            continue
                        rows.append((dict(shard=name,index=line,doc=doc.hex(),offset=cut),x))
            assert s['read'] == len(strings)
            s.update(prospects_active=len(a), prospects_fill=len(b))
            a,b,hits = extract(a,b,train,freq)
            s.update({'hits_'+k:v for k,v in hits.items()})
            active.extend(a)
            fillers.extend(b)
            first, other = separate(active,fillers)
            s.update(selected_active=len(first), selected_fill=len(other))
            metadata[name] = dict(s)
            print(name,dict(s))
            if len(first) == ACTIVE and len(other) == FILLER:
                break
    assert len(first) == ACTIVE and len(other) == FILLER, (len(first),len(other))
    order = np.random.default_rng(3603)
    rows, packet = {}, {}
    for k, samples in [('active',first),('fill',other)]:
        perm = order.permutation(len(samples))
        rows[k] = [samples[i][0] for i in perm]
        packet[k] = np.stack([samples[i][1] for i in perm])
    return rows, packet, dict(shards=metadata, reserved=reserved)


def split(packet, pilot):
    index = slice(0,PILOT) if pilot else slice(PILOT,None)
    active, fillers = packet['active'][index], packet['fill'][index]
    assert active.shape == (PILOT if pilot else 1536,288)
    assert fillers.shape == (PILOT if pilot else 23808,64)
    return active, fillers


def assignments(pilot):
    n = PILOT if pilot else 1536
    rng = np.random.default_rng(3604 if pilot else 3605)
    plans = {}
    for size in ((384,) if pilot else SIZES):
        banks, requests = [], []
        for start in (0,n//2):
            shared = n+np.arange(size-n//2)
            banks.append(rng.permutation(np.r_[start+np.arange(n//2), shared]))
            requests.append(rng.permutation(n))
        plans[size] = dict(bank=np.asarray(banks, dtype='i4'), query=np.asarray(requests, dtype='i4'))
    return plans


def headers(active, gap):
    assert gap in GAPS
    return active[:,96-gap:160-gap].copy()


def prepare(out, data, cache):
    out.mkdir(exist_ok=True, parents=True)
    rows, packet, metadata = collect(data, cache)
    for flag in (True,False):
        split(packet, flag)
    with (out/'rows.json').open('x') as f:
        json.dump(rows,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    with (out/'panel.npz').open('xb') as f:
        np.savez(f, **packet)
    metadata.update(spec=digest(SPEC), code=code(), rows=digest(out/'rows.json'),
                    panel=digest(out/'panel.npz'), library=tokenizers.__version__,
                    numpy=np.__version__)
    with (out/'source.json').open('x') as f:
        json.dump(metadata,f,sort_keys=True,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    prepare(*map(Path,sys.argv[1:]))
