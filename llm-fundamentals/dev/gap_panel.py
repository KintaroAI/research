"""F348. Assign paired, adjacent and interrupted natural histories before selecting records."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from resume_panel import ids
import tokenizers

from audit257 import digest,load
from subword_recheck import corpus_matches
import wordindex_panel as recent
import suffix_panel as old
from recall_panel import BLANK

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00336-subword-gap.json'
CONDITIONS=('Adjacent','Gap32')
PILOT=128
REPORT=2048
SIZE=(PILOT+REPORT)*4


def code():
    return dict(recent.code(),resume_panel=digest(HERE/'resume_panel.py'),gap_panel=digest(HERE/'gap_panel.py'))


def inputs(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    return recent.archives(data,cache)


def archive(candidates,train,freq):
    fields=np.stack([x for _,x in candidates])
    requests=dict(adjacent=fields[:,32:96].copy(),gap=fields[:,:64].copy(),
                  query=fields[:,96:192].copy(),continuation=fields[:,96:].copy())
    hits=corpus_matches(train,requests,freq)
    reject=np.stack(list(hits.values())).any(0)
    return [c for i,c in enumerate(candidates) if not reject[i]],{k:int(x.sum()) for k,x in hits.items()}


def collect(data,cache):
    sources,seen,trainmeta=inputs(data,cache)
    p=recent.paths(data)[257]
    freq=np.asarray(trainmeta['frequencies'])
    pieces=[bytes.fromhex(t) for t in load(p/'pieces.json')]
    train=np.memmap(p/'train.bin',mode='r',dtype='<u2')
    jobs=[(f'data{k:02d}.json',sources[f'data{k:02d}.json']) for k in (*range(42),49)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for hashes in pool.map(old.canonicalized,jobs):
            seen.update(hashes)
    reserved=len(seen)
    print('Reserved',reserved,'earlier stories')
    selected=[]
    all_records=set()
    all_queries=set()
    rng=np.random.default_rng(3481)
    stat={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i in range(42,46):
            name=f'data{i}.json'
            stories=old.read((name,sources[name]))
            s=Counter()
            candidates=[]
            jobs=[(p/'tokenizer.json',stories[k:k+512]) for k in range(0,len(stories),512)]
            for chunk,batch in enumerate(pool.map(ids,jobs)):
                for j,x in enumerate(batch):
                    line=chunk*512+j
                    s['read']+=1
                    if len(x)<226:
                        s['short']+=1
                        continue
                    doc=old.canonical(stories[line])
                    if doc in seen:
                        s['duplicate_story']+=1
                        continue
                    seen.add(doc)
                    offset=int(rng.integers(1,len(x)-224))
                    window=x[offset:offset+224].copy()
                    if BLANK.search(b''.join(pieces[k] for k in window)):
                        s['blank_line']+=1
                        continue
                    records={bytes(window[:64]),bytes(window[32:96])}
                    query=bytes(window[96:192])
                    if len(records)<2 or not records.isdisjoint(all_records) or query in all_queries:
                        s['duplicate_span']+=1
                        continue
                    all_records.update(records)
                    all_queries.add(query)
                    row=dict(shard=name,index=line,doc=doc.hex(),offset=offset)
                    candidates.append((row,window))
            assert s['read']==len(stories)
            s['prospects']=len(candidates)
            print(name,s)
            if candidates:
                eligible,hits=archive(candidates,train,freq)
                s.update({'hit_'+k:v for k,v in hits.items()})
                s['excluded_any_hit']=len(candidates)-len(eligible)
                selected.extend(eligible)
            stat[name]=s
            if len(selected)>=SIZE:
                break
    assert len(selected)>=SIZE,len(selected)
    info=dict(reserved=reserved,shards=stat,available=len(selected))
    rows=[r for r,_ in selected[:SIZE]]
    texts=np.stack([x for _,x in selected[:SIZE]])
    return info,rows,texts


def assignment():
    arrival=np.random.default_rng(3482).permutation(SIZE).reshape(-1,4)
    rng=np.random.default_rng(3483)
    trials=np.concatenate([rng.permutation(PILOT*4),rng.permutation(REPORT*4)+PILOT*4])
    return arrival,trials


def panel(packet,condition):
    """F342 receives only the chosen age of record, intact suffix and targets."""
    assert condition in CONDITIONS
    start=32 if condition=='Adjacent' else 0
    x=packet['windows']
    assert x.shape==(SIZE,224)
    result=np.column_stack((x[:,start:start+64],x[:,96:]))
    return dict(windows=result,arrival=packet['arrival'].copy(),trials=packet['trials'].copy())


def prepare(out,data,cache):
    out.mkdir(exist_ok=True,parents=True)
    info,rows,windows=collect(data,cache)
    order,trial=assignment()
    assert windows.shape==(SIZE,224) and windows.dtype==np.dtype('<u2')
    with (out/'rows.json').open('x') as f:
        json.dump(rows,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    packet=dict(windows=windows,arrival=order,trials=trial)
    hashes={}
    for tag in ('source',*CONDITIONS):
        directory=out if tag=='source' else out/tag
        directory.mkdir(exist_ok=True)
        with (directory/'panel.npz').open('xb') as f:
            np.savez(f,**(packet if tag=='source' else panel(packet,tag)))
        hashes[tag]=digest(directory/'panel.npz')
    info.update(spec=digest(SPEC),code=code(),library=tokenizers.__version__,numpy=np.__version__,
                rows=digest(out/'rows.json'),panels=hashes)
    with (out/'source.json').open('x') as f:
        json.dump(info,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    print('Selected',len(rows),'of',info['available'],info['shards'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    prepare(*map(Path,sys.argv[1:]))
