"""F333. Consecutive stream windows independent of which word, if any, comes next."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

from audit257 import digest,load
import recall_panel as prev
import suffix_panel as data325
from subword_recheck import corpus_matches

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00321-subword-wordindex.json'
F329='c63c198601f542f3e69ff15f03d90a4df75c84b0cc9f0509c0e623975d496bb6'
PILOT=2048
REPORT=8192
LENGTH=2593
REACH=2144
BLOCK=64
WIDTH=8


def code():
    return dict(prev.code(),wordindex_panel=digest(HERE/'wordindex_panel.py'))


def paths(data):
    return {**prev.paths(data),329:data/'exp_00329/001_recall'}


def archives(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    shards,seen,training=prev.archives(data,cache)
    fp=paths(data)[329]
    assert digest(fp/'verified.json')==F329
    report=load(fp/'verified.json')
    assert report==load(fp/'scores.json') and report['setup']==digest(fp/'setup.json')
    assert load(fp/'setup.json')['source']==digest(fp/'source.json')
    for name,ext in (('panel','.npz'),('rows','.json')):
        assert digest(fp/(name+ext))==load(fp/'source.json')[name]
    for name,h in report['raw'].items():
        assert digest(fp/(name+'.npz'))==h
    seen.update(bytes.fromhex(row['doc']) for row in load(fp/'rows.json'))
    return shards,seen,training


def positions():
    return REACH+np.arange(WIDTH)*BLOCK


def tails(tokens):
    return tokens[:,positions()[:,None]-96+np.arange(96)].reshape(-1,96)


def stream(job):
    """A blank line *between* non-whitespace stories is two individual LF tokens."""
    name,sha,tokenizer=job
    tok=Tokenizer.from_file(str(tokenizer))
    assert tok.encode('A\n\nA',add_special_tokens=False).ids[1:-1]==[198,198]
    docs=data325.read((name,sha))
    parts=[]
    for offset in range(0,len(docs),512):
        texts=docs[offset:offset+512]
        batch=tok.encode_batch_fast(texts,add_special_tokens=False)
        for text,encoded in zip(texts,batch,strict=True):
            parts.append((data325.canonical(text),np.asarray(encoded.ids,dtype='<u2')))
    return name,parts


def collect(shards,seen,tokenizer):
    jobs=[(f'data{i:02d}.json',shards[f'data{i:02d}.json']) for i in (*range(39),49)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for docs in pool.map(data325.canonicalized,jobs):
            seen.update(docs)
    reserved=len(seen)
    print('Excluded',reserved,'previous stories')
    rng=np.random.default_rng(3331)
    counts=Counter()
    touched={}
    windows=[]
    starts=[]
    rows=[]
    partial=[]
    members=[]
    indices=[]
    n=0
    jobs=[(f'data{i}.json',shards[f'data{i}.json'],tokenizer) for i in range(39,46)]
    lf=np.array([198,198],dtype='<u2')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for base in range(0,len(jobs),3):
            for name,records in pool.map(stream,jobs[base:base+3]):
                for j,(doc,ids) in enumerate(records):
                    touched[name]=j+1
                    if len(ids)==0:
                        counts['empty']+=1
                        continue
                    if doc in seen:
                        counts['prior_or_duplicate']+=1
                        continue
                    seen.add(doc)
                    counts['chosen']+=1
                    if n:
                        partial.append(lf)
                        n+=len(lf)
                    members.append([name,j,doc.hex()])
                    indices.append(n)
                    partial.append(ids)
                    n+=len(ids)
                    if n<2848:
                        continue
                    cut=int(rng.integers(256))
                    words=np.concatenate(partial)
                    ix=np.asarray(indices,dtype='<i4')-cut
                    windows.append(words[cut:cut+LENGTH].copy())
                    starts.append(ix[np.searchsorted(ix,positions(),side='right')-1])
                    rows.append(dict(docs=members,cut=cut))
                    partial,members,indices,n=[],[],[],0
                    if len(windows)==PILOT+REPORT:
                        break
                print('Collected through',name,touched[name],'bundles',len(windows))
                if len(windows)==PILOT+REPORT:
                    break
            if len(windows)==PILOT+REPORT:
                break
    assert len(windows)==PILOT+REPORT,'Not enough natural histories'
    return dict(reserved=reserved,counts=counts,through=touched),rows,np.stack(windows),np.stack(starts)


def prepare(out,data,cache):
    out.mkdir(exist_ok=True,parents=True)
    shards,old,meta=archives(data,cache)
    f=paths(data)[257]
    report,rows,ids,origins=collect(shards,old,f/'tokenizer.json')
    assert ids.shape==(PILOT+REPORT,LENGTH) and ids.dtype==np.dtype('<u2')
    assert origins.shape==(PILOT+REPORT,WIDTH)
    train=np.memmap(f/'train.bin',dtype='<u2',mode='r')
    hits=corpus_matches(train,dict(query=tails(ids)),np.asarray(meta['frequencies']))['query'].reshape(-1,WIDTH)
    print('Exact suffix overlap',hits[:PILOT].sum(),hits[PILOT:].sum())
    with (out/'rows.json').open('x') as f:
        json.dump(rows,f,separators=(',',':'),sort_keys=True)
        f.write('\n')
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,ids=ids,origins=origins,hits=hits)
    report.update(code=code(),spec=digest(SPEC),rows=digest(out/'rows.json'),panel=digest(out/'panel.npz'),
                  library=tokenizers.__version__,numpy=np.__version__)
    with (out/'source.json').open('x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    print('Ready',report['counts'],report['through'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    prepare(*map(Path,sys.argv[1:]))
