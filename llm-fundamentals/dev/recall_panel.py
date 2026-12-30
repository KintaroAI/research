"""F329. Extract independent natural repeats with no visible blank-line boundary."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

from audit257 import load,digest
import suffix_panel as earlier
from subword_recheck import corpus_matches

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00317-subword-recall.json'
F325 = '8a64c6b2294be982578dfdb1c6cb71fb2a4bab4b91261b2dba52bd38837b1128'
BLANK = re.compile(rb'\n[ \t\r]*\n')
SHARDS = list(range(36,46))


def code():
    return dict(earlier.code(),recall_panel=digest(HERE/'recall_panel.py'))


def paths(data):
    return {**earlier.paths(data),325:data/'exp_00325/001_suffix'}


def archives(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    all_shards,prior,train=earlier.inputs(data,cache)
    p=paths(data)
    old=p[325]
    assert digest(old/'verified.json')==F325
    saved=load(old/'verified.json')
    assert saved==load(old/'scores.json') and saved['setup']==digest(old/'setup.json')
    setup=load(old/'setup.json')
    assert setup['source']==digest(old/'source.json')
    for k in (257,258):
        assert digest(p[k]/'verified.json')==setup[f'f{k}']==earlier.VERIFIED[k]
    model=load(p[258]/'verified.json')
    assert digest(p[258]/'terminal.pt')==model['training']['weights']
    assert digest(p[258]/'setup.json')==model['training']['setup']
    assert model==load(p[258]/'scores.json')
    src=load(old/'source.json')
    for k,typ in [('rows','.json'),('panel','.npz')]:
        assert digest(old/(k+typ))==src[k]
    for k,h in saved['raw'].items():
        assert digest(old/(k+'.npz'))==h
    records=load(old/'rows.json')
    for r in records['names']+records['text']:
        prior.append(r)
        if r.get('filler') is not None:
            prior.append(r['filler'])
    return all_shards,{bytes.fromhex(r['doc']) for r in prior},train


def tables(root):
    piece=[bytes.fromhex(z) for z in load(root/'pieces.json')]
    freq=np.array(load(root/'verified.json')['splits']['train']['frequencies'],dtype='i8')
    return piece,freq


class Words:
    """Whole ASCII words. An ID occurring twice anywhere is never a candidate."""
    def __init__(self,piece,freq):
        assert len(freq)==len(piece) and all(piece)
        self.surface=piece
        self.freq=freq
        self.kind=np.array([1 if re.fullmatch(rb' ?[a-z]{3,}',x) else
                            2 if re.fullmatch(rb' ?[A-Z][a-z]{2,}',x) else 0 for x in piece])
        self.kind[np.argsort(-freq,kind='stable')[:100]]=0
        self.spaced=np.array([x.startswith(b' ') for x in piece])
        self.left=np.array([re.match(rb'[A-Za-z0-9_]',x) is None for x in piece])
        self.right=np.array([re.search(rb'[A-Za-z0-9_]$',x) is None for x in piece])

    def valid(self,x):
        m=(self.kind[x]>0)
        m[:,1:]&=self.spaced[x[:,1:]]|self.right[x[:,:-1]]
        m[:,0]&=self.spaced[x[:,0]]
        m[:,:-1]&=self.left[x[:,1:]]
        return m

    def mask(self,history):
        """Retain observed IDs only. No following token used at the suffix edge."""
        assert history.ndim==2 and history.shape[1]==288
        ordered=history.argsort(axis=1)
        values=np.take_along_axis(history,ordered,axis=1)
        dup=values[:,:-1]==values[:,1:]
        distinct=np.ones(history.shape,dtype=bool)
        distinct[:,1:]&=~dup
        distinct[:,:-1]&=~dup
        single=np.empty_like(distinct)
        np.put_along_axis(single,ordered,distinct,axis=1)
        return (self.valid(history)&single)[:,:192].reshape(-1,3,64).copy()


def instance(words,ids):
    """Chronologically first qualifying repeat after the initial 289 IDs."""
    if len(ids)<290:
        return
    x=np.asarray(ids,dtype='<u2')
    valid=words.valid(x[None])[0]
    for j in np.flatnonzero(valid[289:])+289:
        label=x[j]
        hist=x[j-288:j].copy()
        pos=np.flatnonzero(hist==label)
        if len(pos)!=1 or pos[0]>=192:
            continue
        cue=int(pos[0])
        ok=words.mask(hist[None])[0].reshape(3,64)
        if not ok.ravel()[cue] or not ok.any(1).all():
            continue
        if BLANK.search(b''.join(words.surface[int(k)] for k in hist)):
            continue
        return int(j),cue,int(words.kind[label]),hist,int(label)


def shard(job):
    name,sha,f257=job
    words=Words(*tables(f257))
    tok=Tokenizer.from_file(str(f257/'tokenizer.json'))
    text=earlier.read((name,sha))
    records=[]
    checked=0
    for i,t in enumerate(text):
        if not t or (len(t)<290 and t.isascii()):
            continue
        ids=tok.encode(t,add_special_tokens=False).ids
        if len(ids)<290:
            continue
        checked+=1
        hit=instance(words,ids)
        if hit is None:
            continue
        j,cue,kind,x,y=hit
        info=dict(shard=name,index=i,doc=earlier.canonical(t).hex(),target=j,
                  cue=cue,kind=kind,gap=287-cue)
        records.append((info,x,y))
    return records,dict(total=len(text),long=checked,prospects=len(records))


def quota(counts):
    for cap in range(144,-1,-18):
        if all(counts[j,2]>=cap and counts[j,1]>=288-cap for j in range(3)):
            return cap
    raise ValueError(f'Insufficient balanced cases: {counts}')


def cell(record):
    return (record['gap']-96)//64,record['kind']


def sample(data,cache):
    sha,seen,train=archives(data,cache)
    f257=paths(data)[257]
    banned=[(f'data{k:02d}.json',sha[f'data{k:02d}.json']) for k in (*range(36),49)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in pool.map(earlier.canonicalized,banned):
            seen.update(group)
    reserved=len(seen)
    print('Pre-existing stories',reserved)
    records=[]
    totals=Counter()
    discarded=Counter()
    by_shard={}
    # Scan at most two shards concurrently. Only completed prefixes enter selection.
    jobs=[(f'data{k}.json',sha[f'data{k}.json'],f257) for k in SHARDS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for start in range(0,len(jobs),2):
            for k,(rows,counts) in enumerate(pool.map(shard,jobs[start:start+2]),start):
                for info,x,y in rows:
                    doc=bytes.fromhex(info['doc'])
                    if doc in seen:
                        discarded['prior_or_duplicate']+=1
                        continue
                    seen.add(doc)
                    records.append((info,x,y))
                    totals[cell(info)]+=1
                by_shard[jobs[k][0]]=counts
                print('Collected through',jobs[k][0],counts,totals)
                if len(totals)==6 and min(totals.values())>=320:
                    break
            if len(totals)==6 and min(totals.values())>=320:
                break
    assert records
    requests=dict(query=np.stack([x[-96:] for _,x,_ in records]),
                  block=np.stack([x.reshape(-1)[:192].reshape(3,64)[r['cue']//64]
                                  for r,x,_ in records]))
    training=np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    hits=corpus_matches(training,requests,np.array(train['frequencies']))
    bad=hits['query']|hits['block']
    print('Training matches', {k:int(a.sum()) for k,a in hits.items()})
    available=Counter()
    good=[]
    queries=set()
    for i,(r,x,y) in enumerate(records):
        if bad[i]:
            discarded['train']+=1
            continue
        key=x[-96:].tobytes()
        if key in queries:
            discarded['repeated_query']+=1
            continue
        queries.add(key)
        available[cell(r)]+=1
        good.append((r,x,y))
    cap=quota(available)
    selected=[]
    for gap in range(3):
        for case,n in ((1,288-cap),(2,cap)):
            take=[v for v in good if cell(v[0])==(gap,case)][:n]
            assert len(take)==n and n%9==0
            for j,(row,x,y) in enumerate(take):
                selected.append((dict(row,pilot=j<n//9),x,y))
    info=dict(archive=F325,reserved=reserved,scanned=by_shard,discarded=discarded,
              available={f'{k[0]}/{k[1]}':v for k,v in available.items()},cap=cap,
              matches={k:int(v.sum()) for k,v in hits.items()})
    packet=dict(history=np.stack([x for _,x,_ in selected]),
                target=np.array([y for _,_,y in selected],dtype='<u2'))
    return info,[z[0] for z in selected],packet


def prepare(out,data,cache):
    out.mkdir(exist_ok=True,parents=True)
    info,rows,packet=sample(data,cache)
    with (out/'rows.json').open('x') as f:
        json.dump(rows,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,**packet)
    info.update(spec=digest(SPEC),code=code(),rows=digest(out/'rows.json'),
                panel=digest(out/'panel.npz'),numpy=np.__version__,library=tokenizers.__version__)
    with (out/'source.json').open('x') as f:
        json.dump(info,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    print('Ready',info)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    prepare(*map(Path,sys.argv[1:]))
