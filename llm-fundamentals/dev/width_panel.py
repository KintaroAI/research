"""F376. Independent, interrupted natural stories with unseen paired banks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import tokenizers

from audit257 import digest,load
import longrecall_panel as previous
import offset_panel as prior
from recall_panel import BLANK
from resume_panel import ids
from suffix_panel import canonical,canonicalized,read
from wordindex_panel import paths

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00364-subword-width.json'
PILOT = 256
QUESTIONS = 3840
BANK = 24576
ACTIVE,FILL = PILOT+QUESTIONS,PILOT+BANK-QUESTIONS//2
F370 = 'b0c4504494c7837de418d631fdb7617a1458871874a828d34daeec27c1e62b4c'
SHARD = 'data47.json'


def code():
    return dict(previous.code(),offset_panel=digest(HERE/'offset_panel.py'),
                width_panel=digest(HERE/'width_panel.py'))


def archives(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    shards,seen,train = previous.inputs(data,cache)
    p = dict(paths(data))
    p[360] = data/'exp_00360/001_longrecall'
    p[370] = data/'exp_00370/001_offset'
    for i,h in ((360,prior.PINS['360']),(370,F370)):
        src = p[i]
        assert digest(src/'verified.json')==h
        result = load(src/'verified.json')
        assert result==load(src/'scores.json') and digest(src/'setup.json')==result['setup']
        cfg = load(src/'setup.json')
        for k,sha in cfg['code'].items():
            assert digest(HERE/(k+'.py'))==sha
        assert digest(src/'source.json')==cfg['source']
        prep = load(src/'source.json')
        assert digest(src/'rows.json')==prep['rows'] and digest(src/'panel.npz')==prep['panel']
        for k,sha in result['raw'].items():
            assert digest(src/(k+'.npz'))==sha
        docs = {bytes.fromhex(x['doc']) for group in load(src/'rows.json').values() for x in group}
        assert len(docs)==(25856 if i==360 else 49152)
        seen.update(docs)
    assert digest(p[370]/'Random-4096.pt')==result['training']['hashes']['Random-4096']
    assert result['training']['steps']==4096 and result['report']['read']
    return p,shards,seen,train


def candidates(shards,seen,f):
    names = [f'data{k:02d}.json' for k in (*range(47),49)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(canonicalized,[(k,shards[k]) for k in names]):
            seen.update(rows)
    print('Reserved canonical exclusions',len(seen),flush=True)
    docs = read((SHARD,shards[SHARD]))
    stats = Counter(reserved=len(seen),read=len(docs))
    pieces = [bytes.fromhex(x) for x in load(f/'pieces.json')]
    active,fill = [],[]
    streams = [(288,active,np.random.default_rng(3761)),(64,fill,np.random.default_rng(3762))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(f/'tokenizer.json',docs[j:j+512]) for j in range(0,len(docs),512)]
        for i,batch in enumerate(pool.map(ids,jobs)):
            for j,x in enumerate(batch):
                index = i*512+j
                if len(x)<194:
                    stats['short'] += 1
                    continue
                doc = canonical(docs[index])
                if doc in seen:
                    stats['reserved_or_duplicate'] += 1
                    continue
                seen.add(doc)
                for size,rows,rng in streams:
                    if len(x)<size+2:
                        continue
                    start = int(rng.integers(1,len(x)-size))
                    piece = x[start:start+size].copy()
                    if BLANK.search(b''.join(pieces[t] for t in piece)):
                        stats[f'blank_{size}'] += 1
                        continue
                    rows.append((dict(shard=SHARD,index=index,offset=start,doc=doc.hex()),piece))
                    stats[f'prospects_{size}'] += 1
    return active,fill,dict(stats)


def select(active,fill):
    docs,records,questions = set(),set(),set()
    rows,others = [],[]
    for item,x in active:
        keys = {bytes(x[96-g:160-g]) for g in (0,32,96)}
        question = bytes(x[160:256])
        if item['doc'] in docs or len(keys)!=3 or keys & records or question in questions:
            continue
        records.update(keys)
        questions.add(question)
        docs.add(item['doc'])
        rows.append((item,x))
        if len(rows)==ACTIVE:
            break
    for item,x in fill:
        if item['doc'] in docs or bytes(x) in records:
            continue
        docs.add(item['doc'])
        records.add(bytes(x))
        others.append((item,x))
        if len(others)==FILL:
            break
    return rows,others


def split(packet,pilot):
    take = slice(0,PILOT) if pilot else slice(PILOT,None)
    active,fill = packet['active'][take],packet['fill'][take]
    assert active.shape==(PILOT if pilot else QUESTIONS,288)
    assert fill.shape==(PILOT if pilot else BANK-QUESTIONS//2,64)
    return active,fill


def plan(pilot):
    n,size = (PILOT,384) if pilot else (QUESTIONS,BANK)
    rng = np.random.default_rng(3764 if pilot else 3765)
    bank,query = [],[]
    shared = n+np.arange(size-n//2)
    for start in (0,n//2):
        bank.append(rng.permutation(np.r_[start+np.arange(n//2),shared]))
        query.append(rng.permutation(n))
    return dict(bank=np.asarray(bank,dtype='i4'),query=np.asarray(query,dtype='i4'))


def prepare(out,data,cache):
    out.mkdir(exist_ok=True,parents=True)
    p,shards,seen,meta = archives(data,cache)
    a,b,stats = candidates(shards,seen,p[257])
    del seen
    print(SHARD,stats,flush=True)
    mem = np.memmap(p[257]/'train.bin',mode='r',dtype='<u2')
    a,b,hits = previous.extract(a,b,mem,np.asarray(meta['frequencies']))
    active,fill = select(a,b)
    print('Exact training matches',hits,'selected',len(active),len(fill),flush=True)
    assert len(active)==ACTIVE and len(fill)==FILL, 'Insufficient eligible stories'
    rows,packet = {},{}
    rng = np.random.default_rng(3763)
    for name,items in (('active',active),('fill',fill)):
        ix = rng.permutation(len(items))
        rows[name] = [items[j][0] for j in ix]
        packet[name] = np.stack([items[j][1] for j in ix])
    for pilot in (False,True):
        split(packet,pilot)
    prior.write(out/'rows.json',rows)
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,**packet)
    prior.write(out/'source.json',dict(spec=digest(SPEC),code=code(),f370=F370,stats=stats,hits=hits,
            rows=digest(out/'rows.json'),panel=digest(out/'panel.npz'),numpy=np.__version__,
            tokenizers=tokenizers.__version__))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    prepare(*map(Path,sys.argv[1:]))
