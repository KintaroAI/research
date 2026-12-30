"""F386. Build an independent repeat of F376 from the remaining open story shard."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import tokenizers

import audit380
import audit383
from audit257 import digest,load
import longrecall_panel as previous
import offset_panel as prior
from recall_panel import BLANK
from resume_panel import ids
from suffix_panel import canonical,canonicalized,read
import width_panel as panel
from width_panel import PILOT,QUESTIONS,BANK,ACTIVE,FILL,select,split

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00374-subword-confirm.json'
F383 = '2108ce9c19ba0b5bc6f97a948b2ada174f74eb6fcfad2d8e2d2d595732f97b52'
SHARD = 'data48.json'


def code():
    return dict(panel.code(),**{k:digest(HERE/(k+'.py')) for k in
                ['width_panel','audit380','audit383','confirm_panel']})


def archives(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    p,shards,seen,train = panel.archives(data,cache)
    p.update({376:data/'exp_00376/001_width',380:data/'exp_00380/001_accept',
              383:data/'exp_00383/001_finalists'})
    audit380.archives(p)
    audit383.archives(p)
    root = p[383]
    assert digest(root/'verified.json')==F383
    results = load(root/'verified.json')
    assert results==load(root/'scores.json') and results['setup']==digest(root/'setup.json')
    cfg = load(root/'setup.json')
    assert cfg['f380']==audit383.F380
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,h in results['raw'].items():
        assert digest(root/(k+'.npz'))==h
    src = load(p[376]/'source.json')
    assert digest(p[376]/'rows.json')==src['rows']
    reserved = {bytes.fromhex(r['doc']) for group in load(p[376]/'rows.json').values() for r in group}
    assert len(reserved)==27008 and reserved.isdisjoint(seen)
    seen.update(reserved)
    return p,shards,seen,train


def candidates(shards,seen,f):
    names = [f'data{k:02d}.json' for k in (*range(48),49)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(canonicalized,[(k,shards[k]) for k in names]):
            seen.update(rows)
    print('Reserved canonical exclusions',len(seen),flush=True)
    docs = read((SHARD,shards[SHARD]))
    stats = Counter(reserved=len(seen),read=len(docs))
    pieces = [bytes.fromhex(x) for x in load(f/'pieces.json')]
    active,fill = [],[]
    streams = [(288,active,np.random.default_rng(3861)),(64,fill,np.random.default_rng(3862))]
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


def plan(pilot):
    n,size = (PILOT,384) if pilot else (QUESTIONS,BANK)
    rng = np.random.default_rng(3864 if pilot else 3865)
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
    rng = np.random.default_rng(3863)
    for name,items in (('active',active),('fill',fill)):
        ix = rng.permutation(len(items))
        rows[name] = [items[j][0] for j in ix]
        packet[name] = np.stack([items[j][1] for j in ix])
    for pilot in (False,True):
        split(packet,pilot)
    prior.write(out/'rows.json',rows)
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,**packet)
    prior.write(out/'source.json',dict(spec=digest(SPEC),code=code(),f383=F383,stats=stats,hits=hits,
            rows=digest(out/'rows.json'),panel=digest(out/'panel.npz'),numpy=np.__version__,
            tokenizers=tokenizers.__version__))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    prepare(*map(Path,sys.argv[1:]))
