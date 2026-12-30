"""F370. Collect a training-only 96-subword interruption task and fixed hard negatives."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import tokenizers

import rare_index
from audit257 import digest,load
from recall_panel import BLANK
from resume_panel import ids
from story_corpus import canonical
from subword_recheck import corpus_matches
from suffix_panel import read

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00358-subword-offset.json'
FIT,DEV,FILL = 32768,2048,14336
SIZES = (2048,12288,16384)
PINS = {'257':'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
        '360':'682c9a865720b4b97e957ac273f7310e4816356697f634e8a88fbd3482a71e23',
        '365':'064289a56d6c8a48d0728f72fe9b3074e9fbeb51410a25b52e2c33ade3b5581a'}
eq = np.testing.assert_array_equal


def code():
    names = ('offset_panel','rare_index','recall_panel','resume_panel','audit257',
             'story_corpus','subword_recheck','suffix_panel','recheck_archive')
    return {k:digest(HERE/(k+'.py')) for k in names}


def write(path,value):
    with path.open('x') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write('\n')


def inputs(data,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    p = {k:data/f'exp_{k:05d}'/('001_'+v) for k,v in
         ((257,'corpus'),(360,'longrecall'),(365,'prekeys'))}
    for i,d in p.items():
        assert digest(d/'verified.json')==PINS[str(i)]
        report = load(d/'verified.json')
        assert report==load(d/'scores.json') and report['setup']==digest(d/'setup.json')
        cfg = load(d/'setup.json')
        if i==257:
            for name,h in cfg['artifacts'].items():
                assert digest(d/name)==h
            assert digest(cache/'manifest.json')==cfg['manifest']
            assert digest(d/'train.bin')==report['splits']['train']['sha']
        else:
            assert cfg['f257']==PINS['257']
            for name,h in cfg['code'].items():
                assert digest(HERE/(name+'.py'))==h
    src = p[360]
    label = load(src/'source.json')
    assert digest(src/'source.json')==load(src/'setup.json')['source']
    assert digest(src/'rows.json')==label['rows'] and digest(src/'panel.npz')==label['panel']
    forbidden = {row['doc'] for group in load(src/'rows.json').values() for row in group}
    assert len(forbidden)==25856
    return p,forbidden,load(cache/'manifest.json')['shards']


def extract(p,shards,pieces,excluded,dev):
    wanted = DEV if dev else FIT
    rng = np.random.default_rng(3702 if dev else 3701)
    active,fill = [],[]
    track = {}
    names = range(16,20) if dev else range(2,16)
    used = set(excluded)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i in names:
            name = f'data{i:02d}.json'
            docs = read((name,shards[name]))
            jobs = [(p/'tokenizer.json',docs[j:j+512]) for j in range(0,len(docs),512)]
            stats = Counter()
            for b,tokens in enumerate(pool.map(ids,jobs)):
                for j,seq in enumerate(tokens):
                    stats['documents'] += 1
                    if len(seq)<(194 if dev else 290):
                        stats['short'] += 1
                        continue
                    pos = 512*b+j
                    doc = canonical(docs[pos]).hex()
                    if doc in used:
                        stats['duplicate'] += 1
                        continue
                    used.add(doc)
                    roles = [(288,active)] if len(seq)>=290 else []
                    if dev:
                        roles.append((64,fill))
                    for width,target in roles:
                        start = int(rng.integers(1,len(seq)-width))
                        example = seq[start:start+width].copy()
                        if BLANK.search(b''.join(pieces[t] for t in example)):
                            stats[f'blank_{width}'] += 1
                            continue
                        row = dict(shard=name,index=pos,doc=doc,offset=start)
                        target.append((row,example))
                        stats[f'candidates_{width}'] += 1
            track[name] = dict(stats)
            print(name,len(active),'active candidates',len(fill),'other candidates',flush=True)
            if len(active)>=wanted+128 and (not dev or len(fill)>DEV+FILL+128):
                break
    return active,fill,track


def select(candidates,flags,limit,docs,records,queries):
    keep = []
    rejected = Counter()
    for (row,z),in_train in zip(candidates,flags,strict=True):
        identity,r,q = row['doc'],bytes(z[:64]),bytes(z[160:256])
        if not in_train:
            rejected['outside_training'] += 1
        elif identity in docs:
            rejected['document'] += 1
        elif r in records or (q and q in queries):
            rejected['record_or_query'] += 1
        else:
            docs.add(identity)
            records.add(r)
            if q:
                queries.add(q)
            keep.append((row,z))
        if len(keep)==limit:
            break
    assert len(keep)==limit,(len(keep),limit,dict(rejected))
    return keep,dict(rejected)


def assignments(rng):
    result = {}
    for n in SIZES:
        result['bank_'+str(n)] = rng.permutation(n).astype('i4')
        result['query_'+str(n)] = rng.permutation(DEV).astype('i4')
    return result


def negatives(records,observed,letters):
    assert len(records)==len(observed)
    n = len(records)
    index = rare_index.Rare(records,letters)
    best,used = index.batch(observed)
    hard = np.array([[v for v in row if v!=i][:2] for i,row in enumerate(best)],dtype='i4')
    rng = np.random.default_rng(3704)
    other = np.empty_like(hard)
    for i in range(n):
        a = rng.choice(n-1,2,replace=False)
        other[i] = a+(a>=i)
    for x in (hard,other):
        assert x.shape==(n,2) and not (x==np.arange(n)[:,None]).any()
        assert (x[:,0]!=x[:,1]).all() and x.min()>=0 and x.max()<n
    return dict(Hard=hard,Random=other,mined=best,visits=used)


def prepare(out,data,cache):
    out.mkdir(exist_ok=True,parents=True)
    p,forbidden,shards = inputs(data,cache)
    f = p[257]
    pieces = [bytes.fromhex(s) for s in load(f/'pieces.json')]
    a,_,first = extract(f,shards,pieces,forbidden,False)
    b,c,second = extract(f,shards,pieces,forbidden,True)
    candidates = dict(fit=a,dev=b,fill=c)
    x = {k:np.stack([r[1] for r in v]) for k,v in candidates.items()}
    train = np.memmap(f/'train.bin',dtype='<u2',mode='r')
    freq = np.asarray(load(f/'verified.json')['splits']['train']['frequencies'])
    hits = corpus_matches(train,x,freq)
    print('Candidate windows in F257 train', {k:int(v.sum()) for k,v in hits.items()},flush=True)
    rng = np.random.default_rng(3703)
    docs,records,queries = set(forbidden),set(),set()
    rows,packet,omitted = {},{},{}
    for key,count in [('fit',FIT),('dev',DEV),('fill',FILL)]:
        ordered,omitted[key] = select(candidates[key],hits[key],count,docs,records,queries)
        order = rng.permutation(count)
        rows[key] = [ordered[i][0] for i in order]
        packet[key] = np.stack([ordered[i][1] for i in order])
    assert len(docs)-len(forbidden)==len(records)==FIT+DEV+FILL and len(queries)==FIT+DEV
    packet.update(assignments(rng))
    fit = packet['fit']
    packet.update(negatives(fit[:,:64],fit[:,160:256],rare_index.alphabet(pieces)))
    print('Mined',len(fit),'independent queries',omitted,flush=True)
    write(out/'rows.json',rows)
    with (out/'panel.npz').open('xb') as f:
        np.savez(f,**packet)
    write(out/'source.json',dict(spec=digest(SPEC),code=code(),pins=PINS,
           shards={**first,**second},omitted=omitted,rows=digest(out/'rows.json'),
           panel=digest(out/'panel.npz'),tokenizers=tokenizers.__version__,numpy=np.__version__))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    prepare(*map(Path,sys.argv[1:]))
