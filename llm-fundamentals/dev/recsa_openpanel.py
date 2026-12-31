"""F528. Match fresh name introductions before any locator or reader sees them."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import suffix_panel as names
from subword_recheck import corpus_matches
from audit257 import digest,load

HERE = Path(__file__).resolve().parent
PILOT,REPORT = 16,192
FILL = 370_000_000
SHARDS = [f'data{n}.json' for n in range(42,46)]
EQ = np.testing.assert_array_equal


def origin(root,cache):
    refs,earlier,cfg = names.inputs(root,cache)
    hashes = {k:refs[k] for k in SHARDS}
    paths = ['exp_00325/001_suffix','exp_00413/001_freshnames']
    previous = {}
    for p in paths:
        folder = root/p
        setup = load(folder/'setup.json')
        assert digest(folder/'setup.json')==load(folder/'verified.json')['setup']
        assert digest(folder/'source.json')==setup['source']
        previous[p] = digest(folder/'rows.json')
        assert load(folder/'source.json')['rows']==previous[p]
        earlier.extend(load(folder/'rows.json')['names'])
    info = dict(shards=hashes,previous=previous,code=digest(HERE/'recsa_openpanel.py'),
                dependencies=names.code(),train=cfg['sha'])
    return info,{k for r in earlier for k in (r['doc'],r['template'])},np.array(cfg['frequencies'])


def read_shard(job):
    name,value,f257,f441 = job
    lex = dict(np.load(f441/'pairs.npz'))
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    rows = []
    for i,t in enumerate(names.read((name,value))):
        encoded = None
        for item in names.records(t):
            if encoded is None:
                encoded = tok.encode(t,add_special_tokens=False)
            a,b = encoded.char_to_token(item['first']),encoded.char_to_token(item['target'])
            if a is None or b is None or not 96<=b-a-1<288 or b>900:
                continue
            result = names.encoding(tok,t,item)
            if result is None:
                continue
            meta,x,labels = result
            c = meta['printed']-meta['gap']-1
            if not (lex['labels'][x[:,c]]!=0).all() or not lex['complete'][x[0,c+1]]:
                continue
            if c>=24:
                y = x[0,c-24:c]
                if lex['both'][y].any() or (lex['end'][y[:-1]]&lex['start'][y[1:]]).any():
                    continue
            record = dict(meta,shard=name,index=i,doc=names.canonical(t).hex(),early=bool(c<24),
                          pair=list(meta['pair']))
            rows.append((record,x,labels))
            break
    print(name,len(rows),'later',sum(not r['early'] for r,_,_ in rows),flush=True)
    return rows


def masked(x,lex):
    return np.where(lex['labels'][x]!=0,10000,x).astype('<u2')


def exact_overlap(text,lex,offsets,window,targets):
    # Compare the bytes of the actual masked inputs, including omitted centers.
    pending = set(map(bytes,targets))
    for start in range(0,len(offsets),16384):
        x = masked(text[offsets[start:start+16384,None]+window],lex)
        pending.difference_update(map(bytes,x))
    return np.array([bytes(row) not in pending for row in targets])


def match(records,held,training,text,freq,lex,rng):
    q = np.stack([x[0,-96:] for _,x,_ in records])
    hits = corpus_matches(text,{'recent':q},freq)['recent']
    lookup = masked(q[:,-32:],lex)
    known = exact_overlap(text,lex,training,np.arange(-32,0),lookup)
    pools = defaultdict(lambda:[[],[]])
    seen = set(held)
    questions = set()
    for i,(r,x,labels) in enumerate(records):
        row = bytes(lookup[i])
        if hits[i] or known[i] or row in questions or r['doc'] in seen or r['template'] in seen:
            continue
        seen.update([r['doc'],r['template']])
        questions.add(row)
        key = (r['shard'],tuple(r['pair']),r['gap']//32)
        pools[key][int(not r['early'])].append(i)
    matched = []
    for key in sorted(pools):
        early,later = pools[key]
        matched.extend(zip(rng.permutation(early),rng.permutation(later)))
    info = dict(recent=int(hits.sum()),query=int(known.sum()),matched=len(matched),
                source=len(records),distinct=len(questions))
    print('qualified support',info,flush=True)
    assert len(matched)>=PILOT+REPORT
    ids = rng.permutation(np.array(matched))[:PILOT+REPORT]
    return [records[i] for i in ids.ravel()],info


def compose(pairs,text,f257,rng):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    para = pieces.index(b'\n\n')
    stop = np.array([x.rstrip().endswith((b'.',b'!',b'?')) for x in pieces])
    lead = []
    for n in (PILOT,REPORT):
        lead.extend(rng.permutation(np.tile([0,4096,8192,12288],n//4)))
    rows,hist,cues,labels = [],[],[],[]
    for i,(r,x,tgt) in enumerate(pairs):
        c = x.shape[1]-r['gap']-1
        extra = int(lead[i//2])
        prefix = 1023+extra-x.shape[1]
        assert prefix>=25
        pad = FILL+i*16384
        left = np.r_[text[pad:pad+prefix-1],para].astype('<u2')
        positions = np.arange(c+25,x.shape[1]-31)
        natural = positions[stop[x[0,positions-1]]]
        j = int(rng.choice(natural if len(natural) else positions))
        start = pad+prefix
        right = text[start:start+15360-extra]
        assert start+len(right)<=pad+16384
        pair = np.concatenate([np.tile(left,(2,1)),x[:,:j],np.tile(right,(2,1)),x[:,j:],
                               np.zeros((2,1),dtype='<u2')],1)
        assert pair.shape==(2,16384)
        rows.append(dict(r,lead=extra,pad=pad,prefix=prefix,insert=j,punctuation=bool(len(natural))))
        hist.append(pair)
        labels.append(tgt)
        cues.append(c+prefix)
    return rows,dict(ids=np.stack(hist),cue=np.array(cues),tgt=np.stack(labels),q=np.full(len(rows),16382))


def sources(f441,f520,f522):
    lex = dict(np.load(f441/'pairs.npz'))
    with np.load(f522/'lists.npz') as z,np.load(f520/'mining.npz') as m:
        train = np.r_[lex['pairs'][:,1],z['pairs'][:,1]]
        bank = np.r_[lex['pairs'][:,0],z['source'],m['offset']]
    assert bank.max()+24<FILL and train.max()+1<FILL
    return lex,train,bank


def check(data,rows,text,lex,bank):
    x,cue,q = data['ids'],data['cue'],data['q']
    n = 2*(PILOT+REPORT)
    assert len(x)==n and np.all(q==16382) and n==len(set(r['doc'] for r in rows))
    assert n==len(set(r['template'] for r in rows)) and np.all(cue<q-512)
    EQ(np.arange(16384)==cue[:,None],x[:,0]!=x[:,1])
    EQ(x[:,0,-33:-1],x[:,1,-33:-1])
    for i,(e,l) in enumerate(zip(rows[::2],rows[1::2])):
        assert e['early'] and not l['early'] and e['gap']//32==l['gap']//32
        assert all(e[k]==l[k] for k in ('pair','lead','shard'))
    for group in (rows[:PILOT*2],rows[PILOT*2:]):
        EQ(np.bincount([r['lead']//4096 for r in group]),np.repeat(len(group)//4,4))
    v = masked(x[np.arange(n)[:,None],0,cue[:,None]+np.r_[-24:0,1:25]],lex)
    assert not exact_overlap(text,lex,bank,np.r_[-24:0,1:25],v).any()
    assert len(set(map(bytes,v)))==len(v)
    assert FILL+n*16384<len(text)


def prepare(out,f257,cache,f441,f520,f522,root):
    from subword_common import write
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    cfg,banned,freq = origin(root,cache)
    out.mkdir(exist_ok=True,parents=True)
    if (out/'source.json').exists():
        prior = load(out/'source.json')
        assert all(prior[k]==v for k,v in cfg.items())
        return
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('fork')) as workers:
        results = list(workers.map(read_shard,[(k,cfg['shards'][k],f257,f441) for k in SHARDS]))
    text = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    assert digest(f257/'train.bin')==cfg['train']
    lex,train,bank = sources(f441,f520,f522)
    rng = np.random.default_rng(5281)
    pairs,support = match(sum(results,[]),banned,train,text,freq,lex,rng)
    rows,values = compose(pairs,text,f257,rng)
    check(values,rows,text,lex,bank)
    write(out/'rows.json',rows)
    np.savez(out/'panel.npz',**values)
    cfg.update(rows=digest(out/'rows.json'),panel=digest(out/'panel.npz'),support=support)
    write(out/'source.json',cfg)
