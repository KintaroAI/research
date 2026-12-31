"""F478. Balanced source and absence probes from separate open stories."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import tokenizers

from audit257 import digest,load
from freshnames_panel import PINS,documents
from recall_panel import BLANK
from resume_panel import ids
import suffix_panel as old
from subword_recheck import corpus_matches

N = 49152
SHARDS = ('data41.json','data45.json')
PILOT = 128
SIZES = (3072,2560,2048,1536)
PREVIOUS = dict(PINS)
PREVIOUS.update({
    329: ('recall','c63c198601f542f3e69ff15f03d90a4df75c84b0cc9f0509c0e623975d496bb6'),
    333: ('wordindex','e4cda5af8c27a379e3046eb68d402917e9a7f282253fb85a1ff77199dbe92f08'),
    342: ('resume','5ce5a14c4ecbfd0f7cc7738d72fa57f008118ae7cfb150e09152c6b94246610d'),
    360: ('longrecall','682c9a865720b4b97e957ac273f7310e4816356697f634e8a88fbd3482a71e23'),
    370: ('offset','b0c4504494c7837de418d631fdb7617a1458871874a828d34daeec27c1e62b4c'),
    413: ('freshnames','870f9092c6b0be03ceecfe3870ccb5611adafd2adf7db63776e077e7696ac284'),
})
eq = np.testing.assert_array_equal


def inputs(root):
    paths = old.paths(root)
    seen = set()
    for k,pin in old.SETUPS.items():
        path = paths[k]/'setup.json'
        assert digest(path)==pin
        cfg = load(path)
        seen.update(documents([cfg['rows'],cfg['pilot']]))
        if k==235:
            shards = {**cfg['selection']['excluded'],**cfg['selection']['shards']}
            assert set(shards)=={f'data{i:02d}.json' for i in range(50)}
    for k,(key,pin) in PREVIOUS.items():
        path = root/f'exp_{k:05d}'/('001_'+key)
        assert digest(path/'verified.json')==pin
        assert digest(path/'setup.json')==load(path/'verified.json')['setup']
        cfg = load(path/'setup.json')
        assert digest(path/'source.json')==cfg['source']
        if k==363:
            assert digest(path/'panel.json')==cfg['panel']
            rows = load(path/'panel.json')
        else:
            assert digest(path/'rows.json')==load(path/'source.json')['rows']
            rows = load(path/'rows.json')
        exclusions = set(documents(rows))
        if k==333:
            exclusions = {bytes.fromhex(doc) for r in rows for _,_,doc in r['docs']}
        if k==342:
            history = exclusions
            assert len(history)==8704
            continue
        assert exclusions
        seen.update(exclusions)
    corpus = paths[257]
    assert digest(corpus/'verified.json')==old.VERIFIED[257]
    verified = load(corpus/'verified.json')
    assert digest(corpus/'setup.json')==verified['setup']
    for name,h in load(corpus/'setup.json')['artifacts'].items():
        assert digest(corpus/name)==h
    train = verified['splits']['train']
    assert digest(corpus/'train.bin')==train['sha']
    return corpus,shards,seen,history,np.array(train['frequencies'])


def windows(corpus,shards,seen,history):
    """Exclusion-only scan on other shards. Never inspect a closed evaluation."""
    pieces = [bytes.fromhex(p) for p in load(corpus/'pieces.json')]
    docs = {k:old.read((k,shards[k])) for k in SHARDS}
    pool = set(old.canonical(x) for seq in docs.values() for x in seq)-seen
    prospect,stats = {},{}
    with ProcessPoolExecutor(max_workers=4) as jobs:
        for part in jobs.map(old.canonicalized,[(k,h) for k,h in shards.items() if k not in SHARDS]):
            pool.difference_update(part)
        print('Eligible documents',len(pool),flush=True)
        for i,k in enumerate(SHARDS):
            count = Counter()
            streams = [(size,[],np.random.default_rng([4781,i,size])) for size in (352,128)]
            texts = docs[k]
            batches = [(corpus/'tokenizer.json',texts[j:j+512]) for j in range(0,len(texts),512)]
            for j,batch in enumerate(jobs.map(ids,batches)):
                for r,seq in enumerate(batch):
                    idx = 512*j+r
                    token = old.canonical(texts[idx])
                    count['read'] += 1
                    if token not in pool:
                        count['excluded_or_duplicate'] += 1
                        continue
                    pool.remove(token)
                    if len(seq)<194:
                        count['short'] += 1
                        continue
                    for size,items,rng in streams:
                        if len(seq)<size+2:
                            continue
                        # Additional qualification before sampling. F342 had used
                        # most of one shard's spare capacity. Exclude its selected
                        # stories from questions and pilots, allow distractors.
                        if size==352 and token in history:
                            count['reserved_F342'] += 1
                            continue
                        pos = int(rng.integers(1,len(seq)-size))
                        cut = seq[pos:pos+size].copy()
                        if BLANK.search(b''.join(pieces[t] for t in cut)):
                            count['paragraph_'+str(size)] += 1
                            continue
                        meta = dict(shard=k,index=idx,doc=token.hex(),offset=pos)
                        items.append((meta,cut))
                        count['candidates_'+str(size)] += 1
            for size,items,_ in streams:
                np.random.default_rng([4782,i,size]).shuffle(items)
                prospect[k,size] = items
            stats[k] = dict(count)
            print('Draws',k,stats[k],flush=True)
    return prospect,stats


def filtered(corpus,prospect,freq):
    """One train scan, rejecting an example on any of its required windows."""
    groups = {}
    for (k,width),pool in prospect.items():
        x = np.stack([v for _,v in pool])
        cuts = (x[:,:64],x[:,64:128])
        if width==352:
            cuts += (x[:,224:320],x[:,224:],x[:,320:])
        groups[k,width] = cuts
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    hits = corpus_matches(train,{(key,i):a for key,g in groups.items()
                                 for i,a in enumerate(g)},freq)
    out = {}
    for key,cuts in groups.items():
        match = np.stack([hits[key,i] for i in range(len(cuts))])
        rejected = match.any(axis=0)
        prospect[key] = [r for r,h in zip(prospect[key],rejected,strict=True) if not h]
        out[str(key)] = dict(hits=match.sum(1).tolist(),removed=int(rejected.sum()))
    return out


def arrange(n):
    """Active stories occupy complementary positions by origin in the two banks."""
    bank,ask = [],[]
    for b in (0,1):
        ix = np.arange(n).reshape(2,2,-1)[:,b].ravel()
        source = np.r_[ix,np.arange(n,N+n//2)]
        bank.append(np.random.default_rng([4783,b]).permutation(source))
        ask.append(np.random.default_rng([4784,b]).permutation(n))
    return dict(bank=np.asarray(bank,'i4'),ask=np.asarray(ask,'i4'))


def material(data,b):
    return np.vstack((data['active'][:,:128],data['fill']))[data['bank'][b]]


def release(data,b):
    y = np.full(len(data['active'])+len(data['fill']),-1,'i4')
    y[data['bank'][b]] = np.arange(N)
    return y[data['ask'][b]]


def check(data,rows,seen,history):
    n = len(data['active'])
    assert n in SIZES
    assert data['pilot'].shape==(2*PILOT,352) and data['active'].shape==(n,352)
    assert data['fill'].shape==(N-n//2,128)
    keys = ('active','pilot','fill')
    all_docs = set(documents(rows))
    assert len(all_docs)==N+n//2+2*PILOT and all_docs.isdisjoint(seen)
    for k in keys:
        assert len(rows[k])==len(data[k]) and data[k].dtype==np.uint16
        assert [r['shard'] for r in rows[k]]==[shard for shard in SHARDS for _ in range(len(data[k])//2)]
    questions = np.vstack((data['active'],data['pilot']))
    x = np.vstack((questions[:,:128],data['fill']))
    for z in (questions[:,224:320],questions[:,320:],x,x[:,64:]):
        assert len(set(map(bytes,z)))==len(z)
    flags = []
    for b in (0,1):
        ask = data['ask'][b]
        eq(np.sort(ask),np.arange(n))
        y = release(data,b)
        bank = material(data,b)
        assert len(set(map(bytes,bank)))==N
        known = data['active'][ask,:128]
        eq(bank[y[y>=0]],known[y>=0],strict=True)
        assert set(map(bytes,bank[:,64:])).isdisjoint(map(bytes,known[y<0,64:]))
        flags.append((y>=0)[np.argsort(ask)])
        assert (flags[-1].reshape(2,-1).sum(1)==n//4).all()
    eq(flags[0],~flags[1])
    counts = {k:len(set(documents(rows[k])) & history) for k in keys}
    assert counts['pilot']==counts['active']==0
    return counts


def select(n,prospect):
    docs,anchors,queries,targets = set(),set(),set(),set()
    rows = dict(pilot=[],active=[],fill=[])
    parts = {k:[] for k in rows}
    for label,width,count in [('pilot',352,PILOT),('active',352,n//2),('fill',128,N//2-n//4)]:
        for k in SHARDS:
            added = 0
            for info,seq in prospect[k,width]:
                doc,anchor = info['doc'],bytes(seq[64:128])
                if doc in docs or anchor in anchors:
                    continue
                if width==352:
                    q,y = bytes(seq[224:320]),bytes(seq[320:])
                    if q in queries or y in targets:
                        continue
                    queries.add(q)
                    targets.add(y)
                docs.add(doc)
                anchors.add(anchor)
                rows[label].append(info)
                parts[label].append(seq)
                added += 1
                if added==count:
                    break
            if added!=count:
                return None
    data = {k:np.stack(v) for k,v in parts.items()}
    data.update(arrange(n))
    return data,rows


def prepare(root):
    corpus,shards,seen,history,freq = inputs(root)
    prospect,stats = windows(corpus,shards,seen,history)
    hits = filtered(corpus,prospect,freq)
    for n in SIZES:
        selected = select(n,prospect)
        if selected is not None:
            data,rows = selected
            counts = check(data,rows,seen,history)
            print('Selected',n,'F342 distractor qualification',counts,flush=True)
            return data,rows,dict(stats=stats,hits=hits,shards=shards,n=n,excluded=len(seen),
                                  tokenizers=tokenizers.__version__,F342_distractors_only=counts)
    raise ValueError('Too few eligible disjoint sources for 1,536 balanced questions.')
