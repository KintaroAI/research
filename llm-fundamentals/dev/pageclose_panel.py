"""F460. Endings strictly beyond earlier F386 windows. No labels enter the index."""
import numpy as np
import tokenizers

from audit257 import load
from audit329 import arrays
import repfold_panel
import timecheck_panel
from subword_recheck import corpus_matches
from recall_panel import BLANK

eq = np.testing.assert_array_equal
STOPS = (52,56,60,64)
BLOCK = 384
ARMS = ('Pages','Half','Cap','Catch')


def screening(paths):
    (old,fill,plan),used = timecheck_panel.restore(paths,386)
    earlier = load(paths[376]/'rows.json')
    old_docs = {r['doc'] for group in earlier.values() for r in group}
    assert len(old_docs)==len(used)==27008 and old_docs.isdisjoint(used)
    whole = arrays(paths[386]/'panel.npz')['active']
    prior = arrays(paths[376]/'panel.npz')['active']
    targets = set(map(bytes,np.vstack((whole,prior))[:,256:]))
    prompts = set(map(bytes,np.vstack((whole,prior))[:,160:256]))
    # Old gap-32 windows remain distractors at the addresses of ineligible questions.
    pool = np.vstack((old[:,:128],fill))
    previous = {}
    for j,row in enumerate(pool):
        previous.setdefault(bytes(row[64:]),set()).add(j)
    rows = load(paths[386]/'rows.json')['active']
    docs = timecheck_panel.read(timecheck_panel.SHARDS[386])
    tok = tokenizers.Tokenizer.from_file(str(paths[257]/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(paths[257]/'pieces.json')]
    ends = np.zeros((len(rows),352),'<u2')
    start = np.full(len(rows),-1,'i4')
    fresh = np.zeros(len(rows),bool)
    stats = {'length':0,'blank':0,'duplicate':0}
    for i in range(0,len(rows),512):
        batch = rows[i:i+512]
        encoded = tok.encode_batch_fast([docs[r['index']] for r in batch],add_special_tokens=False)
        for j,(item,t) in enumerate(zip(batch,encoded,strict=True),i):
            x = np.asarray(t.ids,dtype='<u2')
            off = item['offset']
            eq(x[off:off+288],whole[j])
            if len(x)<354 or len(x)-32<off+288:
                continue
            stats['length'] += 1
            y = x[-352:]
            if BLANK.search(b''.join(pieces[k] for k in y)):
                stats['blank'] += 1
                continue
            if (bytes(y[320:]) in targets or bytes(y[224:320]) in prompts or
                    previous.get(bytes(y[64:128]),set())-{j-256}):
                stats['duplicate'] += 1
                continue
            ends[j] = y
            start[j] = len(x)-352
            fresh[j] = len(x)-128>=off+288
    return pool,plan,ends,start,fresh,stats


def prepare(paths):
    pool,plan,ends,start,fresh,stats = screening(paths)
    take = np.flatnonzero(start>=0)
    x = ends[take]
    train = np.memmap(paths[257]/'train.bin',mode='r',dtype='<u2')
    freq = np.asarray(load(paths[257]/'verified.json')['splits']['train']['frequencies'])
    windows = {'prior':x[:,:64],'anchor':x[:,64:128],'query':x[:,224:320],
               'pair':x[:,224:],'target':x[:,320:]}
    hits = corpus_matches(train,windows,freq)
    stats['training'] = {k:int(v.sum()) for k,v in hits.items()}
    good = np.zeros(len(ends),bool)
    good[take] = ~np.stack(list(hits.values())).any(0)
    seen = [set() for _ in range(4)]
    for j in np.flatnonzero(good):
        y = ends[j]
        keys = (bytes(y[:128]),bytes(y[64:128]),bytes(y[224:320]),bytes(y[320:]))
        if any(k in s for k,s in zip(keys,seen,strict=True)):
            good[j] = False
            stats['duplicate'] += 1
            continue
        for k,s in zip(keys,seen,strict=True):
            s.add(k)
    pilot = np.flatnonzero(good[:256])
    a = np.flatnonzero(good[256:2176])
    b = np.flatnonzero(good[2176:])+1920
    stats['eligible'] = [len(pilot),len(a),len(b)]
    print('Screened stories',stats,flush=True)
    n = min(960,len(a),len(b))//64*64
    assert len(pilot)>=96 and n>=896
    selected = np.r_[a[:n],b[:n]]
    pilot = pilot[:96]
    keep = np.isin(np.arange(3840),selected)
    pool[selected] = ends[selected+256,:128]
    query = np.stack([r[keep[r]] for r in plan['query']])
    new = fresh[selected+256]
    assert new.sum()>=500
    stats.update(wholly=int(new.sum()),count=2*n)
    packet = dict(table=pool,bank=plan['bank'],query=query,selected=selected,new=new,
                  obs=ends[selected+256],offset=start[selected+256],pilot=ends[pilot],
                  pilot_rows=pilot,pilot_offset=start[pilot])
    stats['portions'] = validate(packet)
    return packet,stats


def frame(data,b):
    ids = np.searchsorted(data['selected'],data['query'][b])
    eq(data['query'][b],data['selected'][ids])
    visible = data['obs'][ids,224:320]
    return data['table'][data['bank'][b]],visible,ids


def context(obs):
    return np.column_stack((obs[:,:128],obs[:,224:320]))


def validate(packet):
    obs,selected = packet['obs'],packet['selected']
    assert obs.shape==(len(selected),352)
    altered = obs.copy()
    altered[:,128:224] = 9999
    altered[:,320:] = 9998
    eq(context(altered),context(obs))
    eq(packet['table'][selected],obs[:,:128])
    true = []
    for b in (0,1):
        bank,q,asked = frame(packet,b)
        eq(np.sort(asked),np.arange(len(selected)))
        eq(context(obs[asked])[:,128:],q)
        loc = repfold_panel.labels(packet['bank'][b],selected)
        assert (loc>=0).sum()==len(selected)//2
        eq(bank[loc[loc>=0]],obs[loc>=0,:128])
        assert set(map(bytes,bank[:,64:])).isdisjoint(map(bytes,obs[loc<0,64:128]))
        true.append(loc)
    eq(true[0]>=0,true[1]<0)
    where = np.maximum(*true)
    counts = {}
    for k in STOPS:
        known = where<k*BLOCK
        newest = known&(where>=(k-4)*BLOCK)
        assert newest.sum()>=60 and (known&~newest).any()
        counts[str(k)] = [int(known.sum()),int(newest.sum())]
    assert ((where>=48*BLOCK)&(where<56*BLOCK)).sum()>=180
    print('Retained, latest counts',counts,flush=True)
    return counts


def order(n,reverse):
    ids = np.arange(n)
    if reverse:
        ids = ids[::-1]
    return np.r_[ids,ids[:(-n)%512]]


def restore(values,ids,n):
    assert len(values)==len(ids)==2048
    data = values[np.argsort(ids[:n])]
    eq(values,data[ids],strict=True)
    return data
