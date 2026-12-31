"""F550. Reconstruct lexical matches and timing arithmetic without the native library."""
from collections import Counter,defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from audit472 import events
from audit524 import archive,close
import recsa_fastpost_data as data

eq = np.testing.assert_array_equal
LIMITS = (24576,36864,49152)
NAMES = ['Recent','PythonShared','NativeShared','PythonPointer','NativePointer','NativeThree']


def check_space(log,n,count,posts):
    p,c = log['python'],log['native']
    num = len(count)
    links = sum(map(len,posts.values()))
    assert log['py_time']>0 and log['native_time']>0
    for a in (p,c):
        assert a['rows']==n and a['keys']==num and a['links']==links
        assert a['flags']>=10000 and a['wrapper']>0
        assert a['storage']==sum(v for k,v in a.items() if k not in ('rows','keys','links','storage'))
    assert p['ints']>=num*sys.getsizeof(0)
    assert p['lists']>=len(count)*sys.getsizeof([])+8*links
    assert p['maps']==2*sys.getsizeof({token:0 for token in count})
    assert c['table']>=16*num and c['post']>=links*8 and c['weights']>n*16
    for k in ('table','post'):
        assert c[k]&(c[k]-1)==0
    assert c['table']//16*3>=4*num and c['table']//16*3<8*num
    assert c['post']<links*16


def replay(queries,words,count,posts):
    n = len(words)
    rate = {k:math.log2((n+1)/(v+1)) for k,v in count.items()}
    pool = np.full((len(queries),256),-1,'i4')
    ratings = np.zeros_like(pool,dtype='f8')
    work = []
    for i,q in enumerate(queries):
        top = sorted((count[t],t) for t in q if t in count)[:16]
        visits = [j for _,k in top for j in posts[k]]
        selected = set(visits)
        extra = [j for j in range(16) if j not in selected][:max(0,16-len(selected))]
        candidates = sorted(selected)+extra
        scores,read,hits = [],0,0
        for j in candidates:
            matches = q.intersection(words[j])
            read += len(words[j])
            hits += len(matches)
            scores.append(math.fsum(rate[t] for t in matches))
        size = len(candidates)
        rank = np.lexsort((candidates,np.negative(scores)))
        pool[i,:size] = np.asarray(candidates)[rank]
        ratings[i,:size] = np.asarray(scores)[rank]
        work.append([len(q),len(top),len(visits),len(selected),len(extra),read,hits])
    return dict(pool=pool,scores=ratings,work=np.asarray(work,'i4'))


def mark(raw,bank,ix,saved):
    for k,a in raw.items():
        assert sha256(np.ascontiguousarray(a)).hexdigest()==saved[k if k!='scores' else 'score']
    pool = raw['pool']
    key,v = bank['key'],bank['v'][ix].astype(float)
    v /= np.linalg.norm(v,axis=1)[:,None]
    options = np.sort(pool[:,1:16],axis=1)
    score = (key[options]*v[:,None]).sum(2)
    take = options[np.arange(len(v)),np.argmax(score,axis=1)]
    chosen = np.c_[pool[:,0],take]
    assert saved['ids']==sha256(np.ascontiguousarray(chosen)).hexdigest()
    assert saved['record']==sha256(np.ascontiguousarray(bank['x'][chosen])).hexdigest()
    # Match the writer's normalization order exactly when checking the digest.
    values = key[chosen].astype('f8')
    values /= np.sqrt((values*values).sum(-1,keepdims=True))
    token = bank['v'][ix].astype('f8')
    cos = (values*token[:,None]).sum(2)/np.sqrt((token*token).sum(1))[:,None]
    assert saved['cosine']==sha256(np.ascontiguousarray(cos)).hexdigest()
    return chosen


def bank_check(bank,raw,flags,record):
    entries = [events(row,flags) for row in bank['x']]
    queries = [events(row,flags) for row in bank['q']]
    count = Counter()
    posts = defaultdict(list)
    assert record['keytime']>0 and record['keys']==record['text']==49152*256
    left = 0
    for n,row in zip(LIMITS,record['growth'],strict=True):
        for j in range(left,n):
            for k in entries[j]:
                count[k]+=1
                if count[k]<=16:
                    posts[k].append(j)
        check_space(row,n,count,posts)
        ix = bank['sample']
        probe = replay([queries[j] for j in ix],entries[:n],count,posts)
        mark(probe,bank,ix,row['mark'])
        left = n
    check_space(record['cold'],n,count,posts)
    assert record['cold']['snapshot']==row['snapshot']
    expected = replay(queries,entries,count,posts)
    for k in expected:
        eq(raw[k],expected[k],strict=True)
    chosen = mark(raw,bank,slice(None),record['mark'])
    eq(chosen,bank['final'])
    for k,v in bank['known'].items():
        eq(raw[k][:,:v.shape[1]],v)
    return all(s['native']['storage']<=s['python']['storage']
               for s in (record['cold'],record['growth'][-1]))


def timings(key,panel,log,reported):
    rng = np.random.default_rng(5461 if key=='478' else 5501)
    sample = [rng.choice(3072,size=64,replace=False) for b in range(2)]
    assert log['uuid'].startswith('GPU-') and len(log['rounds'])==6
    for r,entry in enumerate(log['rounds']):
        assert entry['order']==NAMES[r:]+NAMES[:r]
        for name in NAMES:
            method = name.replace('Native','').replace('Python','')
            for b,measured in enumerate(entry['data'][key][name]):
                assert measured['reader']>0 and measured['search']>=0
                assert (measured['search']==0)==(name=='Recent')
                close(measured['total'],measured['reader']+measured['search'])
                reference = panel[b]['ref'][method][sample[b]]
                assert measured['forecast']==sha256(np.ascontiguousarray(reference)).hexdigest()
    for stage in ('search','reader','total'):
        totals = {name:np.array([sum(t[stage] for t in row['data'][key][name])
                  for row in log['rounds']]) for name in NAMES}
        for name,v in totals.items():
            t = reported[name][stage]
            base = totals['PythonPointer' if 'Pointer' in name else 'PythonShared']
            close([t['low'],t['median'],t['high']],np.percentile(v,[0,50,100]))
            close(t['ratio'],np.percentile(v/base,50))
            assert t['faster']==sum(v<base)
    a = reported['NativeShared']
    return a['search']['ratio']<=.25 and a['total']['ratio']<=.5 and a['total']['faster']>=5


def main(out,root):
    cfg,paths = data.bind(root)
    setup = load(out/'setup.json')
    report = load(out/'verified.json')
    assert all(setup[k]==v for k,v in cfg.items())
    assert report==load(out/'scores.json') and digest(out/'setup.json')==report['setup']
    assert digest(out/'timings.json')==report['time_sha']
    assert all(row['value']==0 for row in setup['observations'])
    log = load(out/'timings.json')
    flags = torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)['letters'].numpy()
    storage = True
    speed = {}
    for key in ('478','542'):
        panel = data.panel(paths,key)
        for b,bank in enumerate(panel):
            tag = key+str(b)
            raw = archive(out,report,tag)
            storage &= bank_check(bank,raw,flags,log['writes'][tag])
            print('Verified all reader inputs and exact postings',tag,flush=True)
        speed[key] = timings(key,panel,log,report['results'][key])
    assert speed == report['timing_pass'] and storage == report['space_pass']
    assert report['decision']==('success' if storage and all(speed.values()) else 'negative')
    print('Verified matched storage, order, scores and elapsed times.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
