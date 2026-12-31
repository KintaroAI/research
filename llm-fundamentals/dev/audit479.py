"""F479 independent CPU audit. Full sorting is allowed in the off-line checker."""
import sys
from pathlib import Path

import numpy as np

from audit257 import digest, load

eq = np.testing.assert_array_equal


def independent(train, starts, bank, query, source, letter, df):
    n = (len(train)-300000000)//64
    first = 300000000+64*(bank*n//2)
    last = 300000000+64*((bank+1)*n//2)
    assert starts.shape==(523264,) and starts[-1]+64<=last
    pool = train[first:int(starts[-1])+64].reshape(-1,64)
    # Exclude exact query strings anywhere inside a record and exact 64-ID sources.
    bad = {r.tobytes() for r in query}
    old = {r.tobytes() for r in source}
    reject = []
    for j,row in enumerate(pool):
        x = row.tobytes()
        if x in old or any(x[k:k+64] in bad for k in range(64,-1,-2)):
            reject.append(j)
    eq(starts,np.delete(first+64*np.arange(len(pool)),reject))
    view = np.vstack((source[1024*bank:1024*bank+1024],np.delete(pool,reject,axis=0)))
    answer = np.full((len(view),8),65535,dtype='uint16')
    # Unique IDs in rarity order via an independently built integer rank.
    key = np.lexsort((np.arange(len(df)),df,~letter))
    rank = np.argsort(key)
    for begin in range(0,len(view),2048):
        seg = slice(begin,begin+2048)
        ids = key[np.sort(rank[view[seg]],axis=1)]
        fresh = letter[ids]
        fresh[:,1:] &= ids[:,1:]!=ids[:,:-1]
        col = fresh.cumsum(axis=1)
        y,x = np.nonzero(fresh & (col<=8))
        answer[seg][y,col[y,x]-1] = ids[y,x]
    return answer


def check(items, tags, query, lens, val, answer, name):
    cap = 0 if name=='Full' else int(''.join(ch for ch in name if ch.isdigit()))*(len(tags).bit_length()-1)
    keys = sorted(lens,key=lambda k:(-lens[k] if name.startswith('Long') else lens[k],k))
    left = cap
    visits = 0
    blocks = {}
    for i,k in enumerate(keys):
        limit = left
        if name=='Full':
            limit = lens[k]
        if name.startswith('Even'):
            limit = cap//len(keys)+int(i<cap%len(keys))
        take = min(lens[k],limit)
        if take==0:
            continue
        if take<lens[k]:
            offset = np.floor((np.arange(take)+.5)*lens[k]/take).astype(int)
            blocks[k] = items[k][offset]
        else:
            blocks[k] = items[k]
        visits += take
        left -= take
    assert name=='Full' or visits<=cap
    hits = np.concatenate(list(blocks.values())) if blocks else np.array([],dtype='int64')
    ids = np.unique(hits)
    count = len(ids)
    probes = 0
    if name.startswith(('Rescore','Long')):
        probes = len(ids)*8
        weights = np.zeros(65536)
        weights[query] = val[query]
        points = weights[np.sort(tags[ids],axis=1)]
        score = np.zeros(count)
        for i in range(8):
            score += points[:,i]
    else:
        score = np.zeros(count)
        for k in sorted(blocks):
            score[np.searchsorted(ids,blocks[k])] += val[k]
    reached = answer in ids
    if count<8:
        ids = np.r_[ids,np.setdiff1d(np.arange(8),ids)[:8-count]]
        score = np.pad(score,(0,8-count))
    idx = np.lexsort((ids,-score))
    top = ids[idx[:8]]
    ties = int((score==score[idx[7]]).sum())
    return top,[visits,count,probes,ties,reached,answer in top,answer>=0,answer==top[0]]


def assess(rows, flags, values):
    ref = flags['Full']
    for name,work in values.items():
        h = flags[name]
        row = rows[name]
        assert row['top1']==work[:,7].sum() and row['top8']==h.sum()
        assert row['reached']==work[:,4].sum()
        both = int(np.logical_and(h,ref).sum())
        assert (both,ref.sum()-both,h.sum()-both)==tuple(row[k] for k in ('retained','lost','added'))
        for field,mask in [('present',work[:,6]==1),('absent',work[:,6]==0)]:
            block = work[mask,:4]
            eq(block.mean(axis=0),[row[field][k] for k in ('visits','unique','probes','ties')])
            eq(block.max(axis=0),row[field]['max'])
            eq(np.quantile(block,.95,axis=0),row[field]['p95'])
    a = flags['Rescore32']
    rng = np.random.Generator(np.random.PCG64(4791))
    draws = rng.integers(768,size=(5000,1536))
    draws[:,768:] += 768
    def limits(series):
        return [series.mean(),*np.quantile(series[draws].mean(axis=1),[.025,.975])]
    return dict(coverage=limits(a),net=limits(a-.9*ref))


def main(out, corpus, panel):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['raw']==digest(out/'records.npz')
    assert result['setup']==digest(out/'setup.json')
    train = np.memmap(corpus/'train.bin',dtype='<u2',mode='r')
    with np.load(panel/'records.npz') as z:
        source,letter,df,query,loc = z['source'],z['letters'],z['df'],z['text'][:,64:96],z['loc']
        truth = [z['PresentRare8'],z['MissingRare8']]
    weight = np.log(65537/(df*1.+1))
    f = np.load(out/'records.npz')
    for k,v in [('loc',loc),('query',query),('weights',weight),('letters',letter)]:
        eq(f[k],v)
    assert result['shared']==90000
    pools = [independent(train,f['start'+str(b)],b,query,source,letter,df) for b in (0,1)]
    for n in [1024,8192,65536,524288]:
        r = result['sizes'][str(n)]
        rows = r['rows']
        assert len(rows)==13
        top = {k:f[f'n{n}'+k+'Top'] for k in rows}
        work = {k:f[f'n{n}'+k+'Work'] for k in rows}
        for b in (0,1):
            prefix = f'n{n}b{b}'
            order = np.arange(n)
            if n!=1024:
                np.random.default_rng(479000+n+1000000*b).shuffle(order)
            eq(f[prefix+'Order'],order)
            tags = pools[b][order]
            eq(f[prefix+'Tags'],tags)
            slot,col = np.nonzero(tags!=65535)
            words = tags[slot,col]
            ptr = np.r_[0,np.bincount(words,minlength=10000).cumsum()]
            positions = slot[np.lexsort((slot,words))]
            eq(f[prefix+'Ptr'],ptr)
            eq(f[prefix+'Slots'],positions)
            meta = r['banks'][b]
            assert meta['repeats']==n-len(set(map(bytes,tags)))
            assert meta['address']==16*n+4*(10001+len(positions))
            assert meta['scratch']==8*(n+65536)
            inverse = np.argsort(order)
            for i,text in enumerate(query):
                j = b*1536+i
                answer = inverse[loc[i]%1024] if loc[i]//1024==b else -1
                keys = [int(k) for k in set(text) if letter[k]]
                items = {k:positions[ptr[k]:ptr[k+1]] for k in keys}
                lens = {k:len(x) for k,x in items.items()}
                for name in rows:
                    expected,counts = check(items,tags,keys,lens,weight,answer,name)
                    assert np.array_equal(top[name][j],expected),(n,name,b,i)
                    assert np.array_equal(work[name][j],counts),(n,name,b,i)
                if n==1024:
                    eq(top['Full'][j]+1024*b,truth[int(answer<0)][i])
        flags = {name:arr[arr[:,6]==1,5].astype(bool) for name,arr in work.items()}
        ci = assess(rows,flags,work)
        for k in ci:
            np.testing.assert_allclose(ci[k],r['intervals'][k],rtol=0,atol=1e-14)
        a,base = rows['Rescore32'],rows['Full']
        usable = a['top8']/1536>=.25
        enough = a['top8']/base['top8']>=.9 and a['retained']/base['top8']>=.85
        less = all(base[x]['visits']/a[x]['visits']>=4 for x in ('present','absent'))
        for key,point,clear in [('budget',enough and less,ci['net'][1]>0),
                                ('scale',enough,ci['net'][1]>0),('utility',usable,ci['coverage'][1]>.2)]:
            status = 'negative' if not point else 'success' if clear else 'inconclusive'
            assert r['guards'][key]==status
            if n==(524288 if key=='scale' else 65536):
                assert result['decision'][key]==status
        print('Verified',n,'slots per bank',flush=True)
    f.close()
    print('F479 all postings, ranked results, visit counts, paired intervals and decisions passed.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
