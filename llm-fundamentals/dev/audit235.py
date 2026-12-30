"""F235. Independently rebuild edited examples and recount coverage, decisions and intervals."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

import audit228
import audit230


def prompts(rows,texts,report,ids):
    n = len(rows)-8
    assert n in (64,96,128)
    assert sorted(r['page'] for r in rows[:n])==sorted(list(range(20,52))*(n//32))
    assert [r['page'] for r in rows[n:]]==list(range(20,52,4))
    assert ids.shape==(n+8,2,2,8192)
    refs = list(range(320,320+n))+list(range(448,456))
    for i,(r,text,ref) in enumerate(zip(rows,texts,refs,strict=True)):
        assert sha256(' '.join(text.casefold().split()).encode()).hexdigest()==r['doc']
        assert r['report_row']==ref and r['gap']>=1281
        lo = ref*8192
        prefix = report[lo:lo+r['start']-2]+b'\n\n'
        words = re.findall(rb'\b\w+\b',prefix.lower())
        assert r['prefix_counts']==[words.count(w.lower().encode()) for w in r['pair']]
        a,b = r['first'],r['target']
        assert divmod(b-1,128)==(r['page'],r['offset'])
        assert 0<=r['offset']<=min(127,r['gap']-1281)
        name = r['pair'][r['original']].encode()
        size = len(name)
        raw = bytearray(prefix+text.encode())
        assert a>=len(prefix) and b+size-len(prefix)<=2048
        assert raw[a:a+size]==raw[b:b+size]==name
        assert a+size+r['gap']==b and a+size<=(r['page']-10)*128
        raw = raw[:b+size].ljust(8192,b'\0')
        for j in range(2):
            raw[a:a+size] = r['pair'][j].encode()
            for k in range(2):
                raw[b:b+size] = r['pair'][k].encode()
                assert ids[i,j,k].tobytes()==raw


def check_coverage(rows,coverage,legal):
    # Count each query's local and available remote entries from its absolute position.
    exact = sum(q+1-128*max(0,q//128-w) for w in (1,1,1,4) for q in range(8192))
    remote = sum((j-w).bit_length()*128**2 for w in (1,1,1,4) for j in range(w,64))
    assert legal==dict.fromkeys(('Recent','Window','Fold128'),exact+remote)
    for row,seen in zip(rows,coverage,strict=True):
        start,end = row['first'],row['target']-row['gap']
        assert row['target']-1==128*row['page']+row['offset']
        expected = []
        for q in range(row['target']-1,row['target']-1+end-start):
            assert end<=(q//128-10)*128
            for w in (1,1,1,4):
                n = q//128-w
                assert end<=128*(n-n.bit_length())
                spans = [v for v in audit230.ranges(n,'Recent') for _ in range(128*v)]
                recent = spans[start:end]
                fold = []
                for index in range(start,end):
                    distance = n-index//128
                    power = 1<<(distance.bit_length()-1)
                    fold.append(min(power,n-power+1))
                assert min(recent)>1 and min(fold)>1
                expected.append([recent,fold])
        assert seen==expected


def check_delta(rows,x,y,stats):
    def hits(z):
        return (z[:,0,0]>z[:,0,1]) & (z[:,1,1]>z[:,1,0])
    a,b = hits(x),hits(y)
    assert (stats['shared'],stats['won'],stats['lost'])==((a&b).sum(),(a&~b).sum(),(~a&b).sum())
    n = len(rows)
    size = n//32
    assert n in (64,96,128)
    pages = [(r['target']-1)//128 for r in rows]
    assert sorted(pages)==sorted(list(range(20,52))*size)
    order = np.argsort(pages,kind='stable')
    idx = np.random.default_rng(235).integers(0,size,(5000,n))
    selected = order[idx+size*(np.arange(n)//size)]
    for values,field,ci in [(a.astype(float)-b,'gain','ci'),
                            ((y-x).trace(axis1=1,axis2=2)/2,'bit_change','bit_ci')]:
        assert abs(stats[field]-np.mean(values))<1e-10
        bounds = np.quantile(values[selected].mean(1),[.025,.975])
        np.testing.assert_allclose(stats[ci],bounds,atol=1e-10,rtol=0)


def check(out):
    def read(key):
        return json.loads((out/(key+'.json')).read_bytes())
    def digest(key):
        return sha256((out/key).read_bytes()).hexdigest()
    setup,data = read('setup'),read('verified')
    assert digest('scores.json')==digest('verified.json') and data['setup']==digest('setup.json')
    assert setup['cases']==digest('cases.json')
    assert all(v==setup[k] for k,v in read('cases').items())
    assert all(digest(k+'.bin')==setup[k] for k in ('stream','pilot_stream'))
    rows = setup['rows']
    check_coverage(rows+setup['pilot'],setup['coverage'],setup['legal'])
    success,gains = [],[]
    for s in ('1461','1462'):
        records = data['results'][s]
        assert records['Dense']==setup['dense'][s]
        samples = {a:np.array(r['scores']) for a,r in records.items()}
        for a,v in samples.items():
            assert v.shape==(len(rows),2,2)
            audit228.recount(v,records[a])
            earlier = np.array([sum(r['prefix_counts'])>0 for r in rows])
            region = np.array([((r['target']-1)//128-20)//8 for r in rows])
            for name,m in [('prior',earlier),('clear',~earlier)]+[(f'Q{i+1}',region==i) for i in range(4)]:
                audit228.recount(v[m],records[a]['groups'][name])
        result = data['starts'][s]
        for pair in ('Recent-Dense','Window-Dense','Fold128-Dense','Recent-Window','Recent-Fold128'):
            a,b = pair.split('-')
            check_delta(rows,samples[a],samples[b],result['vs'][pair])
        r,d = records['Recent'],records['Dense']
        assert d['both']>=len(rows)/2 and d['median']>=1
        transfer = r['both']/d['both']>=.8 and r['median']>0
        positive = result['vs']['Recent-Window']['ci'][0]>0
        assert result['transfer']==transfer and result['gain']==positive
        success.append(transfer)
        gains.append(positive)
    assert data['benefit']==all(gains)
    assert data['decision']==('success' if all(success) else 'negative')
    print('F235 independent recount passed',data['decision'],data['benefit'])


if __name__=='__main__':
    check(Path(sys.argv[1]))
