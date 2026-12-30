"""F242. Independent prompt reconstruction and CPU-only paired decision audit."""
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np

from audit217 import read,sha
from audit228 import recount
import audit230
import audit236

POLICIES = ('Dense','Base','Key4','Shift4','Key32','Full')


def prompts(rows,texts,report,ids):
    n = len(rows)-8
    assert n in (128,256) and ids.shape==(n+8,2,2,8192)
    pages = [i for i in range(32,63) if audit230.ranges(i-4,'Recent').count(1)<=2]
    assert len(pages)==16
    assert sorted(r['page'] for r in rows[:n])==sorted(pages*(n//16))
    assert [r['page'] for r in rows[n:]]==pages[::2]
    assert len({r['doc'] for r in rows})==len({r['template'] for r in rows})==n+8
    for i,(r,text) in enumerate(zip(rows,texts,strict=True)):
        assert sha256(' '.join(text.casefold().split()).encode()).hexdigest()==r['doc']
        a,b = r['first'],r['target']
        word = r['pair'][r['original']].encode()
        width = len(word)
        assert b-a-width==r['gap'] and 800<=r['gap']<=1279
        assert divmod(b-1,128)==(r['page'],r['offset'])
        assert b+width-2 < (r['page']+1)*128 and a+width <= (r['page']-6)*128
        assert r['report_row']==(i if i<n else 288+i-n)
        lo = r['report_row']*8192
        prefix = report[lo:lo+r['start']-2]+b'\n\n'
        words = re.findall(rb'\b\w+\b',prefix.lower())
        assert r['prefix_counts']==[words.count(w.lower().encode()) for w in r['pair']]
        raw = bytearray(prefix+text.encode())
        assert r['start']==len(prefix)<=a and b+width<=len(prefix)+2048
        assert raw[a:a+width]==raw[b:b+width]==word
        raw = raw[:b+width].ljust(8192,b'\0')
        for v in range(2):
            raw[a:a+width] = r['pair'][v].encode()
            for z in range(2):
                raw[b:b+width] = r['pair'][z].encode()
                assert ids[i,v,z].tobytes()==raw


def coverage(row,ranges):
    """Validate every source byte on every required query against an independent cover."""
    first = row['first']
    w = len(row['pair'][0])
    result = []
    for q in range(row['target']-1,row['target']+w-1):
        starts,levels = ranges(q)
        actual = audit236.check_cover(starts,levels,q)
        widths = audit230.ranges(q//128-4,'Recent')
        expected = np.repeat(widths,np.asarray(widths)*128)
        np.testing.assert_array_equal(actual[:len(expected)],expected)
        assert (actual[len(expected):]==1).all()
        seen = actual[first:first+w]
        assert len(seen)==w and (seen>=2).all()
        result.append(seen.tolist())
    return result


def compare(scores,ref,draws,entry):
    def wins(v):
        return (v[:,0,0]>v[:,0,1]) & (v[:,1,1]>v[:,1,0])
    a,b = wins(scores),wins(ref)
    y = a.astype(int)-b
    assert (entry['won'],entry['lost'],entry['shared'])==(sum(a&~b),sum(b&~a),sum(a&b))
    assert abs(y.mean()-entry['gain'])<1e-10
    bounds = np.quantile(y[draws].mean(1),(.025,.975))
    np.testing.assert_allclose(bounds,entry['ci'],atol=1e-10,rtol=0)
    return y.mean()>=.05 and bounds[0]>0


def decide(rows,records):
    n = len(rows)
    draws = np.random.default_rng(242).choice(n,(5000,n))
    good = True
    split = np.array([r['gap']<1024 for r in rows])
    assert set(records)==set(POLICIES)
    for name,data in records.items():
        x = np.asarray(data['scores'])
        assert x.shape==(n,2,2)
        recount(x,data)
        for part,subset in (('short',split),('long',~split)):
            recount(x[subset],data[part])
        for target in ('Dense','Base','Shift4','Full'):
            gain = compare(x,np.asarray(records[target]['scores']),draws,data['vs'][target])
            if name=='Key4' and target in ('Base','Shift4'):
                good &= gain
    for field in ('splits','dots','padded','live','queries','heads'):
        assert records['Key4']['cost'][field]==records['Shift4']['cost'][field]
    dense = records['Dense']
    assert dense['both']>=n/2 and dense['median']>0
    key = records['Key4']
    return bool(good and key['median']>0 and key['both']/dense['both']>=.8)


def check(out):
    settings = read(out/'setup.json')
    data = read(out/'scores.json')
    assert data['setup']==sha(out/'setup.json')
    assert settings['dense']==sha(out/'dense.json')
    assert settings['cases']==sha(out/'cases.json')
    assert settings['stream']==sha(out/'stream.bin')
    assert settings['pilot_stream']==sha(out/'pilot_stream.bin')
    for name,h in settings['code'].items():
        assert h==sha(Path(__file__).with_name(name+'.py'))
    dense = read(out/'dense.json')
    assert set(data['results'])=={'1461','1462'}
    passed = {}
    for s,records in data['results'].items():
        assert records['Dense']['scores']==dense[s]['scores']
        passed[s]=decide(settings['rows'],records)
    assert data['passed']==passed
    assert data['decision']==('success' if all(passed.values()) else 'negative')
    return dict(scores=sha(out/'scores.json'),decision=data['decision'],passed=passed)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    out = Path(sys.argv[1])
    audit = check(out)
    assert audit==read(out/'audit.json') and sha(out/'scores.json')==sha(out/'verified.json')
    print('F242 CPU recount passed',audit)
