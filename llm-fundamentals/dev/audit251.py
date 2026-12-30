"""F251. Check intervals, identities of rescued stories and decision thresholds independently."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import audit228
import audit230
import audit242

ARMS = ('Base','Key4','Hit','Miss','Before','BeforeOnly')


def flags(a,b,start,size):
    positions = set(range(a,b))
    hit = bool(positions.intersection(range(start,start+size)))
    left = bool(positions.intersection(range(start-size,start)))
    return (False,True,hit,not hit,left,left and not hit)


def intervals(paths):
    left,levels,hints = [x.tolist() for x in (paths.left,paths.depth,paths.hints)]
    masks = [paths.keep[a].tolist() for a in ARMS]
    for i,(aa,ll,(pos,n)) in enumerate(zip(left,levels,hints,strict=True)):
        for j,(x,level) in enumerate(zip(aa,ll,strict=True)):
            assert level>0 and pos>=n
            yield int(tuple(mask[i][j] for mask in masks)!=flags(x,x+(1<<level),pos,n))


def cost_matches(actual,ref):
    for k,v in ref.items():
        if k=='stories':
            for new,old in zip(actual[k],v,strict=True):
                assert all(new[f]==z for f,z in old.items())
        else:
            assert actual[k]==v,(k,actual[k],v)


def trace_check(rows,examples,records):
    indices = sorted([i for i,r in enumerate(rows) if r['gap']<1024][:8]+
                     [i for i,r in enumerate(rows) if r['gap']>=1024][:8])
    assert [v['index'] for v in examples]==indices
    for i,example in zip(indices,examples,strict=True):
        r = rows[i]
        assert all(example[k]==r[k] for k in ('first','target','pair','gap','original'))
        assert example['query']==r['target']-1
        # Recover original pooled entry boundaries from the independent chronological layout.
        options = set()
        cursor = 0
        for width in audit230.ranges((r['target']-1)//128-4,'Recent'):
            if width>1:
                options.update((cursor+j*width,cursor+(j+1)*width) for j in range(128))
            cursor += 128*width
        counts = np.zeros(6,dtype=int)
        for presentation,name in zip(example['presentations'],r['pair'],strict=True):
            assert presentation['spelling']==name and len(presentation['heads'])==4
            for head in presentation['heads']:
                assert len(head)==len({p['start'] for p in head})==4
                for p in head:
                    a,b = p['start'],p['end']
                    assert (a,b) in options and b-a==1<<p['depth']
                    use = flags(a,b,r['first'],len(name))
                    counts += use
                    assert p['hit']==use[2] and p['before']==use[4]
                    node = [a,b]
                    pieces = []
                    for _ in range(p['depth']):
                        x,y = node
                        mid = (x+y)//2
                        first,last = [x,mid],[mid,y]
                        take = p['leaf']<mid
                        node = first if take else last
                        pieces.append(last if take else first)
                    assert node==[p['leaf'],p['leaf']+1] and sorted(pieces+[node])==p['parts']
        for a,n in zip(ARMS,counts,strict=True):
            # Each earlier name has two identical first queries, one per answer continuation.
            assert records[a]['cost']['stories'][i]['first_paths']==2*n
            assert records[a]['scores'][i]==example['scores'][a]


def check_costs(records):
    counts = {a:records[a]['cost'] for a in ARMS}
    base,key = counts['Base'],counts['Key4']
    assert base['kept']==0 and key['kept']==key['heads']*4
    assert counts['Hit']['kept']+counts['Miss']['kept']==key['kept']
    assert counts['Hit']['splits']+counts['Miss']['splits']==key['splits']
    assert counts['BeforeOnly']['kept']+key['both_spans']==counts['Before']['kept']
    assert key['both_spans']==counts['Hit']['both_spans']==counts['Before']['both_spans']
    assert counts['Miss']['hits']==counts['BeforeOnly']['hits']==0
    assert key['hits']==counts['Hit']['hits']
    for name,v in counts.items():
        assert v['heads']==base['heads'] and v['queries']*4==v['heads']
        assert v['discovery_dots']==key['dots'] and v['discovery_padded']==key['padded']
        assert v['live']==base['live']+v['splits'] and v['dots']==base['dots']+2*v['splits']
        assert v['kept']==sum(r['paths'] for r in v['stories'])
        for got,all_paths in zip(v['stories'],key['stories'],strict=True):
            assert got['first_paths']<=got['paths']<=all_paths['paths']
            if name=='Hit':
                assert all(got[k]==all_paths[k] for k in ('first','ever','complete'))


def audit(rows,v,ref,traces):
    records,m = v['records'],v['mechanism']
    trace_check(rows,traces,records)
    check_costs(records)
    passes,hits = {},{}
    short = np.array([r['gap']<1024 for r in rows])
    draws = np.random.default_rng(251).choice(256,(5000,256))
    for a in ARMS:
        item = records[a]
        x = np.asarray(item['scores'])
        assert x.shape==(256,2,2)
        audit228.recount(x,item)
        audit228.recount(x[short],item['short'])
        audit228.recount(x[~short],item['long'])
        def wins(y):
            return (y[:,0,0]>y[:,0,1])&(y[:,1,1]>y[:,1,0])
        hits[a] = set(np.flatnonzero(wins(x)))
        if a in ('Base','Key4'):
            prior = np.asarray(ref[a]['scores'])
            np.testing.assert_allclose(x,prior,rtol=0,atol=.001)
            assert set(np.flatnonzero(wins(prior)))==hits[a]
            cost_matches(item['cost'],ref[a]['cost'])
        for b in ('Base','Key4','Miss','BeforeOnly'):
            ok = audit242.compare(x,np.asarray(records[b]['scores']),draws,item['vs'][b])
            if a=='Hit' and b in ('Miss','BeforeOnly'):
                passes['miss' if b=='Miss' else 'nearby'] = ok
    fixed = hits['Key4']-hits['Base']
    h,p = hits['Hit'],hits['Miss']
    assert m['n']==len(fixed) and m['indices']==sorted(fixed)
    assert m['unique']==len((fixed&h)-p) and m['joint']==len(fixed-(h|p))
    assert m['miss_only']==len((fixed&p)-h) and m['either']==len(fixed&h&p)
    ix = np.random.default_rng(251).choice(len(fixed),(5000,len(fixed)))
    for key,test in [('sufficient',fixed&h),('necessary',fixed-p)]:
        v = np.asarray([int(i in test) for i in sorted(fixed)])
        assert m[key]['n']==len(test)
        np.testing.assert_allclose(np.quantile(v[ix].mean(1),(.025,.975)),m[key]['ci'],rtol=0,atol=1e-10)
        passes[key] = len(test)/len(fixed)>=.8
    assert passes==m['tests'] and all(passes.values())==m['passed']
    return m['passed']


def check(out,source):
    def read(path):
        return json.loads(path.read_bytes())
    def digest(path):
        return sha256(path.read_bytes()).hexdigest()
    setup = read(out/'setup.json')
    final = read(out/'verified.json')
    old = read(source/'verified.json')
    assert digest(out/'verified.json')==digest(out/'scores.json')
    assert digest(out/'setup.json')==final['setup']
    assert digest(source/'verified.json')==setup['f242'] and digest(source/'setup.json')==old['setup']
    assert digest(out/'traces.json')==final['traces']
    rows = read(source/'setup.json')['rows']
    examples = read(out/'traces.json')['starts']
    checks = [audit(rows,final['results'][s],old['results'][s],examples[s]) for s in ('1461','1462')]
    assert final['decision']==('success' if all(checks) else 'negative')
    print('F251 CPU audit passed',final['decision'])


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
