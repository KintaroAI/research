"""F246 CPU check of interval geometry, active and allocated work and paired decisions."""
from pathlib import Path
import sys

import numpy as np

import audit230
import audit236
import audit242
from audit217 import read,sha
from audit228 import recount


def layout(r,factor,fn):
    """Independently reconstruct width at every key, including the exact trailing region."""
    n = len(r['pair'][0])
    for q in range(r['target']-1,r['target']+n-1):
        a,l = fn(q,factor)
        sizes = audit236.check_cover(a,l,q)
        blocks = q//128-4
        remote = audit230.ranges(blocks,'Recent')
        lengths = np.repeat(np.asarray(remote)*factor,np.asarray(remote)*128)
        np.testing.assert_array_equal(sizes[:128*blocks],lengths)
        assert (sizes[len(lengths):]==1).all()
        assert len(a)==len(remote)*128//factor+q+1-blocks*128
        assert (sizes[r['first']:r['first']+n]>=2*factor).all()


def work(rows,factor):
    """The two stories in each batch share the largest query's padded width."""
    live = padded = heads = 0
    for i in range(0,len(rows),2):
        lengths = []
        for r in rows[i:i+2]:
            b = r['target']-1
            for q in range(b,b+len(r['pair'][0])):
                blocks = q//128-4
                lengths.append(blocks.bit_length()*128//factor+q+1-blocks*128)
        live += 16*sum(lengths)
        padded += 16*max(lengths)*len(lengths)
        heads += 16*len(lengths)
    return live,padded,heads


def costs(table,rows,factor):
    live,padded,heads = work(rows,factor)
    for name,r in table.items():
        v = r['cost']
        k = int(name.lstrip('KeyShift')) if name!='Base' else 0
        assert v['heads']==heads==4*v['queries']
        assert v['dots']==live+2*v['splits'] and v['live']==live+v['splits']
        assert v['padded']==padded+heads*2*k*(5+factor.bit_length())
        assert v['dots']<=v['padded']
        assert 0<=v['first']<=v['ever']<=len(rows)
        if not k:
            assert v['splits']==v['first']==v['ever']==0
            continue
        assert v['first_heads']==len(rows)*16 and v['choices']==v['first_heads']*k
        assert 0<=v['contact']<=v['first_heads'] and v['contact']<=v['selected']<=v['choices']
        assert 0<=v['overlap']<=v['choices']
        assert v['splits']>=heads*k
        for key in ('dots','padded','splits','live','overlap'):
            assert v[key]==table['Shift'+str(k)]['cost'][key]


def results(study,prior,rows):
    valid,extra = {},{}
    draws = np.random.default_rng(246).choice(len(rows),(5000,len(rows)))
    assert set(study)=={'1461','1462'}
    for f in ('1','2','4','8','16'):
        good,wide = True,True
        for seed,record in study.items():
            table = record[f]
            costs(table,rows,int(f))
            for name,data in table.items():
                x = np.asarray(data['scores'])
                assert x.shape==(len(rows),2,2)
                recount(x,data)
                if f=='1' and name!='Shift32':
                    np.testing.assert_allclose(x,prior[seed][name]['scores'],atol=1e-6,rtol=0)
                passed = {}
                for b,stat in data['vs'].items():
                    ref = record['1']['Key4'] if b=='fine' else table[b]
                    passed[b] = audit242.compare(x,np.asarray(ref['scores']),draws,stat)
                if name in ('Key4','Key32'):
                    retain = all(data['both']/prior[seed][b]['both']>=.8 for b in ('Dense','Key4'))
                    if name=='Key4':
                        ok = retain and data['median']>0 and passed['Base'] and passed['Shift4']
                        good &= bool(ok)
                    else:
                        ok = retain and data['median']>0 and passed['Shift32'] and passed['Key4']
                        wide &= bool(ok)
                    assert ok==data['passed']
        valid[f] = good
        extra[f] = wide
    deepest = 0
    for key in valid:
        if not valid[key]:
            break
        deepest = int(key)
    return dict(passed=valid,deepest=deepest,
                rescue=[k for k in valid if not valid[k] and extra[k]],
                decision='negative' if not valid['2'] or not valid['4'] else 'success')


def check(out,prior):
    scores = read(out/'scores.json')
    setup = read(out/'setup.json')
    original = read(prior/'verified.json')
    assert scores['setup']==sha(out/'setup.json') and setup['source']==sha(prior/'verified.json')
    assert original['setup']==sha(prior/'setup.json')
    for k,v in setup['code'].items():
        assert sha(Path(__file__).with_name(k+'.py'))==v
    rows = read(prior/'setup.json')['rows']
    status = results(scores['results'],original['results'],rows)
    assert status==scores['summary']
    return dict(scores=sha(out/'scores.json'),summary=status)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification must be enabled')
    folder,prior = map(Path,sys.argv[1:])
    result = check(folder,prior)
    assert result==read(folder/'audit.json') and sha(folder/'scores.json')==sha(folder/'verified.json')
    print('F246 CPU recount passed',result)
