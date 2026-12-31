"""F585. Recover paid rows, accepted addresses, actual costs and paired decisions on CPU."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00573-recsa-changeclock.json'
ORDER = ['Original','Peak','Detect','Never']
eq = np.testing.assert_array_equal


def audit_rows(d,a,b,ids):
    errors = []
    def prices(actual,expected):
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-11,equal_nan=False)
        errors.append(float(abs(actual-expected).max(initial=0)))
    for k in ('Local','Local512','Local96','Local32','V96','V512','FullVotes','NearVotes','Anchor'):
        prices(d[k].reshape(64,-1),a[k].reshape(1536,-1)[ids])
    eq(d['key_hash'],a['key_hash'][ids])
    tree = a['Tree'].reshape(1536,16,32)[ids]
    for k in ORDER:
        use = b[k+'Calls'][ids]
        n = int(np.count_nonzero(use))
        if k=='Never':
            assert n==0
        else:
            assert 0<n<1024
        calls = d[k+'_calls']
        eq(calls,use)
        eq(d[k+'_capacity'],[n,((n+127)//128)*128,((n+31)//32)*32])
        eq(d[k+'_address'],a['address'][ids][use])
        eq(d[k+'_work'],np.full(n,126))
        prices(d[k+'_tree'],tree[use])
        prices(d[k+'_cost'],(a if k in ('Never','Original') else b)[k][ids])
    return max(errors)


def check_clock(d,log,t,doc):
    box = doc['table'][t]
    assert len(log['rounds'])==8 and len(log['build'])==2 and min(log['build'])>0
    times = {k:[] for k in ORDER}
    base = []
    for i,row in enumerate(log['rounds']):
        j = i%4
        assert row['order']==ORDER[j:]+ORDER[:j]
        base.append(row['common'])
        for k in ORDER:
            stamp = row[k]
            arrays = {key[len(k)+1:]:v for key,v in d.items() if key.startswith(k+'_')}
            assert stamp['trace']=={a:hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                                   for a,v in arrays.items()}
            eq(stamp['capacity'],arrays['capacity'])
            eq(stamp['capacity'],box[k]['capacity'])
            eq(stamp['capacity'],doc['capacity'][t][k])
            times[k].append(stamp['seconds'])
            if k=='Never':
                eq(stamp['seconds'][1:3],[0.,0.])
                # Empty output allocation is still timed under tree.
                eq(stamp['capacity'],[0,0,0])
                assert arrays['tree'].shape==(0,32)
    base = np.array(base)
    assert base.shape==(8,3) and np.all(base>0)
    def stats(x):
        return [x.min(),np.median(x),x.max()]
    eq(np.median(base,axis=0),box['common'])
    eq(np.median(base.sum(1)),box['common_total'])
    def close(x,y):
        np.testing.assert_allclose(x,y,rtol=0,atol=2.e-14)
    for k in ORDER:
        live = np.array(times[k])
        assert live.shape==(8,5) and np.all(live>=0)
        eq(np.median(live,axis=0),box[k]['stages'])
        seconds = live.sum(1)+base.sum(1)
        if k=='Original':
            prior = seconds
        close(stats(live.sum(1)),box[k]['extra'])
        close(stats(seconds),box[k]['total'])
        close(stats(seconds/prior),box[k]['ratio'])


def main(out,root):
    cfg = load(out/'setup.json')
    d = load(out/'verified.json')
    clock = load(out/'timings.json')
    assert d==load(out/'scores.json') and d['setup']==digest(out/'setup.json')
    assert d['timing']==digest(out/'timings.json') and clock['uuid']
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert cfg['cpp']==digest(HERE/'recsa_echo.cpp')
    ids = np.random.default_rng(5851).choice(1536,64,replace=False)
    eq(ids,cfg['ix'])
    p,q = [root/x for x in sorted(cfg['archives'])]
    for folder in (p,q):
        assert digest(folder/'verified.json')==cfg['archives'][str(folder.relative_to(root))]
        for k,h in load(folder/'verified.json')['files'].items():
            if k!='Removed':
                assert digest(folder/(k+'.npz'))==h
    for t in ('Intact','Interrupted'):
        name = t+'.npz'
        assert d['files'][t]==digest(out/name)
        raw = dict(np.load(out/name))
        with np.load(p/name) as a,np.load(q/name) as b:
            assert audit_rows(raw,a,b,ids)==d['errors'][t]
        check_clock(raw,clock['timing'][t],t,d)
    for k,label in [('Detect','decision'),('Peak','peak')]:
        hit = d['table']['Intact'][k]['ratio'][1]<=.95 and d['table']['Interrupted'][k]['ratio'][1]<=1.02
        assert ('success' if hit else 'negative')==d[label]
    print('Audited skipped lookups, live rows, target prices and timing decisions')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
