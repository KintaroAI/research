"""F490. Check probabilities, coverage, timing and decisions by an independent CPU replay."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
from lateaccess_data import PINS

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00478-subword-lateaccess.json'
eq = np.testing.assert_array_equal
METHODS = ('Soft','Silent','Selective','Recalibrated','Late','LateSoft','Rotate')


def near(x,y):
    np.testing.assert_allclose(x, y, atol=8e-12, rtol=0)


def validate(out, root):
    proof = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert proof == load(out/'scores.json') and proof['setup'] == digest(out/'setup.json')
    assert cfg['spec_sha256'] == digest(SPEC) and load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert cfg['seed'] == 4901 and cfg['reveal'] == 8 and cfg['threshold'] == np.log2(15.)
    assert all(x['value'] == 0 for x in cfg['observations'])
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == v
    parents = {}
    for number,(stem,h) in PINS.items():
        path = parents[number] = root/f'exp_{number:05d}'/('001_'+stem)
        assert digest(path/'verified.json') == h == cfg['sources'][str(number)]
        history = load(path/'verified.json')
        assert history['setup'] == digest(path/'setup.json')
        checks = history['raw'] if number == 488 else dict(records=history['raw'])
        for k,value in checks.items():
            assert digest(path/(k+'.npz')) == value
    old = load(parents[483]/'setup.json')
    assert cfg['cuts'] == {k:old[k] for k in ('old','cut')}
    assert set(proof['cases']) == set(proof['raw']) == set(cfg['controls'])
    return cfg, proof, parents


def bits(x):
    return np.subtract(x[...,0],x[...,1],dtype='f8')/np.log(2.)


def provenance(rows, paths, name, scope):
    def compare(z, prefix, index=slice(None)):
        for field in ('SoftGain','SelectiveGain'):
            near(rows[field], z[prefix+field][index])
    if name == 'F476':
        with np.load(paths[483]/'records.npz') as z:
            compare(z, scope)
            eq(rows['candidate'], z[scope+'Future'])
            eq(rows['recent'], z['Recent'])
            eq(rows['right'], z[scope+'Slot'] == z['Location'])
            eq(rows['lead'], z[scope+'Gap'])
    elif name.startswith('Pair'):
        p = paths[488]
        group = int(scope == 'Missing')
        with np.load(p/f'n{name[4:]}-paired.npz') as z:
            compare(z, 'Pair', group)
            eq(rows['right'],z['Pair-hit'][group])
            eq(rows['offer'],z['Pair-offer'][group])
        with np.load(p/'references.npz') as z:
            eq(rows['recent'], bits(z['recent']))
        for bank in (0,1):
            idx = (np.arange(1536)//768 == (bank ^ group))
            with np.load(p/f'n{name[4:]}b{bank}-Pair.npz') as z:
                eq(rows['candidate'][idx], bits(z['future'][idx]))
                eq(rows['lead'][idx], z['gap'][idx])
    else:
        with np.load(paths[486]/'records.npz') as z:
            panel = name[1]
            group = name[1:]+'_'
            compare(z,group+scope)
            eq(rows['right'],z[group+scope+'Choose'])
            eq(rows['offer'],z[group+scope+'Offer'])
            eq(rows['lead'],z[group+scope+'Gap'])
            eq(rows['recent'],bits(z[group+'Recent']))
            slot = z[group+scope+'Slot']
            code = z[panel+'labels'][0,slot]+65536*np.arange(len(slot))
            reverse = {int(key):i for i,key in enumerate(z[group+'FutureCode'])}
            order = [reverse[int(v)] for v in code]
            eq(rows['candidate'],bits(z[group+'FuturePrice'][order]))


def check_policy(raw, cuts, p, stats):
    a, b = raw['recent'], raw['candidate']
    n = len(a)
    accept = raw['lead'] > cuts['old' if p in ('Soft','Silent') else 'cut']
    future = ((a[:,:8]-b[:,:8]).sum(1) > np.log2(15.)) & ~accept
    eq(raw['Evidence'],(a[:,:8]-b[:,:8]).sum(1))
    if p == 'Rotate':
        for bank in range(0,n,768):
            pool = np.flatnonzero(~accept[bank:bank+768])+bank
            if len(pool):
                idx = (np.arange(len(pool))-len(pool)//2) % len(pool)
                future[pool] = future[pool[idx]]
    late = future if p in ('Late','Rotate') else np.zeros(n, bool)
    first = np.where(accept, .75, 1/16 if p in ('Soft','Recalibrated') else 0.)
    second = np.where(late, .75, (~accept)/16 if p == 'LateSoft' else 0.)
    assert not (first*second).any()
    eq(raw[p+'Initial'], first)
    eq(raw[p+'Second'], second)
    was_active = first > 0
    extra = 103 if p in ('Late','LateSoft','Rotate') else 0
    work = 823+np.where(was_active | (second > 0), 127, extra)
    eq(raw[p+'Positions'], work)
    assert work.sum() == stats['positions']
    # Before a deferred start, both components issue the identical Recent forecast.
    delayed = (~was_active)[:,None] & (np.arange(32) < 8)
    w = (first+second)[:,None]
    with np.errstate(divide='ignore'):
        x = np.log2(1.-w)-a.cumsum(1)
        y = np.log2(w)-np.where(delayed,a,b).cumsum(1)
    budget = np.logaddexp2(x,y)
    issued = -np.diff(budget,axis=1,prepend=0.)
    prob = np.column_stack([w,np.exp2((y-budget)[:,:-1])])
    prob[delayed] = 0
    near(raw[p+'Cost'],issued)
    near(raw[p+'Weight'],prob)
    eq(raw[p+'Cost'][delayed], a[delayed])
    saving = (a.sum(1)+budget[:,-1])/32
    near(raw[p+'Gain'],saving)
    near(stats['gain'],saving.mean())
    near(stats['first'],(a[:,:8]-issued[:,:8]).sum(1).mean()/32)
    near(stats['last'],(a[:,8:]-issued[:,8:]).sum(1).mean()/32)
    near(stats['by_bank'],saving.reshape(-1,768).mean(1))
    penalties = np.maximum(0.,-32*saving)
    near(stats['gross'],penalties.mean()/32)
    near(stats['worst'],penalties.max())
    assert penalties.max() <= 2+1.e-10
    for k,t in [('harmed',1.e-10),('above_tenth',.1),('above_one',1.)]:
        assert (penalties > t).sum() == stats[k]
    assert stats['high'] == (accept | late).sum()
    assert stats['held'] == ((first+second) == 0).sum()
    assert stats['low_late'] == (second == .0625).sum()
    near(stats['extra'],work.sum()/raw['SelectivePositions'].sum()-1)
    for k,m in [('early',accept),('late',late)]:
        record = stats[k]
        wrong = m & ~raw['right']
        assert m.sum() == record['n'] and wrong.sum() == record['wrong']
        assert (m & (penalties > 1e-10)).sum() == record['hurt']
        near(record['right_saved'],saving[m & raw['right']].sum()/n)
        near(record['wrong_saved'],saving[wrong].sum()/n)
    return saving


def sampler(n):
    rng = np.random.default_rng(4901)
    ids = rng.integers(768,size=(5000,n//768,768))
    return np.array([np.bincount(v,minlength=768) for v in ids.reshape(-1,768)],
                    'f8').reshape(5000,n)


def intervals(sample, yes, no, high, report):
    a, b = yes['Late'], no['Late']
    values = dict(saved=a, soft=yes['Soft'], margin=a-.9*yes['Soft'],
                  incremental=a-yes['Selective'], rotation=a-yes['Rotate'],
                  wait=yes['LateSoft']-yes['Recalibrated'], missing=b, missing_diff=b-no['Selective'],
                  harmed=(-32*b > 1e-10), permission=high)
    matrix = np.column_stack(list(values.values()))
    bounds = np.percentile(sample@matrix/len(a),[2.5,97.5],axis=0)
    tests = dict(zip(values,np.vstack((matrix.mean(0),bounds)).T,strict=True))
    assert set(tests) == set(report['ci'])
    for key,v in tests.items():
        near(v,report['ci'][key])
    def judge(valid,clear):
        if not valid:
            return 'negative'
        return 'success' if clear else 'inconclusive'
    def ok(lo,hi):
        return (tests['margin'][lo] > 0 or (lo == 0 and tests['margin'][lo] == 0)) and (
                tests['missing'][lo] >= -.002 and max(tests['permission'][hi],tests['harmed'][hi]) <= .03)
    def useful(idx):
        return min(tests['incremental'][idx],tests['rotation'][idx]) > 0 and tests['missing_diff'][idx] >= -.001
    state = 'inconclusive'
    if tests['soft'][0] >= .010 and tests['soft'][1] > 0:
        state = judge(ok(0,0),ok(1,2))
    assert report['decision'] == dict(transfer=state,helpful=judge(useful(0),useful(1)))


def main(out,root):
    cfg, proof, paths = validate(out,root)
    draws = {}
    for name, report in proof['cases'].items():
        file = out/(name+'.npz')
        assert digest(file) == proof['raw'][name]
        gains = {}
        with np.load(file) as z:
            for k in ('Present','Missing'):
                rows = {key[len(k):]:z[key] for key in z.files if key.startswith(k)}
                provenance(rows,paths,name,k)
                info = report['conditions'][k]
                n = len(rows['lead'])
                assert info['n'] == n and info['right'] == rows['right'].sum()
                assert info['offer'] == rows['offer'].sum()
                gains[k] = {p:check_policy(rows, cfg['cuts'], p, info['rows'][p]) for p in METHODS}
                eq(rows['LatePositions'].reshape(-1,768).sum(1),rows['RotatePositions'].reshape(-1,768).sum(1))
            high = (z['MissingLateInitial']+z['MissingLateSecond']) > 0
        if n not in draws:
            draws[n] = sampler(n)
        intervals(draws[n],gains['Present'],gains['Missing'],high,report)
        print(name,'verified',flush=True)
    for k,v in proof['decision'].items():
        signs = [proof['cases'][key]['decision'][k] for key in ('F476','Pair65536','Pair524288')]
        assert v == next(t for t in ('negative','inconclusive','success') if t in signs)
    print('Confirmed all outcomes with independent sequence and count calculations')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
