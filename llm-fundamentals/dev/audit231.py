"""Independent CPU recount of F231 fits, paired gains, intervals and thresholds."""
from pathlib import Path
import sys
import numpy as np

from audit217 import read, sha
from audit228 import recount

PROBES = ('shift','scatter')
GAPS = ('medium','far')


def decision(results):
    assert set(results)=={'1461','1462'}
    checks = {}
    for seed,series in results.items():
        x = series['5000']['Fold128']
        before,after = (series[k]['Dense'] for k in ('0','5000'))
        limit = min(a['text']['bpb'] for a in (before,after))+.03
        record = checks[seed] = dict(text=x['text']['bpb']<=limit)
        for p in PROBES:
            for g in GAPS:
                a,b = before[p][g],after[p][g]
                assert min(a['median'],b['median'])>0 and min(a['both'],b['both'])>=80
                n = x[p][g]['both']
                ok = n/max(a['both'],b['both'])>=.8 and x[p][g]['median']>0
                old = series['0']['Fold128'][p][g]['both']
                if g=='far' and old/a['both']<.8:
                    ok = ok and n>old
                record[p+'-'+g] = ok
    return dict(decision='negative' if any(False in r.values() for r in checks.values())
                else 'success',checks=checks)


def interval(values,ids,record):
    assert abs(values.mean()-record['diff'])<1e-10
    ci = np.quantile(values[ids].mean(1),(.025,.975))
    np.testing.assert_allclose(ci,record['ci'],rtol=0,atol=1e-10)


def recount_changes(rows,x,y,data):
    rng = np.random.default_rng(231)
    interval(np.asarray(x['text']['windows'])-y['text']['windows'],
             rng.choice(32,(5000,32)),data['text'])
    for p in PROBES:
        for j,g in enumerate(GAPS):
            sl = slice(j*128,(j+1)*128)
            def wins(entry):
                z = np.asarray(entry[p]['scores'])[sl]
                return (z[:,0,0]>z[:,0,1]) & (z[:,1,1]>z[:,1,0])
            a,b = wins(x),wins(y)
            change = data[p][g]
            assert change['won']==sum(a & ~b) and change['lost']==sum(b & ~a)
            if p=='scatter':
                order = np.array(sorted(range(128),key=lambda i:rows[sl][i]['first']//128))
                idx = np.random.default_rng(228).choice(4,(5000,128))
                ids = order[idx+np.arange(128)//4*4]
            else:
                ids = rng.choice(128,(5000,128))
            interval(a.astype(int)-b,ids,change)


def check(out,late,fresh):
    setup = read(out/'setup.json')
    data = read(out/'scores.json')
    assert data['setup']==sha(out/'setup.json')
    for name,h in setup['code'].items():
        assert h==sha(Path(__file__).with_name(name+'.py'))
    for p,source in zip(PROBES,(late,fresh)):
        assert setup[p]==read(source/'setup.json')['stream']
        assert sha(source/'setup.json')==read(source/'verified.json')['setup']
    rows = read(fresh/'setup.json')['rows']
    assert setup['initial']==sha(out/'initial.json')
    for s,items in data['results'].items():
        assert items['0']==read(out/'initial.json')[s]
        assert set(items)=={'0','500','2000','5000'} and set(data['changes'][s])==set(items)
        for a in ('Dense','Fold128'):
            key = f'{s}-{a}'
            log = read(out/(key+'.json'))
            assert data['fits'][key]==sha(out/(key+'.json'))
            assert log['order']==setup['orders'][s] and set(log['states'])==set(items)-{'0'}
            z = np.asarray(log['updates'])
            assert z.shape==(5000,2) and np.isfinite(z).all() and z.min()>0
            assert 0 < log['seconds'] < 2400 and log['peak']>0
            for k,val in log['states'].items():
                assert val==sha(out/f'{key}-{k}.pt')
        for k,pair in items.items():
            assert set(pair)=={'Dense','Fold128'}
            for entry in pair.values():
                text = entry['text']
                assert len(text['windows'])==32 and abs(np.mean(text['windows'])-text['bpb'])<1e-10
                for p in PROBES:
                    z = np.array(entry[p]['scores'])
                    assert z.shape==(256,2,2)
                    recount(z[:128],entry[p]['medium'])
                    recount(z[128:],entry[p]['far'])
            for ref,previous in (('matched',pair['Dense']),('initial',items['0']['Fold128'])):
                recount_changes(rows,pair['Fold128'],previous,data['changes'][s][k][ref])
    summary = decision(data['results'])
    assert summary==data['summary']
    return dict(summary=summary,scores=sha(out/'scores.json'),steps=20000,late_scores=32768)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification must be enabled')
    folder,*sources = map(Path,sys.argv[1:])
    audit = check(folder,*sources)
    assert sha(folder/'scores.json')==sha(folder/'verified.json')
    assert audit==read(folder/'audit.json')
    print('F231 CPU audit passed',audit)
