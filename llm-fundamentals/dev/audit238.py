"""CPU-only F238 recount with the F231 reference checkpoints and paired draws."""
from pathlib import Path
import sys

import numpy as np

from audit217 import read,sha
from audit228 import recount
from audit231 import GAPS,PROBES,recount_changes


def decision(results,controls,changes):
    summary = {}
    assert set(results)==set(controls)=={'1461','1462'}
    for s,seq in results.items():
        initial,final = seq['0']['Recent'],seq['5000']['Recent']
        references = [controls[s][k]['Dense'] for k in ('0','5000')]
        gain = initial['text']['bpb']-final['text']['bpb']
        cutoff = min(r['text']['bpb'] for r in references)+.030
        check = summary[s] = dict(gain=gain>=.005 and max(changes[s]['start']['text']['ci'])<0,
                                  guard=final['text']['bpb']<=cutoff)
        for p in PROBES:
            for g in GAPS:
                base = [r[p][g]['both'] for r in references]
                assert min(base)>=80 and min(r[p][g]['median'] for r in references)>0
                diag = seq['0']['FullLast'][p][g]
                assert diag['both']>=80 and diag['median']>0
                n = final[p][g]['both']
                valid = n/max(base)>=.80 and final[p][g]['median']>0
                if g=='far' and initial[p][g]['both']/base[0]<.80:
                    valid = valid and initial[p][g]['both']<n
                check[p+'-'+g] = valid
    return dict(checks=summary,decision='negative' if any(False in x.values() for x in summary.values())
                else 'success')


def check(out,late,fresh,tuned):
    setup = read(out/'setup.json')
    data = read(out/'scores.json')
    assert sha(out/'setup.json')==data['setup']
    assert sha(out/'initial.json')==setup['initial']
    for name,h in setup['code'].items():
        assert h==sha(Path(__file__).with_name(name+'.py'))
    for p,source in zip(PROBES,(late,fresh)):
        assert setup[p]==read(source/'setup.json')['stream']
        assert sha(source/'setup.json')==read(source/'verified.json')['setup']
    rows = read(fresh/'setup.json')['rows']
    assert sha(tuned/'verified.json')==setup['continuation']
    old = read(tuned/'verified.json')
    assert old['setup']==sha(tuned/'setup.json')
    assert read(tuned/'setup.json')['orders']==setup['orders']
    controls = old['results']
    total = 0
    for s,states in data['results'].items():
        key = s+'-Recent'
        assert sha(out/(key+'.json'))==data['fits'][key]
        fit = read(out/(key+'.json'))
        assert fit['order']==setup['orders'][s] and set(fit['states'])=={'500','2000','5000'}
        assert set(states)=={'0','500','2000','5000'} and states['0']==read(out/'initial.json')[s]
        updates = np.asarray(fit['updates'])
        assert updates.shape==(5000,2) and np.isfinite(updates).all() and updates.min()>0
        assert 0 < fit['seconds'] < 2400 and fit['peak']>0
        for k,arms in states.items():
            assert set(arms)==({'Recent','FullLast'} if k in ('0','5000') else {'Recent'})
            if k!='0':
                assert sha(out/f'{key}-{k}.pt')==fit['states'][k]
            for arm,entry in arms.items():
                score = entry['text']
                assert len(score['windows'])==32 and abs(score['bpb']-np.mean(score['windows']))<1e-10
                for p in PROBES:
                    raw = np.asarray(entry[p]['scores'])
                    assert raw.shape==(256,2,2)
                    total += raw.size
                    recount(raw[:128],entry[p]['medium'])
                    recount(raw[128:],entry[p]['far'])
        native = states['5000']['Recent']
        refs = dict(start=states['0']['Recent'],dense=controls[s]['5000']['Dense'],
                    fold=controls[s]['5000']['Fold128'])
        diffs = data['changes'][s]
        for k,r in refs.items():
            recount_changes(rows,native,r,diffs[k])
        for k,name in (('0','initial_full'),('5000','final_full')):
            recount_changes(rows,states[k]['FullLast'],states[k]['Recent'],diffs[name])
        recount_changes(rows,states['5000']['FullLast'],states['0']['FullLast'],diffs['both_full'])
    status = decision(data['results'],controls,data['changes'])
    assert status==data['summary'] and total==24576
    return dict(scores=sha(out/'scores.json'),summary=status,steps=10000,checked=total)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Require verification')
    folder,*sources = map(Path,sys.argv[1:])
    audit = check(folder,*sources)
    assert sha(folder/'scores.json')==sha(folder/'verified.json')
    assert audit==read(folder/'audit.json')
    print('F238 CPU audit passed',audit)
