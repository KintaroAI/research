"""F225. CPU recount from independent Bridge and Dense archives and letter arrays."""
from pathlib import Path
import math
import sys

import numpy as np

from audit216 import close, digest, load, win
from audit217 import check_stats, interval
import audit219

SEEDS = ('1461','1462')
SLICES = dict(medium=slice(0,128),far=slice(128,256))


def check_report(record,rows):
    scores = record['scores']
    assert np.shape(scores)==(256,2,2) and np.isfinite(scores).all()
    for gap,sl in SLICES.items():
        group,values = rows[sl],scores[sl]
        check_stats(record[gap],values,group)
        splits = {k:[] for k in ('different','same','clear','prior')}
        for i,r in enumerate(group):
            a,b = r['pair']
            splits['same' if a[0]==b[0] else 'different'].append(i)
            splits['prior' if sum(r['prefix_counts']) else 'clear'].append(i)
        for key,indices in splits.items():
            check_stats(record[gap]['splits'][key],[values[i] for i in indices],
                        [group[i] for i in indices])


def verdict(records,summary):
    assert set(records)==set(summary['starts'])==set(SEEDS)
    draws = np.random.default_rng(225).integers(128,size=(5000,128))
    outcome = {'medium':[],'far':[]}
    for s in SEEDS:
        assert set(records[s])=={'Dense','Base','Last4'}
        for gap,sl in SLICES.items():
            summary_row = summary['starts'][s][gap]
            x = {k:v['scores'][sl] for k,v in records[s].items()}
            counts = {k:sum(win(np.array(z)) for z in values) for k,values in x.items()}
            a,b,d = [counts[k] for k in ('Last4','Base','Dense')]
            assert d>0 and (summary_row['last'],summary_row['base'],summary_row['dense'])==(a,b,d)
            close(summary_row['fraction'],a/d)
            target = x['Last4']
            for other in ('Base','Dense'):
                contrast = interval(target,x[other],draws)
                assert summary_row[other]==contrast
                assert a==contrast['shared']+contrast['won']
                assert counts[other]==contrast['shared']+contrast['lost']
                for key,i,j in [('correct',0,1),('foil',1,0)]:
                    change = [(c[0][i]+c[1][j]-v[0][i]-v[1][j])/2
                              for c,v in zip(x[other],target,strict=True)]
                    delta = summary_row['cost'][other][key]
                    close(delta['delta_bits'],sum(change)/128)
                    close(delta['ci'],np.quantile(np.take(change,draws).sum(1)/128,[.025,.975]))
            if gap=='far':
                last = sum(-v[0][0]-v[1][1] for v in target)
                base = sum(-v[0][0]-v[1][1] for v in x['Base'])
                test = dict(recall=a>=math.ceil(4*d/5),cost=last<base,gain=summary_row['Base']['ci'][0]>0)
            else:
                test = dict(preserve=b-a<=5)
            assert summary_row['gates']==test and summary_row['passed']==all(test.values())
            outcome[gap].append(all(test.values()))
    for key,status in outcome.items():
        assert summary[key]==('success' if all(status) else 'negative')
    assert summary['decision']==('success' if all(map(all,outcome.values())) else 'negative')


def accounting(rows):
    t = 8192
    ref = audit219.accounting(rows)
    key = ref['Key']
    legal = sum(i-max(0,i//128-4)*128+1 for i in range(t))
    window = dict(causal_slots=legal,rectangle_per_head=512**2+60*640*128,
                  kv_rows=512+60*640,calls=2)
    native = dict(legal_with_zeros=3*key['legal_with_zeros']+legal,
                  allocated=3*key['allocated']+window['rectangle_per_head'])
    extra = ref['Last4']
    groups = {}
    for name,sl in SLICES.items():
        count = covered = unused = 0
        assert len(rows[sl])==128
        for r in rows[sl]:
            length = len(r['pair'][0])
            assert r['target']==r['first']+length+r['gap']
            queries = range(r['target']-1,r['target']+length-1)
            left = [(q//128-4)*128 for q in queries]
            if name=='medium':
                assert 256<=r['gap']<=511 and all(p<=r['first'] for p in left)
                covered+=1
            else:
                assert r['gap']>=640 and all(p>=r['first']+length for p in left)
            count+=length*(2*r['target']+length-1)//2
            unused+=4-length
        groups[name] = dict(scored_pairs=count/128,unscored_queries=unused,
                            stories=128,native_covers_all=covered)
    return dict(key_per_layer=key,window=window,Base=native,extra=extra,groups=groups,
                Last4=dict(allocated=native['allocated']+4*t,
                           legal_with_zeros={g:native['legal_with_zeros']+extra[g] for g in SLICES}),
                Dense=dict(allocated=4*t*t,legal=4*sum(range(1,t+1))),
                heads=4,sequences=1024,kv_bytes_layer_four=16*2**20,kv_bytes_window=640*2048)


def verify_early(root,setup,seed):
    sig = setup['weights'][seed]
    path = lambda suffix:root/f'Bridge-{seed}{suffix}'
    for kind,suffix in [('fit','.json'),('weights','-resume.pt'),('scores','-scores.json'),
                        ('verification','-verified.json'),('scope','-scope.json'),
                        ('scope_verified','-scope-verified.json')]:
        assert sig[kind]==digest(path(suffix))
    scope = load(path('-scope-verified.json'))
    primary = load(path('-verified.json'))
    assert primary['saved']==sig['scores'] and scope['saved']==sig['scope']
    assert scope['checkpoint']==sig['weights']==primary['checkpoint']
    earlier = np.asarray(setup['early'][seed])
    for gap,sl in SLICES.items():
        saved = setup['drifts'][seed][gap]
        original = scope['far'] if gap=='far' else load(path('-scores.json'))['intact']
        current = earlier[sl]
        expected = np.asarray(original['scores'])
        assert current.shape==expected.shape==(128,2,2)
        drift = abs(current-expected)
        close([saved['mean'],saved['maximum']],[drift.mean(),drift.max()])
        assert saved['both']==sum(map(win,current))
        assert saved['flips']==sum(win(a)!=win(b) for a,b in zip(current,expected,strict=True))
        assert saved['mean']<=.005 and saved['flips']<=2


def main(out,cache,prior,recall,original,bridge,layout,reference):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    here = Path(__file__).resolve().parent
    plan = here.parent/'tasks/00213-bridge-retry.json'
    setup = load(out/'setup.json')
    assert setup['spec_sha256']==digest(plan) and load(plan)['plan_sha256']==digest(plan.with_suffix('.md'))
    assert all(digest(here/(name+'.py'))==stamp for name,stamp in setup['code'].items())
    audit219.admitted(setup,load(plan))
    assert setup['training']==digest(original/'setup.json') and setup['bridge']==digest(bridge/'setup.json')
    assert setup['fixture']==digest(prior/'setup.json') and setup['recall']==digest(recall/'verified.json')
    assert setup['layout']==digest(layout/'setup.json') and setup['shifted']==digest(layout/'verified.json')
    assert setup['report']==digest(cache/'report.bin') and setup['reference']==digest(reference/'verified.json')
    assert setup['inputs']==load(layout/'setup.json')['stream']
    rows = load(layout/'setup.json')['rows']
    data = load(out/'verified.json')
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    assert data['work']==accounting(rows)
    reference_data = load(reference/'verified.json')['records']
    for s in SEEDS:
        verify_early(bridge,setup,s)
        records = data['results'][s]
        assert records['Dense']['scores']==reference_data['Dense-'+s]['Late']['scores']
        for item in records.values():
            check_report(item,rows)
        for arm in ('Base','Last4'):
            meta = data['trials'][s][arm]
            assert all(value>0 and math.isfinite(value) for value in meta['timing'].values())
            path = out/f'{s}-{arm}.npz'
            assert digest(path)==meta['sha']
            with np.load(path) as f:
                audit219.schedule(f['positions'],rows,arm)
                lp = f['letters']
            close(lp.sum(-1)/math.log(2),records[arm]['scores'])
            for group,sl in SLICES.items():
                audit219.paired(lp[sl],rows[sl],meta[group])
    verdict(data['results'],data['summary'])
    print('Independent audit',data['summary']['decision'],digest(out/'verified.json'))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
