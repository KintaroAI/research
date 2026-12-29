"""Independent CPU checks for F224. Uses only saved arrays and earlier artifacts."""
from pathlib import Path
import math
import sys

import numpy as np

import audit216 as text
import audit217 as metrics
import audit219 as archive
from audit216 import close, digest, load

SEEDS = ('1461','1462')
FEATURES = ('Last4','WideLast4','Ask4')
BASES = {'Dense':'Dense','Base':'Key'}
GAPS = {'medium':slice(128),'far':slice(128,256)}


def inspect_names(out,old,reference,rows,data,seed):
    current = data['results'][seed]
    assert set(current)==set((*FEATURES,*BASES))
    draws = np.random.default_rng(224).integers(128,size=(5000,128))
    for tag,record in current.items():
        now = np.array(record['scores'])
        past = old/f'{seed}-{tag}.npz'
        assert digest(past)==load(old/'verified.json')['results'][seed][tag]['sha']
        with np.load(past) as disk:
            earlier = disk['letters'].sum(-1)/math.log(2)
        if tag in BASES:
            base = reference['records'][BASES[tag]+'-'+seed]
            assert record['scores']==base['Late']['scores']
            assert record['timing'] is None
            for gap,sl in GAPS.items():
                values = now[sl].tolist()
                part = record[gap]
                metrics.check_stats(part,values,rows[sl])
                metrics.check_stats(part['unshifted'],earlier[sl].tolist(),rows[sl])
                assert metrics.interval(values,earlier[sl],draws)==part['versus_original']
                for name,choose in [('same',lambda r:r['pair'][0][0]==r['pair'][1][0]),
                                    ('different',lambda r:r['pair'][0][0]!=r['pair'][1][0]),
                                    ('prior',lambda r:any(r['prefix_counts'])),
                                    ('clear',lambda r:not any(r['prefix_counts']))]:
                    ix = [i for i,r in enumerate(rows[sl]) if choose(r)]
                    metrics.check_stats(part['splits'][name],[values[i] for i in ix],
                                        [rows[sl][i] for i in ix])
                check = np.array(base['Early']['scores'])[sl]
                delta = abs(check-earlier[sl])
                drift = data['drift'][seed][tag][gap]
                close([delta.mean(),delta.max()],[drift['mean'],drift['maximum']])
                hits = list(map(text.win,check))
                assert drift['both']==sum(hits)
                assert drift['flips']==sum(a!=b for a,b in zip(hits,map(text.win,earlier[sl])))
        else:
            raw = out/f'{seed}-{tag}.npz'
            saved = data['requests'][seed][tag]
            assert digest(raw)==saved['sha'] and saved['timing']==record['timing']
            with np.load(raw) as f:
                archive.schedule(f['positions'],rows,tag)
                lp = f['letters']
            for gap,sl in GAPS.items():
                archive.paired(lp[sl],rows[sl],saved[gap])
            close(lp.sum(-1)/math.log(2),now)
            metrics.check_record(record,dict(scores=earlier.tolist()),rows,draws)


def verdict(records,summary):
    assert set(records)==set(SEEDS)
    draws = np.random.default_rng(224).integers(128,size=(5000,128))
    passed = []
    for seed in SEEDS:
        for gap,sl in GAPS.items():
            run = records[seed]
            report = summary['starts'][seed][gap]
            scores = {a:rec['scores'][sl] for a,rec in run.items()}
            hit = {a:sum(text.win(np.asarray(v)) for v in batch) for a,batch in scores.items()}
            assert report['last']==hit['Last4'] and report['dense']==hit['Dense']>0
            close(report['fraction'],hit['Last4']/hit['Dense'])
            for tag in ('Base','Dense','WideLast4','Ask4'):
                assert report[tag]==metrics.interval(scores['Last4'],scores[tag],draws)
                diff = np.array([(a[0][0]+a[1][1]-b[0][0]-b[1][1])*.5
                                for a,b in zip(scores[tag],scores['Last4'],strict=True)])
                close(report['cost'][tag]['delta_bits'],diff.mean())
                close(report['cost'][tag]['ci'],np.quantile(diff[draws].sum(1)/128,[.025,.975]))
            ok = hit['Last4']>=.8*hit['Dense'] and report['Base']['ci'][0]>0
            assert report['passed']==ok
            passed.append(ok)
    assert summary['decision']==('success' if all(passed) else 'negative')


def masks(tokens,paths):
    mask = np.full(tokens.shape,-1)
    delayed = np.zeros(tokens.shape,bool)
    for row,values in enumerate(paths['Auto']):
        for i,p in enumerate(values):
            if p>=0:
                mask[row,p] = i%3
        for p in paths['Delay64'][row]:
            if p>=0:
                delayed[row,p] = True
    eligible = np.isin(tokens,np.arange(65,91))
    eligible[:,:256] = False
    return dict(all=mask>=-1,automatic=mask>=0,remaining=mask<0,afterCapital=mask==0,
                afterOne=mask==1,afterTwo=mask==2,eligible=eligible,
                unselected=eligible&(mask!=0),delayed=delayed)


def inspect_text(arrays,paths,tokens,stats,changes):
    groups = masks(tokens,paths)
    reads = dict(arrays)
    for tag in ('Auto','Delay64'):
        values = reads[tag] = arrays['Base'].copy()
        for i,positions in enumerate(paths[tag]):
            slots = positions[positions>=0]
            values[i,slots] = arrays['Global'][i,slots]
    assert set(reads)==set(stats)==set(changes)
    index = np.random.default_rng(224).integers(len(tokens),size=(5000,len(tokens)))
    for arm,values in reads.items():
        assert values.shape==(*tokens.shape,2)
        text.check_ordinary(values,groups,stats[arm])
        delta = values[:,:,0].mean(1,dtype=float)-arrays['Base'][:,:,0].mean(1,dtype=float)
        close(changes[arm]['delta_bpb'],delta.mean())
        close(changes[arm]['ci'],np.quantile(delta[index].mean(1),[.025,.975]))
        assert changes[arm]['improved']==int((delta<0).sum())


def budget(rows,paths):
    t = 8192
    native = archive.accounting(rows)
    regular = {a:native[a] for a in ('Key','Dense')}
    requests = {a:native[a] for a in FEATURES}
    lengths = [min(640,i) for i in range(1,t+1)]
    wide = dict(legal=sum(lengths),allocated=sum(32*(640+32) for _ in range(t//32)))
    k = regular['Key']['allocated']
    extra = {tag:text.accounting(pos,paths['Auto'],t) for tag,pos in paths.items()}
    gated = text.budget(t)['gated']
    each = dict(Base=4*k,Dense=4*t**2,Global=3*k+t**2,Wide=3*k+672*t)
    actual = sum(each.values())
    each.update({tag:4*k+78*t for tag in paths})
    return dict(regular=regular,requests=requests,wide=wide,gate=gated,gate_totals=extra,
                text_allocated=each,actual_text_allocated=actual,
                name_allocated=dict(Last4=4*k+4*t,WideLast4=4*k+4*643,Ask4=4*k+16*t),
                kv_bytes_all=64*2**20,kv_bytes_layer_four=16*2**20,kv_bytes_window=640*2048)


def main(out,cache,prior,recall,train,placement,early,late):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    here = Path(__file__).resolve().parent
    plan = here.parent/'tasks/00212-last-retry.json'
    setup = load(out/'setup.json')
    assert digest(plan)==setup['spec_sha256'] and load(plan)['plan_sha256']==digest(plan.with_suffix('.md'))
    assert all(digest(here/(k+'.py'))==v for k,v in setup['code'].items())
    archive.admitted(setup,load(plan))
    data = load(out/'verified.json')
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    assert setup['training']==digest(train/'setup.json')
    assert setup['fixture']==digest(prior/'setup.json') and setup['recall']==digest(recall/'verified.json')
    assert setup['placement']==digest(placement/'setup.json')
    assert setup['shifted']==digest(placement/'verified.json')
    assert setup['original']==digest(early/'verified.json') and setup['reference']==digest(late/'verified.json')
    assert setup['report']==digest(cache/'report.bin')
    report = np.fromfile(cache/'report.bin',np.uint8)
    tokens = report[256*8192:288*8192].reshape(32,8192)
    shifted = load(placement/'setup.json')
    rows = shifted['rows']
    assert setup['inputs']==shifted['stream']
    paths = {tag:text.online(tokens,d) for tag,d in [('Auto',0),('Delay64',64)]}
    assert digest(out/'routes.npz')==data['traces']
    with np.load(out/'routes.npz') as f:
        for tag,pos in paths.items():
            np.testing.assert_array_equal(f[tag],pos)
    assert budget(rows,paths)==data['work']
    reference = load(late/'verified.json')
    for s in SEEDS:
        inspect_names(out,early,reference,rows,data,s)
        arrays = {}
        for arm in ('Dense','Base','Global','Wide'):
            path = out/f'{s}-{arm}.npy'
            assert digest(path)==data['runs'][s][arm]['sha']
            arrays[arm] = np.load(path)
        inspect_text(arrays,paths,tokens,data['text'][s],data['changes'][s])
    verdict(data['results'],data['summary'])
    print('Independent audit',data['summary']['decision'],digest(out/'verified.json'))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
