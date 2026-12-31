"""F502. Reconstruct prompts, full logits' answer scores, identities and intervals on CPU."""
from pathlib import Path
from itertools import combinations
import sys

import numpy as np

from audit257 import load,digest
from subword_pairs import prepare

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00490-subword-namecheck.json'
METHODS = ['Local','Recent','Mean','Tree','Time8']
ORDER = ['Time8','Tree','Recent','Mean','Local']
eq = np.testing.assert_array_equal


def near(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)


def validate(out,args):
    cfg,report = load(out/'setup.json'),load(out/'verified.json')
    assert report == load(out/'scores.json') and report['setup'] == digest(out/'setup.json')
    assert report['raw'] == digest(out/'names.npz')
    assert digest(SPEC) == cfg['spec_sha256'] and digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == v
    assert cfg['seed'] == 5021 and cfg['order'] == ORDER and cfg['wins'] == 78
    assert cfg['device_check']['changed'] <= 1 and cfg['device_check']['maximum'] < .0001
    assert max(cfg['batch_error'].values()) < .002 and len(cfg['batch_error']) == 6
    assert not any(x['value'] for x in cfg['observations'])
    for n,path in zip((257,435,496,498,431,258),args[:6],strict=True):
        assert digest(path/'verified.json') == cfg['f'+str(n)]
    assert digest(args[1]/'DenseLong-16384.pt') == cfg['checkpoint']
    assert digest(args[4]/'predictions.npz') == load(args[4]/'verified.json')['raw']
    return report, dict(np.load(out/'names.npz'))


def prompts(data,f257,_,f496,f498,f431,f258,f228,f242,cache):
    rows,inputs = prepare(f257,cache,f228,f242)
    assert rows == load(f258/'rows.json')
    with np.load(f431/'predictions.npz') as z:
        for k in ('chosen','insert','sentence','tgt','cue','q'):
            eq(data[k],z[k])
    src = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    pieces = [bytes.fromhex(v).rstrip() for v in load(f257/'pieces.json')]
    chosen = data['chosen']
    assert len(set(chosen)) == 128 and np.bincount(np.digitize(chosen,[128,256])).tolist() == [32,32,64]
    for i,index in enumerate(chosen):
        seq = inputs[index,:,0]
        r = rows[index]
        q,loc = r['lo'][0][0]-1, r['cue'][0][0]
        eq(inputs[index,0,:,q+1],data['tgt'][i])
        assert q == data['q'][i] and loc == data['cue'][i]
        boundary = [j for j in range(loc+1,q) if pieces[seq[0,j]].endswith((b'.',b'!',b'?'))]
        cut = min(boundary,key=lambda j:abs(j-(q+loc)//2))+1
        assert cut == data['insert'][i]
        start = i*(65536-1024)
        h = np.repeat(src[start:start+3072][None],2,axis=0)
        for tag,j in [('Lead',0),('Gap',cut)]:
            x = np.hstack([seq[:,:j],h,seq[:,j:]])
            eq(x,data[tag+'Text'][i])
            assert q+3072 == data[tag+'Q'][i]
            cue = loc+3072*(tag == 'Lead')
            assert data[tag+'Cue'][i] == cue and cue < q+3072
            eq(np.flatnonzero(x[0] != x[1]),[cue])
            if tag == 'Gap':
                eq(x[0,-1024:],x[1,-1024:])


def events(raw,k,full):
    z = raw[k].astype('f8')
    assert z.shape == (128,2,10000) and np.isfinite(z).all()
    norm = np.logaddexp.reduce(z,axis=2)
    ids = raw['tgt']
    choice = z.argmax(2)
    logits = z[np.arange(128)[:,None,None],np.arange(2)[None,:,None],ids[:,None,:]]
    a,b,c,d = logits.reshape(128,4).T
    win = (a > b) & (d > c)
    shift = (a-b+d-c)/(2*np.log(2.))
    near(shift,raw[k+'_shift'])
    near((logits-norm[:,:,None])/np.log(2.),raw[k+'_scores'])
    values = (norm-np.stack([a,d],axis=1))/np.log(2.)
    near(values,raw[k+'_loss'])
    right = choice == ids
    eq(win,raw[k+'_strict'])
    eq(right,raw[k+'_correct'])
    eq(choice,raw[k+'_choice'])
    p = np.exp(full-full.max(-1,keepdims=True))
    p /= p.sum(-1,keepdims=True)
    kl = (p*(np.log(p)-z+norm[...,None])).sum(-1)/np.log(2.)
    near(kl,raw[k+'_kl'])
    return dict(strict=win,shift=shift,choice=choice,correct=right,kl=kl,loss=values)


def bounds(a,idx):
    return [a.mean(),*np.quantile(a[idx].mean(1),[.025,.975])]


def rows(record,x,both,idx,eligible):
    wins,move = x['strict'],x['shift']
    assert record['wins'] == wins.sum() and record['positives'] == (move>0.).sum()
    assert record['meaningful'] == (move>.1).sum()
    near(record['median'],np.median(move))
    near(record['influence'],bounds(move,idx))
    assert record['first'] == x['correct'].sum() and record['both'] == x['correct'].all(1).sum()
    near(record['kl'],x['kl'].mean())
    near(record['loss'],x['loss'].mean())
    for other in ('Full','Local'):
        r = record[other]
        y = both[other]
        ref = y['strict']
        assert r['kept'] == np.count_nonzero(wins & ref)
        assert r['lost'] == ref.sum()-r['kept'] and r['gained'] == wins.sum()-r['kept']
        near(r['delta'],bounds((wins*1.-ref)*128,idx))
        near(r['directional'],bounds(move-y['shift'],idx))
        assert r['top_held'] == (x['correct'] & y['correct']).sum()
        assert r['top_gained'] == x['correct'].sum()-r['top_held']
        assert r['top_lost'] == y['correct'].sum()-r['top_held']
        assert r['top_changed'] == (x['choice'] != y['choice']).sum()
        near(r['top_delta'],bounds((x['correct'].sum(1)-y['correct'].sum(1))*128,idx))
    if eligible:
        base = both['Full']['strict']
        for k,w in [('total',wins),('identity',base & wins)]:
            cases = 10*w-9*base
            samples = cases[idx].sum(1)/10.
            band = [cases.sum()/10.,*np.quantile(samples,[.025,.975])]
            near(band,record[k]['margin'])
            verdict = 'negative' if band[0]<0 else ('success' if band[1]>=0 else 'inconclusive')
            assert record[k]['decision'] == verdict
    else:
        assert 'total' not in record and 'identity' not in record


def rankings(report,stats,draw):
    full = stats['Full']
    eligible = full['strict'].sum() >= 64
    assert report['eligible'] == eligible
    for k,x in stats.items():
        rows(report['table'][k],x,stats,draw,eligible)
    if not eligible:
        assert report['decision'] == 'unqualified' and not report['tests']
        return
    values = dict(held=lambda x:-1.*(x['strict'] & full['strict']),count=lambda x:-1.*x['strict'],
                  correct=lambda x:-x['correct'].mean(1),
                  changed=lambda x:(x['choice'] != full['choice']).mean(1),
                  kl=lambda x:x['kl'].mean(1))
    for label,fn in values.items():
        r = report['tests'][label]
        arr = {k:fn(stats[k]) for k in METHODS}
        order = sorted(METHODS,key=lambda k:arr[k].sum())
        best = ORDER[0] == order[0] and arr[order[0]].sum() < arr[order[1]].sum()
        assert r['order'] == order and best == r['best']
        bad = [[x,y] for x,y in combinations(ORDER,2) if arr[x].sum() >= arr[y].sum()]
        assert bad == r['misses']
        scores = {k:v[draw].sum(1) for k,v in arr.items()}
        hits = sum((scores[x] < scores[y]).astype(int) for x,y in combinations(ORDER,2))
        near(r['pairs'],[10-len(bad),*np.quantile(hits,[.025,.975])])
        state = ('negative' if not best or len(bad)>2 else 'success'
                 if np.quantile(hits,.025)>5 else 'inconclusive')
        assert r['decision'] == state
    assert report['decision'] == report['tests']['held']['decision']


def main(out,*args):
    report,data = validate(out,args)
    prompts(data,*args)
    rng = np.random.default_rng(5021)
    draws = np.column_stack([rng.choice(np.arange(i,j),(5000,j-i)) for i,j in ((0,32),(32,64),(64,128))])
    for phase in ('Lead','Gap'):
        full = data[phase+'Full'].astype('f8')
        stats = {name:events(data,phase+name,full) for name in ['Full',*METHODS]}
        if phase == 'Lead':
            assert stats['Full']['strict'].sum() == 78
        else:
            eq(data['GapLocal'][:,0],data['GapLocal'][:,1])
        rankings(report['placements'][phase],stats,draws)
    assert report['decision'] == report['placements']['Lead']['decision']
    work = report['work']
    assert work['readouts'] == work['prompts'] == 3072
    assert work['positions'] == 3072*4096 and work['logits'] == 3072*10000
    assert work['head_queries'] == 3072*4096*16
    sheet = load(args[2]/'verified.json')['replay']['validation']
    for k,c in work['per_query'].items():
        expected = sheet[k]
        assert c['local'] == 188.5 and c['exact'] == expected['exact_reads']
        assert c['summaries'] == expected['summaries'] and c['probes'] == expected['probes']
        near(c['reads'],sum(c[v] for v in ('local','exact','summaries','probes')))
    print('Independent placements, logits, decision identity, bootstrap and work checks passed.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
