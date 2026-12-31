"""F537. Fit permission on earlier stories and replay it before paying for retrieval."""
from pathlib import Path
import sys

import numpy as np
import torch

import recsa_assignment_rules as assignment
import recsa_selective_data as data
import recsa_selective_gate as gate
import recsa_selective_stats as stats
import recsa_selective_time as timing
import recsa_stream_read as reader
import recsa_utility_model as utility
from recsa_utility import save
from subword_common import digest, fingerprint, load, observations, write

eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=2.e-11)


def weights(scorer, observed, reference, cosine):
    mean, scale, _, model, _ = scorer
    raw = utility.features(observed, reference, cosine)
    x = torch.from_numpy(np.clip((raw-mean)/scale,-8.,8.))
    return assignment.collapse(utility.predict(model,x))


def permission(a, tables, rules):
    # Explicit API excludes source IDs, answers, target prices and support condition.
    search, call, design = gate.all_routes(a['query'], a['records'], a['cosine'], tables, rules)
    eq(search['Before'][a['ix'][0]], search['Before'][a['ix'][1]])
    return {**design, **{'search-'+k:s for k,s in search.items()},
            **{'call-'+k:v for k,v in call.items()}}


def price_paths(a, models, single=None):
    lm, _, scorer = models
    w = weights(scorer, a['observed'], a['reference'], a['cosine'])
    close(w, a['old'])
    current = utility.issued(w, a['read'])
    close(current, a['prior_cost'])
    if single is None:
        other, ref = reader.visible(lm, a['records'], a['query'], 'Single')
    else:
        other, ref = single
    eq(other[:,:,:32], a['observed'][:,:,:32])
    eq(other[:,:,64:], a['observed'][:,:,64:])
    eq(ref[:,32:], a['reference'][:,32:])
    quick = weights(scorer, other, ref, a['cosine'])
    return {'exact-weight':w, 'approx-weight':quick, 'approx-obs':other, 'approx-ref':ref,
            'exact-cost':current, 'approx-cost':utility.issued(quick,a['read'])}


def fitting_data(a, models, tables):
    lm, _, scorer = models
    before = gate.prompt(a['query'],tables)
    after = gate.evidence(a['query'],before,a['records'],a['cosine'],tables)
    w = weights(scorer, a['observed'], a['reference'], a['cosine'])
    read = reader.read(lm,a['query'],a['target'],a['records'])
    eq(a['suffix'], read[:,0])
    eq(a['winner'], read[np.arange(len(read)), a['rank']+1])
    hit = a['truth'] > 0
    eq(a['located'][hit], read[np.flatnonzero(hit),a['truth'][hit]])
    gain = (a['suffix']-utility.issued(w,read)).sum(1)
    assert gain.min() < 0. < gain.max()
    return dict(before=before, after=after, read=read, w=w, gain=gain, hit=hit)


def sample(a, ix):
    return {k:v[ix] for k,v in a.items() if k not in ('ix','group')}


def qualify(cfg, p, source, address, wave, models, tables, panels):
    from test_recsa_selective import checks
    checks()
    lm, writer, scorer = models
    pilot = {}
    for k, packet in panels.items():
        ix = np.r_[packet['ix'][0,:32], packet['ix'][1,:32]]
        a = sample(packet,ix)
        obs, ref = reader.visible(lm,a['records'],a['query'])
        eq(obs, a['observed'])
        eq(ref, a['reference'])
        joined = fitting_data(a,models,tables) if k == 455 else None
        if k != 455:
            prices = price_paths(a,models)
            eq(reader.read(lm,a['query'],a['target'],a['records']),a['read'])
            if k == 531:
                eq(prices['approx-obs'], a['single_observed'])
                eq(prices['approx-ref'], a['single_reference'])
        front = gate.prompt(a['query'],tables)
        eq(front[:32],front[32:])
        left = gate.evidence(a['query'],front,a['records'],a['cosine'],tables)
        right = gate.evidence(a['query'],front,a['records'][:,::-1],a['cosine'][:,::-1],tables)
        eq(left,right)
        a['target'] = (a['target']+1)%10000
        a['observed'] = np.full_like(obs,np.nan)
        a['present'] = ~a['present']
        eq(front,gate.prompt(a['query'],tables))
        eq(left,gate.evidence(a['query'],front,a['records'],a['cosine'],tables))
        pilot[str(k)] = dict(opportunity=float((packet['suffix']-packet['located']).mean()),
                             input=fingerprint(left), rows=len(ix))
        if k == 455:
            pilot['455']['positive'] = int((joined['gain'] > 0).sum())
    # Deliberately skip half the queries, then half of the returned pairs.
    full = data.joined(data.rolling(p,source,address,wave,True),1920)
    index, = timing.indices(p,source,writer,True)
    mask = np.arange(128)%2 == 0
    q, y = full['query'][:128], full['target'][:128]

    def choose(rows, records, cos):
        eq(rows,np.arange(0,128,2))
        eq(records, full['records'][rows])
        eq(cos, full['cosine'][rows])
        return rows%4 == 0

    take, w, chosen = timing.select(models,index,q,mask,choose,False)
    eq(take,np.arange(0,128,4))
    close(w, full['old'][take])
    z = timing.forecast(lm,q,y,take,w,chosen)
    close(z[take],full['prior_cost'][take])
    bypass = np.ones(128,bool)
    bypass[take] = False
    eq(z[bypass],full['suffix'][:128][bypass])
    assert timing.charges(128,64,32,False)['actual'] == 127*128+985*32
    cfg['pilot'] = pilot
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,12),stories=(0,6388),
        leakage=(0,3), fit=(0,64), replay=(0,128), compact=(0,32), arithmetic=(0,6), paired=(0,4)))
    print('Qualified training and test forecasts, paired eligibility, sparse work and missing costs.')


def study(out, p, source, address, wave, models, tables, panels, verify):
    raw = {}
    fit = panels[455]
    examples = fitting_data(fit,models,tables)
    rules = gate.train(examples['before'],examples['after'],fit['cosine'],examples['gain'],examples['hit'])
    params = {name+'-'+k:v for name,rule in rules.items() for k,v in rule.items()}
    raw['fit'] = save(out/'fit.npz',{**params,**examples},verify)
    print('Fitted only on 1,396 paired Catch stories. All thresholds frozen.',flush=True)
    full = data.joined(data.rolling(p,source,address,wave,True),1920)
    held = {531:panels[531],478:panels[478], 'full':full}
    choices = {}
    for n, a in held.items():
        decisions = choices[n] = permission(a,tables,rules)
        name = str(n)+'-choices'
        raw[name] = save(out/(name+'.npz'), decisions, verify)
    # No forecast or visible price enters a routing head.
    report = {}
    for n,a in held.items():
        fast = None if n == 478 else (a['single_observed'], a['single_reference'])
        prices = price_paths(a,models,fast)
        name = str(n)+'-read'
        raw[name] = save(out/(name+'.npz'),prices,verify)
        choices[n].update(prices)
        if n != 'full':
            report[str(n)] = stats.evaluate(a,choices[n])
    path = out/'timings.json'
    if not verify:
        write(path,timing.benchmark(p,source,full,models,tables,rules,choices['full']))
    timed = timing.analyze(load(path))
    primary = report['531']
    outcome = stats.decisions(primary['arms'],primary['effects'],timed['After']['ratio'])
    return dict(raw=raw, panels=report, timing=timed, time_sha=digest(path), **outcome)


@torch.no_grad()
def main(mode, out, root):
    cfg,*args = data.setup(root)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    if mode == 'preflight':
        qualify(cfg,*args)
        write(path,cfg)
        return
    old = load(path)
    assert all(old[k] == v for k,v in cfg.items()) and not any(z['value'] for z in old['observations'])
    result = study(out,*args,mode == 'verify')
    result['setup'] = digest(path)
    assert cfg['frozen'] == data.io.frozen(args[4])
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'),result)
    print('F537 quality, protection, time', result['quality'],result['protect'],result['speed'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1], *map(Path,sys.argv[2:]))
