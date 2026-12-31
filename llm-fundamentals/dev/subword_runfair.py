"""F455. Compare reservation, earlier merging and bounded-size pages in a growing bank."""
from pathlib import Path
import sys

import numpy as np
import torch

import padfold_probe as padded
import runfair_bench as bench
import runfair_probe as probe
import runfair_tree as tree
import runstream_tree as rt
import subword_runs as prior
import subword_timefold as reader
from subword_common import HERE, bind, digest, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00443-subword-runfair.json'
CODE = sorted(set(prior.CODE)|{'runfair_tree','runfair_bench','runfair_probe','subword_runfair',
                               'test_subword_runfair','audit455'})
PIN = '3132aff5e798c92ac00b101ac8552912581b1773319558b4cb6c6822b14c4539'
eq = np.testing.assert_array_equal
read = prior.panel.arrays
panel = prior.panel


def inputs(root):
    fixed,old,args = prior.inputs(root)
    src = root/'exp_00451/001_runs'
    assert digest(src/'verified.json')==PIN
    saved = load(src/'verified.json')
    assert saved==load(src/'scores.json') and saved['setup']==digest(src/'setup.json')
    assert saved['timing_sha']==digest(src/'timings.json')
    for k,h in saved['raw'].items():
        assert digest(src/(k+'.npz'))==h
    base = load(src/'setup.json')
    assert all(base[k]==v for k,v in old.items())
    cfg = bind(args[0][257],SPEC,CODE)
    cfg.update(f451=PIN,rule=old['rule'],frozen=old['frozen'])
    return src,fixed,cfg,old,args


def qualify(src,fixed,cfg,old,args):
    from test_subword_runfair import Controls
    c = Controls()
    c.test_select()
    c.test_schedules()
    c.test_reference()
    prior.qualify(fixed,old,args)
    assert old==load(src/'setup.json')
    cfg['pilot'] = old['pilot']
    _,_,_,models,packet,_ = args
    y = read(src/'paired.npz')['source'][0]
    counts = [int((y<n).sum()) for n in tree.STOPS]
    assert counts==[1211,1396]
    for bank in (0,1):
        text,q,ask = panel.frame(packet,96,bank)
        ref,old_cost = prior.artifacts(fixed,bank)
        gold = read(src/f'b{bank}-Log.npz')
        state = tree.make('Log')
        for stop in tree.STOPS:
            for j in range(state.n,stop):
                state.append(text[j],ref['key'][j])
            placement = bench.snapshot(state)
            rules = tree.quotas(state)
            assert rules[:,2].sum()==(62 if stop==21504 else 64)
            _,visits,_ = tree.search(state,ref['v'][:32],rules)
            for lo,hi,k in rules:
                assert (((visits>=lo)&(visits<hi)).sum(1)>=3*k).all()
        eq(gold['24576-order'],placement['order'],strict=True)
        eq(gold['24576-summary'],placement['summary'],strict=True)
        _,seen,final = state.search(ref['v'][:32])
        eq(gold['24576-visited'][:32],seen)
        for k,v in prior.price(models[0],text,q[:32],final,cfg['rule']).items():
            eq(v,gold[k][:32],strict=True)
        known = panel.known(packet,96,ask)
        targets = packet['active'][ask,256:]
        for rev in (False,True):
            ids = padded.order(rev)
            costs = reader.story(models[0],known[ids],targets[ids])['cost']
            eq(padded.canonical(costs,ids),old_cost['located'],strict=True)
        eq(text,state.text,strict=True)
        eq(state.key,ref['key'],strict=True)
    gates = dict(archive=1,portions=sum(counts),readers=2792,previous=64,schedule=2,
                 routed=4,limits=6,reserved=4,copies=280)
    cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in gates.items()})
    print('Restored F451 and checked eligibility, carries, quotas and forecast controls',flush=True)


def prepare(src,bank,lm,text,q,ids,rule,frames,snapshots,traces,save):
    choices = {}
    for name in tree.BASE:
        if name in ('Chunks','Log','Align'):
            old = read(src/f'b{bank}-{name}.npz')
            eq(old['ledger'],traces[name]['ledger'],strict=True)
            for n in range(1,65):
                eq(old[f'wave{n}'],traces[name][f'wave{n}'],strict=True)
        save(f'b{bank}-{name}',traces[name])
        for stop in tree.STOPS:
            head = f'b{bank}-{stop}-'
            current = snapshots[name][stop]
            if stop==rt.SIZE and name in ('Chunks','Log','Align'):
                for k in ('order','summary'):
                    eq(current[k],old[f'24576-{k}'],strict=True)
            save(head+name+'-index',current)
            arms = [name,tree.FAIR[name]] if name in tree.FAIR else [name]
            for arm in arms:
                route = frames[stop,arm]
                final = route['final'][ids]
                record = prior.price(lm,text[:stop],q[ids],final,rule)
                choices[stop,arm] = record
                for k,v in record.items():
                    route[k] = padded.canonical(v,ids)
                if stop==rt.SIZE and arm in ('Chunks','Log','Align'):
                    for k in ('visited','path'):
                        eq(route[k],old[f'24576-{k}'],strict=True)
                    for k in record:
                        eq(route[k],old[k],strict=True)
                save(head+arm,route)
    return choices


def score_one(rows,arm,y,stop,route,costs):
    k = arm+'-'
    hits = route['winner']==y
    eq(costs[k+'full'][hits],costs['located'][hits],strict=True)
    rows[arm] = (costs['recent']-costs[k+'mix']).mean(1)
    rows[k+'covered'] = (route['final']==y[:,None]).any(1)
    rows[k+'reached'] = (route['visited']==y[:,None]).any(1)
    rows[k+'won'] = hits
    rows[k+'accepted'] = route['accepted']
    rows[k+'slots'] = (route['visited']>=stop-4*rt.BLOCK).sum(1)


def measure(src,fixed,lm,data,bank,ids,rule,verify,save):
    ref,orig = prior.artifacts(fixed,bank)
    text,q,asked = panel.frame(data,96,bank)
    frames,snapshots,traces,series = bench.measure(text,ref['key'],ref['v'],ids,verify)
    choices = prepare(src,bank,lm,text,q,ids,rule,frames,snapshots,traces,save)
    # Freeze all placements and prices at both checkpoints before using any
    # target. The source offset only determines eligibility after routing.
    y = panel.labels(data['bank'][bank],asked)
    target = data['active'][asked,256:][ids]
    true = panel.known(data,96,asked)[ids]
    recent = reader.story(lm,q[ids],target)['cost']
    located = reader.story(lm,true,target)['cost']
    common = dict(recent=padded.canonical(recent,ids),located=padded.canonical(located,ids))
    gold = read(src/f'b{bank}-read.npz')
    for k,v in common.items():
        eq(v,orig[k],strict=True)
        eq(v,gold[k],strict=True)
    records,work = {},{}
    for stop in tree.STOPS:
        costs = common.copy()
        rows = dict(asked=asked,source=y,recent=costs['recent'].mean(1),located=costs['located'].mean(1))
        for arm in tree.ARMS:
            prediction = reader.predict(lm,text[:stop],q[ids],target,recent,
                                        choices[stop,arm],{})
            for kind,item in zip(('full','mix'),prediction,strict=True):
                label = arm+'-'+kind
                costs[label] = padded.canonical(item,ids)
                if stop==rt.SIZE and arm in ('Log','Chunks','Align'):
                    eq(costs[label],gold[label],strict=True)
            score_one(rows,arm,y,stop,frames[stop,arm],costs)
        if stop==rt.SIZE:
            static = read(src/f'b{bank}-Static.npz')
            static['visited'] = static['24576-visited']
            score_one(rows,'Static',y,stop,static,gold)
        save(f'b{bank}-{stop}-read',costs)
        records[stop],work[stop] = rows,probe.ledger(traces,stop)
        print('All predictions complete for bank',bank,'at',stop,flush=True)
    return records,work,series


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    src,fixed,cfg,old,args = inputs(root)
    _,_,_,models,data,_ = args
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode=='preflight':
        qualify(src,fixed,cfg,old,args)
        assert prior.frozen(models)==cfg['frozen']
        return write(setup,cfg)
    base = load(setup)
    assert base.pop('pilot')==load(src/'setup.json')['pilot']
    assert all(k['value']==0 for k in base.pop('observations')) and base==cfg
    verify = mode=='verify'
    ids = padded.order(verify)
    raw,banks,times,results = {},[],[],{}
    def save(tag,item):
        raw[tag] = store(out,tag,item,verify)[0]
    for b in (0,1):
        rows,work,timing = measure(src,fixed,models[0],data,b,ids,cfg['rule'],verify,save)
        banks.append(rows)
        times.append(timing)
        if b:
            assert work==expected
        else:
            expected = work
        assert prior.frozen(models)==cfg['frozen']
    for n in tree.STOPS:
        joint = probe.pair([x[n] for x in banks],np.flatnonzero(data['eligible']),n)
        save('paired'+str(n),joint)
        results[str(n)] = probe.summarize(joint,expected[n],n)
    path = out/'timings.json'
    if not verify:
        write(path,times)
    verdicts = {k:results['24576']['effects'][k]['verdict'] for k in probe.CANDIDATES}
    results.update(raw=raw,setup=digest(setup),timing_sha=digest(path),timing=probe.timing(load(path)),
                   decisions=verdicts)
    if verify:
        assert results==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),results)
    print('Full histories',verdicts,flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
