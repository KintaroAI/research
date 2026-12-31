"""F467. Spend a fixed number of summary comparisons earlier or later."""
from pathlib import Path
import sys

import numpy as np
import torch

import subword_pageclose as prior
import depthbudget_index as index
import depthbudget_probe as probe
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00455-subword-depthbudget.json'
PIN = '24d17a8ea1bc3333a4407f7eb4b3c57127f686c06664b44bc7ff988270c0277d'
CODE = sorted(set(prior.CODE)|{'depthbudget_index','depthbudget_probe','subword_depthbudget',
                                'test_subword_depthbudget','audit467'})
eq = np.testing.assert_array_equal
read = prior.read


def inputs(root):
    older,short,fixed,args = prior.inputs(root)
    src = root/'exp_00460/001_pageclose'
    assert digest(src/'verified.json')==PIN
    result = load(src/'verified.json')
    assert result==load(src/'scores.json') and result['setup']==digest(src/'setup.json')
    cfg = load(src/'setup.json')
    assert all(cfg[k]==v for k,v in older.items())
    assert result['timing_sha']==digest(src/'timings.json')
    for k,h in result['raw'].items():
        assert digest(src/(k+'.npz'))==h
    assert cfg['sources']==digest(src/'endings.npz')
    base = bind(args[0][257],SPEC,CODE)
    base.update(f460=PIN,f455=prior.PIN,rule=cfg['rule'],frozen=cfg['frozen'])
    paths = dict(F460=src,F455=short)
    panels = dict(F460=read(src/'endings.npz'),F455=args[4])
    return base,paths,panels,fixed,args[3]


def restore(values,ids,n):
    # Full batches even for the last group. Remove copies and undo reversal.
    assert len(values)==len(ids)==((n+511)//512)*512
    data = values[np.argsort(ids[:n])]
    eq(values,data[ids],strict=True)
    return data


def filename(panel,wave):
    return str(wave if panel=='F460' else wave*index.BLOCK)


def bank(src,fixed,panel,data,b):
    if panel=='F460':
        x,q,ask = prior.panel.frame(data,b)
        keys = read(src/f'b{b}-keys.npz')
    else:
        x,q,ask = prior.prior.panel.frame(data,96,b)
        keys,_ = prior.pricing.artifacts(fixed,b)
    assert len(q)==probe.SIZES[panel][1]
    return x,q,ask,keys['key'],keys['v']


def release(data,panel,ask,b):
    if panel=='F460':
        labels = data['selected'][ask]
        known = prior.panel.context(data['obs'][ask])
        target = data['obs'][ask,320:]
    else:
        labels = ask
        known = prior.prior.panel.known(data,96,ask)
        target = data['active'][ask,256:]
    y = prior.prior.panel.labels(data['bank'][b],labels)
    return known,target,y


def anchor(src,panel,b,wave):
    head = f'b{b}-'+filename(panel,wave)+'-'+probe.ANCHORS[panel]
    record = read(src/(head+'.npz'))
    if panel=='F455':
        record.update(read(src/(head+'-index.npz')))
    return record


def same_reference(src,panel,b,wave,cost):
    gold = read(src/(f'b{b}-'+filename(panel,wave)+'-read.npz'))
    if panel=='F460':
        gold.update(read(src/f'b{b}-references.npz'))
    for k in ('recent','located','Even-full','Even-mix'):
        eq(cost[k],gold[k.replace('Even',probe.ANCHORS[panel])],strict=True)


def routes(x,q,key,v,ids,wave,arm,reference,lm,rule):
    tree = index.layers(wave,reference['summary'])
    order = reference['order']
    path,visits,final = index.search(wave,arm,tree,order,key,v[ids])
    trace = restore(path,ids,len(q))
    record = dict(path=np.array(fingerprint(trace)),visited=restore(visits,ids,len(q)))
    choices = prior.pricing.price(lm,x[:order.size],q[ids],final,rule)
    record.update({k:restore(a,ids,len(q)) for k,a in choices.items()})
    if arm=='Even':
        for k,a in record.items():
            eq(a,reference[k],strict=True)
    return record,choices,trace


def run_bank(src,fixed,panel,data,b,models,rule,mode,save):
    lm = models[0]
    x,q,ask,key,v = bank(src,fixed,panel,data,b)
    ids = prior.panel.order(len(q),mode=='verify')
    arms = ('Even',) if mode=='preflight' else index.ARMS
    records,choices,traces,times,order = {},{},{},{},{}
    tag = panel+f'-b{b}-'
    for wave in index.STOPS:
        ref = anchor(src,panel,b,wave)
        order[wave] = ref['order']
        assert order[wave].size==wave*index.BLOCK
        eq(np.sort(order[wave].ravel()),np.arange(order[wave].size))
        if mode=='run':
            tree = index.layers(wave,ref['summary'])
            times[str(wave)] = index.timings(wave,tree,ref['order'],key,v)
        for arm in arms:
            r,c,t = routes(x,q,key,v,ids,wave,arm,ref,lm,rule)
            records[wave,arm],choices[wave,arm],traces[wave,arm] = r,c,t
            save(tag+str(wave)+'-'+arm,r)
    # Only release addresses, reference contexts and answers after all
    # choices at both stops have been made without them.
    known,target,y = release(data,panel,ask,b)
    eq(known[:,128:],q)
    eq(x[y[y>=0]],known[y>=0,:128])
    assert set(map(bytes,known[y<0,64:128])).isdisjoint(map(bytes,x[:,64:128]))
    recent = prior.reader.story(lm,q[ids],target[ids])['cost']
    located = prior.reader.story(lm,known[ids],target[ids])['cost']
    common = dict(recent=restore(recent,ids,len(q)),located=restore(located,ids,len(q)))
    steps = {}
    for wave in index.STOPS:
        n = wave*index.BLOCK
        rows = dict(asked=ask,source=y,recent=common['recent'].mean(1),located=common['located'].mean(1))
        if mode!='preflight':
            rows['rank'],rows['checks'] = index.exact(wave,key,v,y)
        cost = common.copy()
        for arm in arms:
            choice = choices[wave,arm]
            r = records[wave,arm]
            pred = prior.reader.predict(lm,x[:n],q[ids],target[ids],recent,choice,{})
            for kind,a in zip(('full','mix'),pred,strict=True):
                cost[arm+'-'+kind] = restore(a,ids,len(q))
            prior.prior.score_one(rows,arm,y,n,r,cost)
            rows[arm+'-lost'] = index.lost(wave,arm,order[wave],traces[wave,arm],r['visited'],y)
        same_reference(src,panel,b,wave,cost)
        save(tag+str(wave)+'-read',cost)
        steps[wave] = rows
        print(panel,b,wave,'reproduced every Even forecast',flush=True)
    return steps,times


def reference(src,panel,wave):
    result = read(src/('paired'+filename(panel,wave)+'.npz'))
    n = probe.SIZES[panel][index.STOPS.index(wave)]
    y = result['source']
    assert y.shape==(2,n) and (y[0]>=0).all() and (y[1]==-1).all()
    assert (y[0]>=(wave-4)*384).sum()>=60 and (y[0]<wave*384).all()
    return result


def check_pair(rows,truth,panel,wave):
    # Use the original chronological filter on the entire pair, independent
    # of either ranking. Recover every monitored outcome on the Even path.
    src = np.concatenate([r['source'] for r in rows])
    ask = np.concatenate([r['asked'] for r in rows])
    use = (src>=0)&(src<wave*index.BLOCK)
    for side,mask in enumerate((use,(src<0)&np.isin(ask,ask[use]))):
        ix = np.flatnonzero(mask)
        ix = ix[np.argsort(ask[ix])]
        for k in rows[0]:
            if k=='Even-lost':
                continue
            label = k.replace('Even',probe.ANCHORS[panel])
            eq(np.concatenate([r[k] for r in rows])[ix],truth[label][side],strict=True)


def qualify(out,base,paths,panels,fixed,models):
    from test_subword_depthbudget import Controls
    test = Controls()
    test.test_random()
    test.test_ties()
    test.test_synthetic()
    test.test_verdict()
    test.test_schedules()
    test.test_padding()
    prior.panel.validate(panels['F460'])
    pilot = prior.pilot(models[0],panels['F460']['pilot'])
    assert pilot==load(paths['F460']/'setup.json')['pilot']
    total = 0
    for p in probe.PANELS:
        src = paths[p]
        rows = [run_bank(src,fixed,p,panels[p],b,models,base['rule'],'preflight',
                         lambda *a:None)[0] for b in (0,1)]
        for wave in index.STOPS:
            truth = reference(src,p,wave)
            check_pair([r[wave] for r in rows],truth,p,wave)
            total += truth['source'].shape[1]
    gates = dict(archive=2,identities=4,histories=total,latest=4,pilot=96,restore=8,
                 schedules=6,rank=2,synthetic=4,repeat=2,limits=6)
    base.update(pilot=pilot,observations=observations(SPEC,{k:(0,n) for k,n in gates.items()}))
    assert prior.pricing.frozen(models)==base['frozen']
    return write(out/'setup.json',base)


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    base,paths,panels,fixed,models = inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return qualify(out,base,paths,panels,fixed,models)
    setup = out/'setup.json'
    cfg = load(setup)
    assert cfg.pop('pilot')==load(paths['F460']/'setup.json')['pilot']
    assert all(r['value']==0 for r in cfg.pop('observations')) and cfg==base
    verify = mode=='verify'
    result,raw,timing = {},{},{}
    def save(tag,items):
        raw[tag] = store(out,tag,items,verify)[0]
    for p in probe.PANELS:
        banks = []
        timing[p],result[p] = [],{}
        for b in (0,1):
            rows,clock = run_bank(paths[p],fixed,p,panels[p],b,models,base['rule'],mode,save)
            banks.append(rows)
            timing[p].append(clock)
            assert prior.pricing.frozen(models)==base['frozen']
        for wave in index.STOPS:
            truth = reference(paths[p],p,wave)
            joint = probe.pair([r[wave] for r in banks],wave,truth,probe.ANCHORS[p])
            save(p+'-paired'+str(wave),joint)
            padded = 2*len(prior.panel.order(len(banks[0][wave]['asked']),False))
            result[p][str(wave)] = probe.assess(p,wave,joint,padded)
    path = out/'timings.json'
    if not verify:
        write(path,timing)
    result.update(raw=raw,setup=digest(setup),timing_sha=digest(path),
                  timing=probe.timing(load(path)),decisions=probe.decisions(result))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('Paired decisions',result['decisions'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
