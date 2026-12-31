"""F460. Bounded closing levels on the withheld endings of different open stories."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

import padfold_probe as original
import pageclose_index as index
import pageclose_panel as panel
import pageclose_probe as probe
import subword_runfair as prior
import subword_runs as pricing
import subword_timefold as reader
from subword_common import HERE, bind, digest, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00448-subword-pageclose.json'
CODE = sorted(set(prior.CODE)|{'pageclose_index','pageclose_panel','pageclose_probe',
                                'subword_pageclose','test_subword_pageclose','audit460'})
PIN = 'b773af60e5205df2da6fe299131c052b425a7023758c41d9136a4f8a91468805'
eq = np.testing.assert_array_equal
read = prior.read


def anchor(raw,endings):
    # Second stopped attempt reached aggregation with all routes, prices
    # and forecasts sealed. Reproduce every one before computing metrics.
    files = {**raw,'endings':endings}
    assert len(files)==49
    manifest = ''.join(f'{h}  {k}.npz\n' for k,h in sorted(files.items()))
    assert hashlib.sha256(manifest.encode()).hexdigest()==(
        '9d9b6a93cab9411d57d8a3e8b252ad4493f77f6f726b39a48ce6d5a03b01ecf4')
    print('Matched all 49 files from before the scoring repair',flush=True)


def inputs(root):
    earlier,fixed,cfg,_,args = prior.inputs(root)
    source = root/'exp_00455/001_runfair'
    assert digest(source/'verified.json')==PIN
    result = load(source/'verified.json')
    assert result==load(source/'scores.json') and result['setup']==digest(source/'setup.json')
    assert result['timing_sha']==digest(source/'timings.json')
    for k,h in result['raw'].items():
        assert digest(source/(k+'.npz'))==h
    assert all(load(source/'setup.json')[k]==v for k,v in cfg.items())
    base = bind(args[0][257],SPEC,CODE)
    work = load(earlier/'verified.json')['cost']['Log']['reset']
    base.update(f455=PIN,reset=work,rule=cfg['rule'],frozen=cfg['frozen'])
    return base,source,fixed,args


def prior_check(source,fixed,models,data,rule):
    lm = models[0]
    ids = original.order(False)
    for b in (0,1):
        text,q,asked = prior.panel.frame(data,96,b)
        features,_ = pricing.artifacts(fixed,b)
        target = data['active'][asked,256:]
        recent = reader.story(lm,q[ids],target[ids])['cost']
        # Cap must independently restore both F455 Catch trees. Half
        # must match the complete F455 Pages tree.
        for name,old,stops in [('Cap','Catch',(56,64)),('Half','Pages',(64,))]:
            device = index.make(name)
            for wave in range(1,65):
                index.update(device,text,features['key'],wave)
                if wave not in stops:
                    continue
                n = device.n
                label = f'b{b}-{n}-'
                truth = read(source/(label+old+'.npz'))
                layout = read(source/(label+old+'-index.npz'))
                saved = read(source/(label+'read.npz'))
                built = index.previous.snapshot(device)
                for k in ('order','summary'):
                    eq(built[k],layout[k],strict=True)
                _,visits,final = device.search(features['v'][ids])
                eq(original.canonical(visits,ids),truth['visited'],strict=True)
                option = pricing.price(lm,text[:n],q[ids],final,rule)
                for k,v in option.items():
                    eq(original.canonical(v,ids),truth[k],strict=True)
                values = reader.predict(lm,text[:n],q[ids],target[ids],recent,option,{})
                for k,a in zip(('full','mix'),values,strict=True):
                    eq(original.canonical(a,ids),saved[old+'-'+k],strict=True)
        print('Old stream reproduced by capped builds',b,flush=True)


def pilot(lm,obs):
    target = obs[:,320:]
    known = panel.context(obs)
    q = obs[:,224:320]
    rotated = np.column_stack((np.roll(obs[:,:128],1,axis=0),q))
    costs = {k:reader.story(lm,v,target)['cost']
             for k,v in [('known',known),('recent',q),('rotated',rotated)]}
    for start in range(0,len(obs),32):
        batch = slice(start,start+32)
        reader.previous.fixed.future_check(lm,known[batch],target[batch],costs["known"][batch])
    changed = obs.copy()
    changed[:,128:224] = 4
    changed[:,320:] = 5
    eq(panel.context(changed),known)
    report = {k:float(x.mean()) for k,x in costs.items()}
    print('Separate ending pilot',report,flush=True)
    assert min(report['recent'],report['rotated'])-report['known']>=.02
    return report


def qualify(out,cfg,source,fixed,args):
    from test_subword_pageclose import Controls
    test = Controls()
    test.test_prefix()
    test.test_views()
    test.test_scoring()
    test.test_local()
    test.test_copies()
    paths,_,_,models,previous,_ = args
    data,stats = panel.prepare(paths)
    cfg['pilot'] = pilot(models[0],data['pilot'])
    prior_check(source,fixed,models,previous,cfg['rule'])
    counts = dict(archive=1,documents=27008,endings=stats['count'],whole=stats['wholly'],
                  coverage=4,pilot=96,original=2,causal=96,index=4,repeat=2,limits=8)
    cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    cfg.update(sources=store(out,'endings',data,False)[0],screen=stats)
    assert pricing.frozen(models)==cfg['frozen']
    return write(out/'setup.json',cfg)


def key_packet(model,text,q,ids):
    a,b = reader.encode(model,text[:,:64]),reader.encode(model,text[:,64:])
    v = reader.encode(model,q[ids])
    return dict(earlier=a,anchor=b,key=reader.index.combine(b,a),v=panel.restore(v,ids,len(q)))


def score(data,models,bank,rule,verify,save):
    lm,model = models
    text,q,ask = panel.frame(data,bank)
    ids = panel.order(len(ask),verify)
    tag = f'b{bank}-'
    features = key_packet(model,text,q,ids)
    save(tag+'keys',features)
    frames,ledgers,times = index.measure(text,features['key'],features['v'],ids,verify)
    save(tag+'work',ledgers)
    choices = {}
    for (k,name),record in frames.items():
        n = k*panel.BLOCK
        assert record['visited'].max()<n
        select = pricing.price(lm,text[:n],q[ids],record['final'][ids],rule)
        choices[k,name] = select
        record.update({label:panel.restore(arr,ids,len(q)) for label,arr in select.items()})
        save(tag+str(k)+'-'+name,record)
    # Only now release source positions and targets. Archived choices are fixed.
    history = data['obs'][ask]
    y = prior.panel.labels(data['bank'][bank],data['selected'][ask])
    target = history[ids,320:]
    known = panel.context(history)
    recent = reader.story(lm,q[ids],target)['cost']
    located = reader.story(lm,known[ids],target)['cost']
    common = dict(recent=panel.restore(recent,ids,len(q)),located=panel.restore(located,ids,len(q)))
    save(tag+'references',common)
    steps = {}
    for k in panel.STOPS:
        rows = steps[k] = dict(asked=ask,source=y,recent=common['recent'].mean(1),
                              located=common['located'].mean(1))
        reads = {}
        for name in index.ARMS if k==64 else panel.ARMS:
            r = frames[k,name]
            pred = reader.predict(lm,text[:k*panel.BLOCK],q[ids],target,recent,choices[k,name],{})
            label = name+'-'
            for field,z in zip(('full','mix'),pred,strict=True):
                reads[label+field] = panel.restore(z,ids,len(q))
            probe.note(rows,name,r,reads,common,k)
        for a,b in index.same(k):
            for key,value in frames[k,a].items():
                eq(value,frames[k,b][key],strict=True)
            for field in ('-full','-mix'):
                eq(reads[a+field],reads[b+field],strict=True)
        save(tag+str(k)+'-read',reads)
        print('Predictions sealed',bank,k,flush=True)
    return steps,ledgers,times


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    cfg,source,fixed,args = inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode=='preflight':
        return qualify(out,cfg,source,fixed,args)
    saved = load(setup)
    assert saved.pop('sources')==digest(out/'endings.npz')
    assert saved.pop('pilot') and saved.pop('screen')
    assert all(k['value']==0 for k in saved.pop('observations')) and saved==cfg
    verify = mode=='verify'
    data = read(out/'endings.npz')
    panel.validate(data)
    if verify:
        rebuilt,detail = panel.prepare(args[0])
        store(out,'endings',rebuilt,True)
        assert detail==load(setup)['screen']
    models = args[3]
    raw,banks,timing = {},[],[]
    def save(tag,record):
        raw[tag] = store(out,tag,record,verify)[0]
    for b in (0,1):
        rows,ledgers,times = score(data,models,b,cfg['rule'],verify,save)
        current = probe.usage(ledgers,cfg['reset'])
        if b==0:
            work = current
        else:
            assert work==current
        assert pricing.frozen(models)==cfg['frozen']
        banks.append(rows)
        timing.append(times)
    anchor(raw,digest(out/'endings.npz'))
    results = {}
    for k in panel.STOPS:
        table = probe.pair([r[k] for r in banks],data,k)
        save('paired'+str(k),table)
        results[str(k)] = probe.boundary(table,k,work)
    path = out/'timings.json'
    if not verify:
        write(path,timing)
    results.update(work=work,raw=raw,setup=digest(setup),timing_sha=digest(path),
                   timing=probe.timings(load(path)),local=results['56']['local']['verdict'],
                   transfer=results['64']['transfer']['verdict'])
    if verify:
        assert results==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),results)
    print('Half-page and final decisions',results['local'],results['transfer'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
