"""F443. Confirm a one-key hierarchy on F376 stories and extend the available past."""
from pathlib import Path
import sys

import numpy as np
import torch

import indexbatch_tree
import repfold_panel as panel
import repfold_probe as probe
import subword_timefold as prior
from subword_common import HERE, bind, digest, load, observations, write
from subword_countwords import store

PIN = 'e165133fe7da6caf8872aa1de537b5535065c740c63c613269e9150fb244203f'
CODE = sorted(set(prior.CODE) | {'repfold_panel','repfold_probe','subword_repfold',
                                'test_subword_repfold','audit443'})
clock,story,encode = prior.clock,prior.story,prior.encode
eq = np.testing.assert_array_equal
ARMS = probe.ARMS


def inputs(root):
    paths,base,models = prior.previous.inputs(root)
    setup = bind(paths[257],panel.SPEC,CODE)
    p = root/'exp_00439/001_timefold'
    assert digest(p/'verified.json')==PIN
    result = load(p/'verified.json')
    assert result == load(p/'scores.json') and digest(p/'setup.json')==result['setup']
    cfg = load(p/'setup.json')
    assert cfg['f432']==prior.PIN
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert cfg['frozen']==base['frozen'] and cfg['rule']==base['rule']
    archive = load(paths[376]/'verified.json')
    for name in ('trace','references','bank'):
        assert digest(paths[376]/(name+'.npz'))==archive['raw'][name]
    setup.update(f439=PIN,archive=base['archive'],rule=base['rule'],frozen=base['frozen'])
    assert '4090' in setup['device']
    packet,pilot = panel.prepare(paths)
    with np.load(paths[376]/'bank.npz') as z:
        for k in ('bank','query'):
            eq(packet[k],z[k])
    return paths,setup,models,packet,pilot


def transfer(p,models,packet):
    lm,model = models
    old = p[376]
    x = packet['active'][:256]
    q = x[:,160:256]
    target = x[:,256:]
    summary = {}
    with np.load(old/'trace.npz') as z:
        asks = packet['query'][0,:256]
        for k,words in [('keys',x[:,:64]),('q',packet['active'][asks,160:256])]:
            ref = z[k][:256]
            current = encode(model,words)
            dot = (prior.index.unit(ref)*prior.index.unit(current)).sum(1)
            summary[k] = dict(minimum=float(dot.min()), changed=int((current!=ref).any(1).sum()))
            assert dot.min()>=.9999, summary
    with np.load(old/'references.npz') as z:
        for k,context in [('suffix',q),('located',np.column_stack((x[:,:64],q)))]:
            old_score = z[k][:256]
            new = story(lm,context,target)['cost']
            d = new-old_score
            summary[k] = dict(mae=float(np.abs(d).mean()),mean=float(d.mean()),peak=float(np.abs(d).max()))
            assert np.abs(d).mean()<=.01 and abs(d.mean())<=.005,summary
    print('Device comparison',summary,flush=True)
    return summary


def structures(model,x):
    key = encode(model,x[:,64:])
    prior_key = encode(model,x[:,:64])
    summed = prior.index.combine(key,prior_key)
    base = indexbatch_tree.build(key,'cuda',5)
    rebuilt = indexbatch_tree.build(summed,'cuda',5)
    return dict(Wide=(base,key,None),Fold=(base,summed,None),Regroup=(rebuilt,summed,None)),prior_key


def costs(x,trees):
    sizes = [prior.index.footprint(x,*tree) for tree in trees.values()]
    f=sizes[0]
    assert all(k==f for k in sizes)
    assert f['total']==16875008 and f['positions']==1302 and f['comparisons']==1214
    return f


def pilot(lm,early):
    results = {}
    active = early['active']
    for g in panel.GAPS:
        keep = np.flatnonzero(early['eligible']) if g==96 else np.arange(256)
        inp = panel.known(early,g,keep)
        target = active[keep,256:]
        q = active[keep,160:256]
        eq(inp[:,128:],q)
        wrong = np.column_stack((np.roll(inp[:,:128],1,axis=0),q))
        true = story(lm,inp,target)['cost']
        negative = story(lm,wrong,target)['cost']
        recent = story(lm,q,target)['cost']
        results[str(g)] = dict(count=len(q),true=float(true.mean()),wrong=float(negative.mean()),
                               recent=float(recent.mean()))
        assert min(negative.mean(),recent.mean())-true.mean()>=.02,results
        prior.previous.fixed.future_check(lm,inp,target,true)
    print('Pilot',results,flush=True)
    return results


def qualify(paths,cfg,models,packet,early):
    import test_subword_timefold
    import test_subword_repfold
    c = test_subword_timefold.Controls()
    c.test_sum()
    c.test_magnitude()
    c.test_shift()
    test_subword_repfold.Controls().test_hidden()
    test_subword_repfold.Controls().test_verdict()
    cfg['transfer'] = transfer(paths,models,packet)
    cfg['pilot'] = pilot(models[0],early)
    x,q,_ = panel.frame(packet,96,0)
    trees,_ = structures(models[1],x)
    prior.exhaustive(trees['Wide'][1],trees)
    costs(x,trees)
    v = encode(models[1],q[:32])
    for name,(layout,key,_) in trees.items():
        path,ids,final = prior.index.search(layout,key,v,name)
        assert path.shape==(32,1022) and ids.shape==(32,192)
        for query,seen,ranks in zip(prior.index.unit(v),ids,final,strict=True):
            candidates = np.sort(seen)
            vectors = key[candidates]
            if name=='Wide':
                vectors = prior.index.unit(vectors)
            eq(ranks,candidates[np.argsort(-(vectors*query).sum(1),kind='stable')[:2]])
    counts = dict(sources=2,contexts=18152,long=1396,pilot=598,scores=512,keys=512,broken=3,
                  exhaustive=32,causal=96,budgets=3,verdicts=6)
    cfg['observations'] = observations(panel.SPEC,{k:(0,n) for k,n in counts.items()})


def measure(data,gap,b,models,rule,save):
    tag = f'g{gap}-b{b}'
    lm,model = models
    x,q,asks = panel.frame(data,gap,b)
    v = encode(model,q)
    trees,previous = structures(model,x)
    budget = costs(x,trees)
    a = trees['Wide']
    merged = trees['Regroup']
    packet = dict(anchor=a[1],prior=previous,v=v,layout=a[0][0],summary=a[0][1],
                  key=merged[1],second=merged[0][0],centers=merged[0][1])
    choices = {}
    for name in ARMS:
        choice,ids,sha = prior.choose(lm,x,q,trees[name],name,v,rule,{})
        choices[name] = choice
        packet[name+'-path'] = np.array(sha)
        packet[name+'-visited'] = ids
        packet.update({name+'-'+k:value for k,value in choice.items()})
    eq(packet['Wide-visited'],packet['Fold-visited'])
    save(tag+'-route',packet)
    # Reveal answers and support labels only after all routes are stored.
    target = data['active'][asks,256:]
    source = panel.labels(data['bank'][b],asks)
    known = panel.known(data,gap,asks)
    recent = story(lm,q,target)['cost']
    located = story(lm,known,target)['cost']
    text = dict(recent=recent,located=located)
    stats = dict(asked=asks,source=source,recent=recent.mean(1),located=located.mean(1))
    for name,choice in choices.items():
        full,mix = prior.predict(lm,x,q,target,recent,choice,{})
        k = name+'-'
        text[k+'full'],text[k+'mix'] = full,mix
        win = choice['winner']==source
        eq(full[win],located[win])
        stats[name]=(recent-mix).mean(1)
        stats[k+'won']=win
        stats[k+'accepted']=choice['accepted']
        stats[k+'reached']=(packet[k+'visited']==source[:,None]).any(1)
        stats[k+'covered']=(choice['final']==source[:,None]).any(1)
    save(tag+'-read',text)
    print('Completed',tag,'cases',len(q),flush=True)
    return stats,budget


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    paths,cfg,models,packet,early = inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode=='preflight':
        qualify(paths,cfg,models,packet,early)
        assert prior.previous.fixed.language.old.frozen(models)==cfg['frozen']
        return write(setup,cfg)
    original = load(setup)
    assert original.pop('pilot') and original.pop('transfer')
    assert all(k['value']==0 for k in original.pop('observations')) and cfg==original
    verify = mode=='verify'
    raw,all_rows = {},{}
    def save(k,item):
        raw[k] = store(out,k,item,verify)[0]
    save('sources',packet)
    for g in panel.GAPS:
        rows = []
        for b in range(2):
            stats,cost = measure(packet,g,b,models,cfg['rule'],save)
            rows.append(stats)
        expected = np.flatnonzero(packet['eligible']) if g==96 else np.arange(panel.N)
        table = all_rows[g] = probe.align(rows,expected)
        save('table'+str(g),table)
        assert prior.previous.fixed.language.old.frozen(models)==cfg['frozen']
    results = probe.summarize(all_rows,packet['eligible'])
    results.update(setup=digest(setup),raw=raw,cost=cost)
    if verify:
        assert results==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),results)
    print('Replication and interruption',results['decision'],results['secondary'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
