"""F447. Restore full batches for every step of the F443 long-gap reader."""
from pathlib import Path
import sys

import numpy as np
import torch

import padfold_probe as probe
import subword_repfold as prior
import subword_timeread as reader
import timefold_index as index
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00435-subword-padfold.json'
CODE = sorted(set(prior.CODE) | {'padfold_probe','subword_padfold','test_subword_padfold','audit447'})
PIN = '51e2b6d26c9ba622b23e1c6b0ed707cc4603d3acf3d14a0fb53dec935e157702'
eq = np.testing.assert_array_equal
panel = prior.panel


def inputs(root):
    p,base,models,packet,early = prior.inputs(root)
    src = root/'exp_00443/001_repfold'
    assert digest(src/'verified.json')==PIN
    x = load(src/'verified.json')
    assert x==load(src/'scores.json') and digest(src/'setup.json')==x['setup']
    for k,h in x['raw'].items():
        assert digest(src/(k+'.npz'))==h
    old = load(src/'setup.json')
    assert all(old[k]==v for k,v in base.items())
    with np.load(src/'sources.npz') as z:
        for k,v in packet.items():
            eq(v,z[k],strict=True)
    cfg = bind(p[257],SPEC,CODE)
    cfg.update(f443=PIN,rule=base['rule'],frozen=base['frozen'])
    return p,src,cfg,models,packet,early


def earlier(src,packet,b):
    takes = packet['eligible'][packet['query'][b]]
    with np.load(src/f'g0-b{b}-read.npz') as a, np.load(src/f'g32-b{b}-read.npz') as c:
        eq(a['recent'],c['recent'])
        return a['recent'][takes]


def qualify(paths,src,cfg,models,packet,early):
    from test_subword_padfold import Controls
    from test_subword_repfold import Controls as Margins
    c = Controls()
    c.test_restore()
    c.test_collect()
    c.test_pair()
    Margins().test_verdict()
    old = load(src/'setup.json')
    cfg['transfer'] = prior.transfer(paths,models,packet)
    cfg['pilot'] = prior.pilot(models[0],early)
    assert cfg['transfer']==old['transfer'] and cfg['pilot']==old['pilot']
    mismatch = set()
    for bank in (0,1):
        x,q,asked = panel.frame(packet,96,bank)
        assert len(asked)==probe.N
        address = panel.labels(packet['bank'][bank],asked)
        have = address>=0
        assert have.sum()==[700,696][bank]
        visible = panel.known(packet,96,asked)
        eq(x[address[have]],visible[have,:128])
        eq(q,visible[:,128:])
        reference = earlier(src,packet,bank)
        targets = packet['active'][asked,256:]
        orig = prior.story(models[0],q,targets)['cost']
        with np.load(src/f'g96-b{bank}-read.npz') as z:
            eq(orig,z['recent'])
        different = (orig!=reference).any(1)
        eq(different,np.arange(probe.N)>=probe.FULL)
        mismatch.update(asked[different].tolist())
        for rev in (False,True):
            ids = probe.order(rev)
            actual = prior.story(models[0],q[ids],targets[ids])['cost']
            eq(probe.canonical(actual,ids),reference)
    assert len(mismatch)==39
    original = panel.arrays(src/'table96.npz')
    rebuilt = probe.bounds(original,original,5000,4432)['before']
    saved = load(src/'verified.json')['eligible']['effects']['Regroup-Wide']['long']
    for k in ['present','missing','vsRecent']:
        np.testing.assert_allclose(rebuilt[k],saved[k],rtol=0,atol=1.e-12)
    np.testing.assert_allclose(rebuilt['coverage']['96'],saved['coverage']['96'],rtol=0,atol=1.e-12)
    assert rebuilt['verdict']==saved['verdict']=='success'
    cfg['mismatch'] = sorted(mismatch)
    gates = dict(archive=1,paired=2792,pilot=86,transfer=512,partial=40,full=2792,weights=280,
                 paired_draw=5000,limits=6)
    cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in gates.items()})
    print('Restored 2792 Recent forecasts and confirmed 39 previously changed stories',flush=True)


def measure(src,packet,models,rule,b,ids,save):
    def restore(rows):
        return probe.canonical(rows,ids)

    lm,model = models
    tag = f'g96-b{b}'
    x,q,asked = panel.frame(packet,96,b)
    seen = q[ids]
    v = prior.encode(model,seen)
    trees,prev = prior.structures(model,x)
    budget = prior.costs(x,trees)
    wide,combined = trees['Wide'],trees['Regroup']
    choices = {}
    route = dict(v=restore(v),anchor=wide[1],prior=prev,layout=wide[0][0],summary=wide[0][1],
                 key=combined[1],second=combined[0][0],centers=combined[0][1])
    for name in probe.ARMS:
        k = name+'-'
        tree,leaves,_ = trees[name]
        path,opened,final = index.search(tree,leaves,v,name)
        price = reader.price(lm,x[:,64:],seen,final,rule)
        winner = final[np.arange(len(final)),price['rank']]
        choices[name] = dict(final=final,winner=winner,**price)
        route.update({k+label:restore(values) for label,values in choices[name].items()})
        route[k+'path'] = np.array(fingerprint(restore(path)))
        route[k+'visited'] = restore(opened)
    save(tag+'-route',route)

    # No artificial row can add a vote or a new target. Every ejected
    # occurrence must match its real counterpart, including token costs.
    target = packet['active'][asked,256:][ids]
    y = panel.labels(packet['bank'][b],asked)
    truth = panel.known(packet,96,asked)[ids]
    recent = prior.story(lm,seen,target)['cost']
    located = prior.story(lm,truth,target)['cost']
    reads = dict(recent=restore(recent),located=restore(located))
    eq(reads['recent'],earlier(src,packet,b))
    stats = dict(asked=asked,source=y,recent=reads['recent'].mean(1),located=reads['located'].mean(1))
    for name in probe.ARMS:
        k = name+'-'
        full,mix = prior.prior.predict(lm,x,seen,target,recent,choices[name],{})
        reads[k+'full'],reads[k+'mix'] = restore(full),restore(mix)
        hit = route[k+'winner']==y
        eq(reads[k+'full'][hit],reads['located'][hit])
        stats[name] = (reads['recent']-reads[k+'mix']).mean(1)
        stats[k+'won'] = hit
        stats[k+'covered'] = (route[k+'final']==y[:,None]).any(1)
        stats[k+'reached'] = (route[k+'visited']==y[:,None]).any(1)
        stats[k+'accepted'] = route[k+'accepted']
    save(tag+'-read',reads)
    summary = {}
    for suffix,records in [('route',route),('read',reads)]:
        with np.load(src/(tag+'-'+suffix+'.npz')) as old:
            assert set(records)==set(old.files)
            for k,v in records.items():
                if k.endswith('-path'):
                    continue
                if len(v)==probe.N:
                    summary[k] = probe.changes(old[k],v)
                else:
                    eq(old[k],v,strict=True)
    print('Checked all real rows and copies',tag,flush=True)
    return stats,summary,budget


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    paths,src,cfg,models,packet,early = inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    frozen = prior.prior.previous.fixed.language.old.frozen
    if mode=='preflight':
        qualify(paths,src,cfg,models,packet,early)
        assert frozen(models)==cfg['frozen']
        return write(setup,cfg)
    original = load(setup)
    assert original.pop('transfer') and original.pop('pilot') and len(original.pop('mismatch'))==39
    assert all(r['value']==0 for r in original.pop('observations')) and original==cfg
    verify = mode=='verify'
    ids = probe.order(verify)
    raw,rows,delta = {},[],[]
    def save(tag,fields):
        raw[tag] = store(out,tag,fields,verify)[0]
    for b in (0,1):
        stats,changes,budget = measure(src,packet,models,cfg['rule'],b,ids,save)
        rows.append(stats)
        delta.append(changes)
    table = prior.probe.align(rows,np.flatnonzero(packet['eligible']))
    save('table96',table)
    old = panel.arrays(src/'table96.npz')
    results = probe.summarize(old,table,delta)
    work = {k:budget[k]*2*len(ids) for k in ('comparisons','positions')}
    work.update(real=2*probe.N,total=2*len(ids),copies=2*(len(ids)-probe.N))
    results.update(raw=raw,setup=digest(setup),cost=budget,per_arm=work)
    assert frozen(models)==cfg['frozen']
    if verify:
        assert results==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),results)
    print('Decision at 5000 and 100000 paired draws',results['decision'],results['secondary'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
