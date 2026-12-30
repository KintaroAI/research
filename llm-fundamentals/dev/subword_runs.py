"""F451. Compare online merged indexes with F447's static prediction on identical histories."""
from pathlib import Path
import sys

import numpy as np
import torch

import padfold_probe as padded
import runstream_measure as bench
import runstream_probe as probe
import runstream_tree as rt
import subword_padfold as prior
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00439-subword-runs.json'
PIN = 'f48329ba9962e86bbc98b1cafd96bc2758a59c8f69cd15569ae73563abb36fdc'
CODE = sorted(set(prior.CODE)|{'subword_runs','runstream_tree','runstream_probe','runstream_measure',
                               'test_subword_runs','audit451'})
eq = np.testing.assert_array_equal
panel = prior.panel
frozen = prior.prior.prior.previous.fixed.language.old.frozen


def inputs(root):
    args = prior.inputs(root)
    paths,_,old,_,_,_ = args
    src = root/'exp_00447/001_padfold'
    assert digest(src/'verified.json')==PIN
    result = load(src/'verified.json')
    assert result==load(src/'scores.json') and result['setup']==digest(src/'setup.json')
    for tag,h in result['raw'].items():
        assert digest(src/(tag+'.npz'))==h
    cfg = load(src/'setup.json')
    assert all(cfg[k]==v for k,v in old.items())
    current = bind(paths[257],SPEC,CODE)
    current.update(f447=PIN,rule=old['rule'],frozen=old['frozen'])
    return src,current,args


def artifacts(src,b):
    files = [src/f'g96-b{b}-{s}.npz' for s in ('route','read')]
    return [panel.arrays(f) for f in files]


def price(lm,text,q,final,rule):
    scores = prior.reader.price(lm,text[:,64:],q,final,rule)
    winner = final[np.arange(len(final)),scores['rank']]
    return dict(winner=winner,final=final,**scores)


def qualify(src,cfg,args):
    from test_subword_runs import Controls
    u = Controls()
    u.test_carries()
    u.test_alignment()
    u.test_prefixes()
    u.test_limits()
    paths,rep,base,models,data,early = args
    prior.qualify(paths,rep,base,models,data,early)
    assert base==load(src/'setup.json')
    cfg['pilot'] = base['pilot']
    for b in (0,1):
        text,q,asked = panel.frame(data,96,b)
        ref,reads = artifacts(src,b)
        # Restore immutable sources and all query features on this machine.
        anchor = prior.prior.encode(models[1],text[:,64:])
        prev = prior.prior.encode(models[1],text[:,:64])
        eq(prior.index.combine(anchor,prev),ref['key'],strict=True)
        for rev in (False,True):
            ids = padded.order(rev)
            v = prior.prior.encode(models[1],q[ids])
            eq(padded.canonical(v,ids),ref['v'],strict=True)
        eq(reads['recent'],prior.earlier(rep,data,b),strict=True)
        baseline = rt.Index('Static')
        baseline.static(text,ref['key'])
        order,summary = baseline.snapshot()
        eq(order,ref['second'],strict=True)
        eq(summary,ref['centers'],strict=True)
        _,visits,final = baseline.search(ref['v'][:32])
        eq(visits,ref['Regroup-visited'][:32],strict=True)
        for key,v in price(models[0],text,q[:32],final,cfg['rule']).items():
            eq(v,ref['Regroup-'+key][:32],strict=True)
        assert len(asked)==padded.N
    counts = dict(archive=1,histories=2792,pilot=86,recent=2792,static=64,
                  exhaustive=4,carries=64,summaries=4,verdict=6,copies=280)
    cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    print('Restored F447 Static and verified partial-prefix visibility and costs',flush=True)


def measure(src,models,data,b,ids,rule,verify,save):
    lm = models[0]
    ref,old = artifacts(src,b)
    text,q,asked = panel.frame(data,96,b)
    tag = 'b'+str(b)+'-'
    frames,spaces,timings = bench.measure(text,ref['key'],ref['v'],ids,verify)
    cost = probe.summarize_cost(frames,spaces)
    choices = {}
    final = str(rt.SIZE)+'-'
    for name,record in frames.items():
        selected = record[final+'final'][ids]
        options = choices[name] = price(lm,text,q[ids],selected,rule)
        for k,value in options.items():
            record[k] = padded.canonical(value,ids)
        if name=='Static':
            for k,oldk in [('order','second'),('summary','centers'),('path','Regroup-path'),
                           ('visited','Regroup-visited')]:
                eq(record[final+k],ref[oldk],strict=True)
            for k in options:
                eq(record[k],ref['Regroup-'+k],strict=True)
        save(tag+name,record)
    # All routes, price features and decisions are now sealed for this bank.
    target = data['active'][asked,256:][ids]
    y = panel.labels(data['bank'][b],asked)
    true = panel.known(data,96,asked)[ids]
    recent = prior.prior.story(lm,q[ids],target)['cost']
    known = prior.prior.story(lm,true,target)['cost']
    reads = dict(recent=padded.canonical(recent,ids),located=padded.canonical(known,ids))
    for k,v in reads.items():
        eq(v,old[k],strict=True)
    rows = dict(asked=asked,source=y,recent=reads['recent'].mean(1),located=reads['located'].mean(1))
    prefixes = {}
    for name,record in frames.items():
        k = name+'-'
        forecasts = prior.prior.prior.predict(lm,text,q[ids],target,recent,choices[name],{})
        for label,arr in zip(('full','mix'),forecasts,strict=True):
            actual = reads[k+label] = padded.canonical(arr,ids)
            if name=='Static':
                eq(actual,old['Regroup-'+label],strict=True)
        won = record['winner']==y
        eq(reads[k+'full'][won],reads['located'][won],strict=True)
        rows[name] = (reads['recent']-reads[k+'mix']).mean(1)
        rows[k+'won'] = won
        rows[k+'covered'] = (record['final']==y[:,None]).any(1)
        rows[k+'accepted'] = record['accepted']
        rows[k+'reached'] = (record[final+'visited']==y[:,None]).any(1)
        prefixes[name] = probe.prefix(record,y)
    save(tag+'read',reads)
    return rows,prefixes,cost,timings


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    src,cfg,args = inputs(root)
    _,_,_,models,packet,_ = args
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    if mode=='preflight':
        qualify(src,cfg,args)
        assert frozen(models)==cfg['frozen']
        return write(setup,cfg)
    saved = load(setup)
    assert saved.pop('pilot')==load(src/'setup.json')['pilot']
    assert all(k['value']==0 for k in saved.pop('observations')) and cfg==saved
    verify = mode=='verify'
    ids = padded.order(verify)
    raw,parts,steps,times = {},[],[],[]
    def save(tag,item):
        raw[tag] = store(out,tag,item,verify)[0]
    for b in (0,1):
        table,positions,cost,stats = measure(src,models,packet,b,ids,cfg['rule'],verify,save)
        parts.append(table)
        steps.append(positions)
        times.append(stats)
        if b:
            assert cost==baseline
        else:
            baseline = cost
        assert frozen(models)==cfg['frozen']
    joint = probe.align(parts,np.flatnonzero(packet['eligible']))
    save('paired',joint)
    path = out/'timings.json'
    if not verify:
        write(path,times)
    results = probe.summarize(joint,steps,baseline)
    results.update(raw=raw,setup=digest(setup),timing_sha=digest(path),timing=probe.timing(load(path)))
    if verify:
        assert results==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),results)
    print('Online index checks, Log and Align',results['decision'],results['secondary'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
