"""F439. Store one summed direction, test its use in final ranks and throughout the tree."""
from pathlib import Path
import sys

import numpy as np
import torch

import hedge_probe
import indexbatch_tree
import subword_neighbor as previous
import timefold_index as index
import timefold_probe as probe
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00427-subword-timefold.json'
CODE = sorted(set(previous.CODE) | {'subword_timefold', 'timefold_index', 'timefold_probe',
                                    'test_subword_timefold', 'audit439'})
PIN = 'e730e13d73379a9243b2161324e4b6d319c60b6538504b172ebf6287fe2c6911'
eq = np.testing.assert_array_equal
ARMS = index.ARMS
panel = previous.panel
clock, encode, story = previous.clock, previous.encode, previous.story


def inputs(root):
    src = root/'exp_00432/001_neighbor'
    assert digest(src/'verified.json') == PIN
    results = load(src/'verified.json')
    assert results == load(src/'scores.json') and digest(src/'setup.json') == results['setup']
    for name,h in results['raw'].items():
        assert digest(src/(name+'.npz')) == h
    p, base, models = previous.inputs(root)
    setup = load(src/'setup.json')
    assert all(setup[k] == v for k,v in base.items())
    cfg = bind(p[257], SPEC, CODE)
    cfg.update(f432=PIN, frozen=base['frozen'], rule=base['rule'])
    raw = panel.arrays(src/'sources.npz')
    active, fill = raw['active'], raw['fill']
    assert fingerprint(active) == setup['active'] and fingerprint(fill) == setup['fill']
    plan = panel.confirm_panel.plan(False)
    for k in plan:
        eq(plan[k], raw[k])
    labels = panel.visibility(plan)[0].reshape(2,panel.N)
    for gap in panel.GAPS:
        bank = panel.material(active, fill, gap)
        for b in range(2):
            q = plan['query'][b]
            y = labels[b]
            known = panel.known_context(active[q], gap)
            assert known.shape == (3840,224)
            eq(known[:,128:],active[q,160:256])
            ids = plan['bank'][b]
            eq(known[y>=0,:128],bank[ids[y[y>=0]]])
            assert set(map(bytes,known[y<0,64:128])).isdisjoint(map(bytes,bank[ids,64:]))
    return src,p,cfg,models,(active,fill,plan)


def layouts(t, a, b):
    base = clock('base', t, indexbatch_tree.build, a, 'cuda', 5)
    key = clock('sum', t, index.combine, a, b)
    shifted = clock('shift', t, index.combine, a, b, True)
    other = clock('regroup', t, indexbatch_tree.build, key, 'cuda', 5)
    return dict(Wide=(base,a,None), Back=(base,a,b), Fold=(base,key,None),
                Broken=(base,shifted,None), Regroup=(other,key,None))


def exhaustive(keys, structures):
    q = index.unit(keys[:16])
    for name,(tree, leaves, other) in structures.items():
        eq(np.sort(tree[0].ravel()),np.arange(len(keys)))
        assert np.isfinite(tree[1]).all()
        assert (other is not None) == (name == 'Back')
        if name in index.FOLDED:
            assert not np.shares_memory(keys, leaves)
        _, visits = index.descend(q,tree,(8192,)*13)
        eq(np.sort(visits),np.tile(np.arange(len(keys)),(len(q),1)))
        brute = leaves if name in index.FOLDED else index.unit(leaves)
        candidate = q @ brute.T
        if other is not None:
            candidate += q @ index.unit(other).T
        correct = np.argsort(-candidate, axis=1, kind='stable')[:, :2]
        eq(index.choose(leaves,q,visits,name,other),correct)


def choose(lm, x, q, keys, method, v, rule, t):
    tree, leaves, extra = keys
    path, seen, final = clock('search', t, index.search, tree, leaves, v, method, extra)
    price = clock('price', t, previous.read.price, lm, x[:,64:], q, final, rule)
    winner = final[np.arange(len(q)),price['rank']]
    return dict(final=final, winner=winner, **price), seen, fingerprint(path)


def predict(lm, x, q, target, recent, choice, t):
    context = clock('pack', t, previous.material, x, q, choice['winner'])
    full = clock('read', t, story, lm, context, target)['cost']
    mix = clock('mix', t, hedge_probe.mix, recent, full, choice['accepted'], 'Soft')[0]
    return full, mix


def compare(z, k, item, n):
    for label in item:
        eq(item[label], z[k+'-'+label][:n],strict=True)


def qualify(src, paths, cfg, models, data):
    from test_subword_timefold import Controls
    tests = Controls()
    tests.test_sum()
    tests.test_magnitude()
    tests.test_shift()
    tests.test_margins()
    active, fill, plan = data
    lm, model = models
    cfg['pilot'] = previous.pilot(lm, paths)
    assert cfg['pilot'] == load(src/'setup.json')['pilot']
    for gap in panel.GAPS:
        tag = 'g'+str(gap)+'-b0'
        t = {}
        x = panel.material(active, fill, gap)[plan['bank'][0]]
        qid = plan['query'][0]
        q = active[qid,160:256]
        a,b = encode(model,x[:,64:]), encode(model,x[:,:64])
        v = encode(model,q)
        trees = layouts(t,a,b)
        exhaustive(a, trees)
        for name,(tree,visible,other) in trees.items():
            f = index.footprint(x,tree,visible,other)
            assert f['total'] == (23166464 if name=='Back' else probe.SINGLE)
        with np.load(src/(tag+'-choice.npz')) as old:
            for key,value in zip(('anchors','prior','query'),(a,b,v),strict=True):
                eq(old[key],value)
            eq(trees['Wide'][0][0],old['layout'])
            eq(trees['Wide'][0][1],old['summary'])
            offers = {}
            for name in ('Wide','Back'):
                item,_,_ = choose(lm,x,q[:32],trees[name],name,v[:32],cfg['rule'],{})
                compare(old,name,item,32)
                offers[name] = item
        target = active[qid[:32],256:]
        with np.load(src/(tag+'-read.npz')) as reads:
            recent = story(lm,q[:32],target)['cost']
            eq(recent,reads['recent'][:32])
            for name,item in offers.items():
                full,mix = predict(lm,x,q[:32],target,recent,item,{})
                eq(full,reads[name+'-full'][:32])
                eq(mix,reads[name+'-mix'][:32])
                previous.fixed.future_check(lm,previous.material(x,q[:32],item['winner']),target,full)
            y = panel.visibility(plan)[0][:panel.N]
            ok = np.flatnonzero(y>=0)[:32]
            context = previous.material(x,q[ok],y[ok])
            eq(story(lm,context,active[qid[ok],256:])['cost'],reads['located'][ok])
    gates = dict(archives=2, questions=15360, replay=64, causal=64, pilot=512, algebra=4,
                 exhaustive=32, budgets=5, verdicts=8)
    cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in gates.items()})
    print('Matched F432 scores at both gaps, exhaustive checks and cost controls',flush=True)


def measure(src,data,models,rule,gap,bank,save,t):
    lm, model = models
    active, fill, plan = data
    tag = f'g{gap}-b{bank}'
    def sources():
        return panel.material(active,fill,gap)[plan['bank'][bank]],active[plan['query'][bank],160:256]
    x,q = clock('material',t,sources)
    a = clock('anchor',t,encode,model,x[:,64:])
    b = clock('previous',t,encode,model,x[:,:64])
    v = clock('query',t,encode,model,q)
    trees = layouts(t,a,b)
    costs,choices,visits,packet = {},{},{},{}
    for name in ARMS:
        keys = trees[name]
        costs[name] = index.footprint(x,*keys)
        t[name] = {}
        item,opened,sha = choose(lm,x,q,keys,name,v,rule,t[name])
        choices[name], visits[name] = item,opened
        packet[name+'-path'] = np.array(sha)
        packet.update({name+'-'+k:value for k,value in item.items()})
    for name in ('Fold','Broken'):
        eq(visits[name],visits['Wide'])
    eq(visits['Back'],visits['Wide'][:,:96])
    # Archive the common sources by their F432 hash. Check exact
    # recovery before relying on any of the older arrays for audit.
    with np.load(src/(tag+'-choice.npz')) as old:
        for k,value in zip(('anchors','prior','query','layout','summary'),(a,b,v,*trees['Wide'][0]),strict=True):
            eq(old[k],value,strict=True)
        eq(old['leaves'],visits['Wide'])
        for k in ('Wide','Back'):
            compare(old,k,choices[k],len(q))
    packet.update(key=trees['Fold'][1],shifted=trees['Broken'][1],
                  layout=trees['Regroup'][0][0],summary=trees['Regroup'][0][1],
                  opened=visits['Regroup'])
    for k in ('Fold','Regroup'):
        packet[k+'-exact'] = index.exact(a,b,v,visits[k])
    save(tag+'-choice',packet)
    # Fixed rankings, costs and decisions precede the future stream and labels.
    target = active[plan['query'][bank],256:]
    recent = clock('recent',t,story,lm,q,target)['cost']
    y = panel.visibility(plan)[0].reshape(2,panel.N)[bank]
    reads = dict(recent=recent)
    stats = dict(recent=recent.mean(1))
    with np.load(src/(tag+'-read.npz')) as old:
        eq(recent,old['recent'])
        located = old['located']
        for k in ARMS:
            full,mix = predict(lm,x,q,target,recent,choices[k],t[k])
            reads[k+'-full'], reads[k+'-mix'] = full,mix
            if k in ('Wide','Back'):
                eq(full,old[k+'-full'])
                eq(mix,old[k+'-mix'])
            win = choices[k]['winner'] == y
            eq(full[win],located[win])
            stats[k] = (recent-mix).mean(1)
            stats[k+'-won'] = win
            stats[k+'-covered'] = (choices[k]['final'] == y[:,None]).any(1)
            stats[k+'-accepted'] = choices[k]['accepted']
            stats[k+'-reached'] = (visits[k] == y[:,None]).any(1)
            if k in ('Fold','Regroup'):
                stats[k+'-round'] = (choices[k]['final'] != packet[k+'-exact']).any(1)
    save(tag+'-read',reads)
    print('Finished',tag,flush=True)
    return stats,costs


def timing(raw):
    rows = {}
    assert len(raw) == 4
    for name in ARMS:
        parts = ['material','anchor','regroup' if name=='Regroup' else 'base']
        if name != 'Wide':
            parts.append('previous')
        if name in index.FOLDED:
            parts.append('shift' if name=='Broken' else 'sum')
        record = {k:sum(t[k] for t in raw) for k in [*parts,'query','recent']}
        record.update({k:sum(t[name][k] for t in raw) for k in ('search','price','pack','read','mix')})
        assert min(record.values()) > 0
        rows[name] = dict(**record,total=sum(record.values()),build=sum(record[k] for k in parts))
    return rows


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.15)
    src, paths, cfg, models, data = inputs(root)
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    if mode == 'preflight':
        qualify(src,paths,cfg,models,data)
        assert previous.fixed.language.old.frozen(models) == cfg['frozen']
        return write(setup,cfg)
    saved = load(setup)
    assert saved.pop('pilot') and all(r['value']==0 for r in saved.pop('observations')) and cfg == saved
    verify = mode=='verify'
    raw, trials, elapsed = {}, [], []
    def save(k,values):
        raw[k] = store(out,k,values,verify)[0]
    for gap in panel.GAPS:
        for b in range(2):
            t = {}
            row,costs = measure(src,data,models,cfg['rule'],gap,b,save,t)
            if not trials:
                fixed = costs
            assert fixed == costs
            trials.append(row)
            elapsed.append(t)
        assert previous.fixed.language.old.frozen(models) == cfg['frozen']
    stats = probe.align(data[2],trials)
    save('table',stats)
    summary = probe.assess(stats,fixed)
    if not verify:
        write(out/'timings.json',elapsed)
    summary.update(raw=raw, setup=digest(setup), elapsed=digest(out/'timings.json'),
                   timing=timing(load(out/'timings.json')))
    if verify:
        assert summary == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),summary)
    print('Fold and Regroup',summary['decision'],summary['secondary'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv) == 4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
