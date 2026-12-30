"""F386. One fixed two-check comparison on independent open stories."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit386 as audit
import confirm_panel as panel
import confirm_probe as probe
import subword_finalists as old
import rare_index
from subword_common import bind,digest,load,observations,write

SPEC = panel.SPEC
CODE = sorted(set(old.CODE)|set(panel.code())|{'confirm_probe','subword_confirm','audit386',
                                              'test_subword_confirm'})
clock = old.clock
unpack = old.unpack
eq = np.testing.assert_array_equal
width = old.width
prior = width.prior
charge = width.tree.charge


def inputs(out,data,cache):
    paths = audit.source(out,data,cache)
    p,cfg,plans,earlier,lm,m,initial = old.inputs(data,cache)
    assert all(p[i]==paths[i] for i in p)
    assert all(load(paths[383]/'setup.json')[k]==v for k,v in cfg.items())
    current = bind(p[257],SPEC,CODE)
    current.update(f383=panel.F383,frozen=cfg['frozen'],source=digest(out/'source.json'))
    letters = rare_index.alphabet([bytes.fromhex(s) for s in load(p[257]/'pieces.json')])
    eq(letters,m.letters.cpu().numpy())
    return paths,current,plans,earlier,lm,m,initial,letters


def calibrate(p,plan):
    src = p[360]
    previous = unpack(src/'choice-96-24576-Rare.npz')
    with np.load(src/'trace-96-24576.npz') as f:
        ref = f['reference']
    rules,counts = probe.fit_rare(plan,previous,ref)
    saved = load(p[383]/'verified.json')['models']['3801']
    rules.update({k:saved[k] for k in ('Two','Four','Joint4','Initial4')})
    assert min(counts.values())>=100 and all(v['open']<=25 for v in rules.values())
    return rules,counts


def previous(p,plans,earlier,lm,m,letters,rules):
    plan,arch = plans
    records,q = old.prior.text(earlier[0],plan)
    source = unpack(p[360]/'choice-96-24576-Rare.npz')
    bank = plan['bank'][0]
    best,_ = rare_index.Rare(records[bank],letters).batch(q[:32])
    eq(best,source['final'][0,:32])
    price = prior.price(lm,records[bank[best]],q[:32])
    eq(price,source['observed'][:32])
    with np.load(p[360]/'trace-96-24576.npz') as f:
        eq(f['reference'][:32],prior.prior.reference_cost(lm,q[:32]))
    fixed,_ = old.prior.prior_checks(p,m,lm,arch,earlier[1])
    x,query = old.prior.text(earlier[1],arch)
    addr = width.probe.previous.gather(arch,fixed['final'])[:32]
    decisions = unpack(p[383]/'choices.npz')
    reads = unpack(p[383]/'direct.npz')
    y = earlier[1][0][arch['query'][0,:32],256:]
    for name,k in [('Two',2),('Four',4)]:
        winner,z = old.price(lm,x,query[:32],addr,fixed['observed'][:32],fixed['reference'][:32],k,{})
        decision = probe.select(name,z,rules)
        eq(decision['score'],decisions[name][0,:32])
        eq(decision['accepted'],decisions['accept-'+name][0,:32])
        selected = np.column_stack((x[addr[np.arange(32),winner]],query[:32]))
        eq(prior.conditional(lm,selected,query[:32],y,decision['accepted']),reads[name][:32])
    print('Matched F383 and F376 read decisions plus F360 literal matches and prices',flush=True)


def qualify_tree(trees,lexical,trace,plan,x,q,letters,m):
    layout,bank = trees[0]
    for ix in [np.arange(16),np.roll(np.arange(16),1)]:
        top = width.index.search(layout,bank,bank[ix],128)[2]
        eq(top,width.index.scan(bank,bank[ix]))
        eq(top[:,0],ix)
    own = x[plan['bank'][0]]
    best,usage = lexical[0].batch(own[:16])
    answer,work,_ = audit.audit360.lexical(own,own[:16],letters)
    eq(best,answer)
    eq(usage,work)
    eq(best[:,0],np.arange(16))
    rng = np.random.default_rng(3867)
    ix = np.stack([rng.permutation(256),rng.permutation(256)])
    ix[:,128:] = ix[:,-1:]
    rows = np.arange(2)[:,None]
    changed = q.reshape(2,-1,96)[rows,ix].reshape(-1,96)
    vectors = width.encode(m,changed)
    eq(width.learned(trees,vectors,'W64')[0],trace['tree'][rows,ix])
    eq(prior.lexical_search(lexical,changed)[0],trace['rare'][rows,ix])


def retrieval(x,q,plan,letters,m,initial,t,pilot):
    trees,lexical,trace = width.build(m,x,plan,letters,t['static'])
    query = clock('query',t,width.encode,m,q)
    rank,which = clock('tree',t,width.learned,trees,query,'W64')
    rare,used = clock('lexical',t,prior.lexical_search,lexical,q)
    trace.update(q=query,tree=rank,rare=rare,**which,**used)
    probe.paths(plan,trace)
    if pilot:
        qualify_tree(trees,lexical,trace,plan,x,q,letters,m)
    trace['initial'] = clock('initial-store',t['static'],width.encode,initial,x)
    trace['initial-q'] = clock('initial-query',t,width.encode,initial,q)
    return trace


def price(lm,x,q,plan,final,n,tag,rules,t,pilot):
    with charge(t,'fetch'):
        ids = width.probe.previous.gather(plan,final)
        past = x[ids[:,:n]].reshape(-1,64)
        group = np.repeat(q,n,axis=0)
    costs = clock('price',t,prior.old.price,lm,past,group).reshape(len(q),n,96)
    ref = clock('reference',t,prior.prior.reference_cost,lm,q)
    best,z = clock('signals',t,probe.prior.signals,costs,ref)
    choice = clock('decision',t,probe.select,tag,z,rules)
    if pilot:
        for i in range(n):
            eq(costs[:32,i],prior.old.price(lm,x[ids[:32,i]],q[:32]))
        eq(best,np.argsort(costs.sum(-1),kind='stable',axis=1)[:,0])
        eq(choice['accepted'],choice['score']>rules[tag]['threshold'])
    return dict(rank=best,features=z,observed=costs,**choice),ref


def select(lm,x,q,plan,trace,rules,t,pilot):
    decisions = {}
    for tag,n in probe.MAIN.items():
        timing = t[tag] = {}
        route = 'rare' if tag.startswith('Rare') else 'tree'
        chosen,ref = price(lm,x,q,plan,trace[route],n,tag,rules,timing,pilot)
        if 'reference' in trace:
            eq(trace['reference'],ref)
        else:
            trace['reference'] = ref
        decisions[tag] = chosen
        print('Priced',tag,len(q),timing['price'],flush=True)
    for a,b in [('Two','Four'),('Rare2','Rare4')]:
        eq(decisions[a]['observed'],decisions[b]['observed'][:,:2])
    addr = width.probe.previous.gather(plan,trace['tree'])
    for tag,record,query in [('Initial4','initial','initial-q'),('Joint4','keys','q')]:
        with charge(t,tag):
            sim = probe.prior.old.similarity(trace[record],trace[query],addr)
            best = decisions['Four']['rank']
            pair = probe.prior.old.selected(sim,best)
            z = np.column_stack((decisions['Four']['features'],*pair))
            selected = probe.select(tag,z,rules)
        decisions[tag] = dict(features=z,rank=best,**selected)
    return decisions


def read(lm,x,q,y,plan,trace,choices,short,timing):
    reads = {}
    for tag in probe.MAIN:
        t = timing[tag]
        with charge(t,'pack'):
            final = trace['rare' if tag.startswith('Rare') else 'tree']
            ids = width.probe.previous.gather(plan,final)
            addr = ids[np.arange(len(q)),choices[tag]['rank']]
            use = choices[tag]['accepted']
            history = np.column_stack((x[addr],q))
        direct = clock('read',t,prior.conditional,lm,history,q,y,use)
        forced = clock('forced',t,prior.old.story,lm,history,y)['cost']
        eq(direct,np.where(use[:,None],forced,short))
        reads[tag] = dict(direct=direct,forced=forced)
        t['total'] = sum(v for k,v in t.items() if k!='forced')
    return reads


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    p,cfg,plans,earlier,lm,m,initial,letters = inputs(out,data,cache)
    pilot = mode=='preflight'
    timing = {'static':{},'references':{}}
    plan = panel.plan(pilot)
    fields = panel.split(unpack(out/'panel.npz'),pilot)
    if pilot:
        source = audit.qualify(out,p)
        probe.old.visibility(panel.plan(False))
        probe.old.visibility(plan)
    rules,counts = clock('calibrate',timing,calibrate,p,plans[0])
    cfg.update(rules=rules,counts=counts)
    if pilot:
        previous(p,plans,earlier,lm,m,letters,rules)
    else:
        setup = load(out/'setup.json')
        assert setup.pop('qualification') and setup.pop('pilot')
        assert all(v['value']==0 for v in setup.pop('observations')) and setup==cfg
    raw = {}
    def save(k,x):
        if not pilot:
            raw[k] = width.old.reader.store(out,k,x,mode=='verify')
    x,q = old.prior.text(fields,plan)
    trace = retrieval(x,q,plan,letters,m,initial,timing,pilot)
    choices = select(lm,x,q,plan,trace,rules,timing,pilot)
    save('bank',plan)
    save('trace',trace)
    for k,v in choices.items():
        save('choice-'+k,v)
    # No continuation targets are used before all candidate and acceptance decisions.
    active = fields[0]
    refs = width.references(lm,active,timing['references'])
    order = plan['query'].ravel()
    reads = read(lm,x,q,active[order,256:],plan,trace,choices,refs['suffix'][order],timing)
    for k,v in reads.items():
        save('read-'+k,v)
    save('references',refs)
    assert cfg['frozen']==width.old.writer.frozen((lm,m,initial))
    if pilot:
        width.causality(lm,active,refs)
        costs = {k:float(v.mean()) for k,v in refs.items()}
        failed = int(costs['suffix']-max(costs['full'],costs['located'])<.02)
        gates = dict(archives=7,pilots=512,report=26496,paired=3840,opportunity=512,
                     prior=32,winners=min(counts.values()),exact=16,damage=16,order=512,
                     alignment=32,counts=512,decision=probe.checks())
        results = {k:(failed if k=='opportunity' else 0,v) for k,v in gates.items()}
        cfg.update(pilot=costs,qualification=source,observations=observations(SPEC,results))
        print('Pilot',costs,'training counts',counts,flush=True)
        write(out/'setup.json',cfg)
        assert not failed
        return
    scores = probe.evaluate(plan,trace,choices,reads,refs)
    scores.update(raw=raw,setup=digest(out/'setup.json'))
    if mode=='run':
        write(out/'timings.json',timing)
        write(out/'scores.json',scores)
    else:
        assert scores==load(out/'scores.json')
        write(out/'verified.json',scores)
    print('Primary',scores['decision'],'floor',scores['effects']['floor'],flush=True)
    print('Tree versus Rare2',scores['effects']['Two-Rare2'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
