"""F376. Hold all choices fixed except the retrieval budget on fresh text."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit376 as audit
import offset_model as model
import prekey_index as index
import rare_index
import storybank_index as tree
import subword_longrecall as prior
import subword_offset as old
import width_panel as panel
import width_probe as probe
from subword_common import bind,digest,load,observations,write

CODE = sorted(set(old.CODE)|{'width_panel','subword_width','width_probe','audit376','test_subword_width'})
eq = np.testing.assert_array_equal
SPEC = panel.SPEC
clock = prior.clock
unpack = old.unpack


def inputs(out,data,cache):
    p = audit.source(out,data,cache)
    cfg = bind(p[257],SPEC,CODE)
    setup,_,earlier,lm,_,letters,_ = prior.inputs(p[360],data,cache)
    assert all(load(p[360]/'setup.json')[k]==v for k,v in setup.items())
    lm.eval().requires_grad_(False)
    state = torch.load(p[370]/'Random-4096.pt',weights_only=True,map_location='cpu')
    eq(state['letters'].numpy(),letters)
    m = model.fresh(state)
    m.load_state_dict(state)
    m.cuda().eval().requires_grad_(False)
    frozen = old.writer.frozen((lm,m))
    assert frozen[0]==load(p[370]/'setup.json')['reader']
    cfg.update(source=digest(out/'source.json'),f370=panel.F370,frozen=frozen,
               parameters=[sum(v.numel() for v in x.parameters()) for x in (lm,m)])
    return p,cfg,earlier,unpack(out/'panel.npz'),lm,m,letters


def encode(m,x):
    return model.encode(m,old.gpu(x))


def previous(p,lm,m,earlier):
    """Recreate a part of the original study on its exact saved bank."""
    active,fill = prior.panel.split(earlier,False)
    plan = unpack(p[360]/'bank-24576.npz')
    bank = plan['bank'][0]
    ids = plan['query'].ravel()
    x = np.vstack((active[:,:64],fill))
    q = active[ids,160:256]
    vectors = unpack(p[370]/'report-Random.npz')
    keys,query = encode(m,x),encode(m,q)
    eq(keys,vectors['keys'])
    eq(query,vectors['q'])
    path,leaf,best = index.search(index.build(keys[bank]),keys[bank],query[:32])
    for name,z in [('path',path),('leaf',leaf),('final',best)]:
        eq(z,vectors[name][0,:32])
    before = unpack(p[370]/'choice-Random.npz')
    after = unpack(p[370]/'read-Random.npz')
    observed = prior.price(lm,x[bank[best]],q[:32])
    ref = prior.prior.reference_cost(lm,q[:32])
    eq(observed,before['observed'][:32])
    eq(ref,before['reference'][:32])
    picked = tree.price(observed,ref,len(bank))
    for k,v in picked.items():
        eq(v,before[k][:32])
    addr = bank[best[np.arange(32),picked['rank']]]
    joined = np.column_stack((x[addr],q[:32]))
    y = active[ids[:32],256:]
    eq(prior.old.story(lm,joined,y)['cost'],after['priced'][:32])
    eq(prior.conditional(lm,joined,q[:32],y,picked['accepted']),after['guard'][:32])
    print('Reproduced F370 Random keys and 32 rankings, decisions and continuation scores',flush=True)


def build(m,x,plan,letters,timing):
    stored = clock('encode',timing,encode,m,x)
    trees,lexical = [],[]
    for order in plan['bank']:
        with tree.charge(timing,'build-tree'):
            packet = stored[order]
            trees.append((index.build(packet),packet))
        with tree.charge(timing,'build-rare'):
            lexical.append(rare_index.Rare(x[order],letters))
    trace = dict(keys=stored,layout=np.stack([t[0][0] for t in trees]),
                 summary=np.stack([t[0][1] for t in trees]),info=np.stack([t.info for t in lexical]))
    return trees,lexical,trace


def learned(trees,queries,method):
    orders = []
    for (structure,keys),q in zip(trees,np.split(queries,2),strict=True):
        if method=='Scan':
            orders.append((index.scan(keys,q),))
        else:
            path,leaf,rank = index.search(structure,keys,q,probe.WIDTHS[method])
            orders.append((rank,path,leaf))
    result = [np.stack(v) for v in zip(*orders,strict=True)]
    extra = {} if method=='Scan' else {method+'-path':result[1],method+'-leaf':result[2]}
    return result[0],extra


def retrieve(m,trees,lexical,seen,method,t):
    if method=='Rare':
        return clock('search',t,prior.lexical_search,lexical,seen)
    encoded = clock('query',t,encode,m,seen)
    best,info = clock('search',t,learned,trees,encoded,method)
    info['q'] = encoded
    return best,info


def pilot_checks(m,trees,lexical,seen,records,plan,letters,choices):
    structure,keys = trees[0]
    assert len(keys)==384
    for ix in (np.arange(16),np.roll(np.arange(16),1)):
        full = index.search(structure,keys,keys[ix],128)[2]
        eq(full,index.scan(keys,keys[ix]))
        eq(full[:,0],ix)
    eq(choices['Scan']['final'],choices['W128']['final'])
    x = records[plan['bank'][0]]
    actual,usage = lexical[0].batch(x[:16])
    best,used,_ = prior.audit360.lexical(x,x[:16],letters)
    eq(actual,best)
    eq(usage,used)
    eq(actual[:,0],np.arange(16))
    rng = np.random.default_rng(3767)
    ix = np.stack([rng.permutation(len(seen)//2) for _ in range(2)])
    ix[:,ix.shape[1]//2:] = ix[:,-1:]
    bank = np.arange(2)[:,None]
    scrambled = seen.reshape(2,-1,96)[bank,ix].reshape(-1,96)
    for method,choice in choices.items():
        rank,_ = retrieve(m,trees,lexical,scrambled,method,{})
        eq(rank,choice['final'][bank,ix])


def select(m,lm,x,queries,letters,plan,timing,pilot):
    trees,lexical,trace = build(m,x,plan,letters,timing['static'])
    seen = queries[plan['query'].ravel()]
    choices = {}
    n = plan['bank'].shape[1]
    for tag in probe.METHODS:
        t = timing[tag] = {}
        final,info = retrieve(m,trees,lexical,seen,tag,t)
        assert np.diff(np.sort(final,axis=-1),axis=-1).min()>0
        for k,v in info.items():
            if k in trace:
                eq(trace[k],v)
            else:
                trace[k] = v
        with tree.charge(t,'fetch'):
            candidates = x[probe.previous.gather(plan,final)]
        costs = clock('price',t,prior.price,lm,candidates,seen)
        ref = clock('reference',t,prior.prior.reference_cost,lm,seen)
        decision = clock('guard',t,tree.price,costs,ref,n)
        if 'reference' in trace:
            eq(trace['reference'],ref)
        else:
            trace['reference'] = ref
        choices[tag] = dict(final=final,observed=costs,**decision)
        if pilot:
            for j in range(4):
                eq(prior.old.price(lm,candidates[:32,j],seen[:32]),costs[:32,j])
            audit.refusal(costs,ref,n,decision)
        print('Selected',tag,'actual seconds',t,flush=True)
    if pilot:
        pilot_checks(m,trees,lexical,seen,x,plan,letters,choices)
    probe.paths(n,trace)
    return choices,trace


def references(lm,active,timing):
    q,y = active[:,160:256],active[:,256:]
    refs = {}
    for k,h in [('suffix',q),('located',np.column_stack((active[:,:64],q))),('full',active[:,:256])]:
        refs[k] = clock(k,timing,prior.old.story,lm,h,y)['cost']
        assert np.isfinite(refs[k]).all()
    return refs


def causality(lm,active,refs):
    x = active[:32,:-1].copy()
    x[:,256:] = (x[:,256:]+1)%10000
    y = active[:32,256:]
    altered = prior.old.scoring.predict(lm,None,None,old.gpu(x),old.gpu(y))['cost']
    eq(altered[:,0],refs['full'][:32,0])
    assert not np.array_equal(altered[:,1:],refs['full'][:32,1:])


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    pilot = mode=='preflight'
    p,cfg,earlier,packet,lm,m,letters = inputs(out,data,cache)
    active,fill = panel.split(packet,pilot)
    x = np.vstack((active[:,:64],fill))
    q = active[:,160:256]
    plan = panel.plan(pilot)
    if pilot:
        qualification = audit.qualify(out,p)
        probe.shared.visibility(panel.plan(False))
        probe.shared.visibility(plan)
        previous(p,lm,m,earlier)
    else:
        setup = load(out/'setup.json')
        assert all(row['value']==0 for row in setup.pop('observations'))
        assert setup.pop('pilot') and setup.pop('qualification') and cfg==setup
    raw,timing = {},{'static':{},'references':{}}
    def save(name,fields):
        if not pilot:
            raw[name] = old.reader.store(out,name,fields,mode=='verify')
    choices,trace = select(m,lm,x,q,letters,plan,timing,pilot)
    save('bank',plan)
    save('trace',trace)
    for k,v in choices.items():
        save('choice-'+k,v)
    refs = references(lm,active,timing['references'])
    save('references',refs)
    reads = prior.read(lm,plan,choices,x,q,active[:,256:],refs['suffix'],timing)
    assert old.writer.frozen((lm,m))==cfg['frozen']
    if pilot:
        causality(lm,active,refs)
        costs = {k:float(v.mean()) for k,v in refs.items()}
        print('Pilot',costs,flush=True)
        fail = int(any(costs['suffix']-costs[k]<.02 for k in ('full','located')))
        counts = dict(archives=4,pilots=512,report=26496,paired=3840,opportunity=512,prior=32,
                      exact=16,damage=16,order=512,causal=32,paths=512,refusal=512,
                      thresholds=probe.shared.checks())
        checks = {k:(fail if k=='opportunity' else 0,v) for k,v in counts.items()}
        cfg.update(pilot=costs,qualification=qualification,observations=observations(SPEC,checks))
        write(out/'setup.json',cfg)
        assert not fail
        return
    for k,v in reads.items():
        save('read-'+k,v)
    result = probe.evaluate(plan,trace,choices,reads,refs)
    result.update(raw=raw,setup=digest(out/'setup.json'))
    if mode=='run':
        write(out/'timings.json',timing)
        write(out/'scores.json',result)
    else:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    print('Primary',result['decision'],result['effects']['W64'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
