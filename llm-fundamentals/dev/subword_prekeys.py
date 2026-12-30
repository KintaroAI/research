"""F365. Reuse F360 histories and pricing, replacing the learned search key."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit365 as audit
import prekey_index as index
import prekey_probe as probe
import rare_index
import storybank_index as tree
import subword_longrecall as old
import subword_sibling as base
import subword_suffix as suffix
import subword_retrieve as writer
from subword_common import bind, digest, load, observations, write

SPEC = audit.SPEC
CODE = sorted(set(base.MODULES) | set(old.MODULES) | {'prekey_index','prekey_probe',
              'subword_prekeys','audit365','test_subword_prekeys'})
eq = np.testing.assert_array_equal
unpack = old.prior.unpack
clock = old.clock
GAPS = (96,0)
N = 24576


def inputs(data,cache):
    paths = audit.archives(data)
    src = paths[360]
    cfg,previous,packet,lm,_,letters,_ = old.inputs(src,data,cache)
    setup = load(src/'setup.json')
    for key,value in cfg.items():
        assert value==setup[key]
    with torch.cuda.device(1):
        assert '3090' in torch.cuda.get_device_name()
        m = base.net.fresh(paths[314])
        m.load_state_dict(torch.load(paths[332]/'Paired.pt',map_location='cpu',weights_only=True))
        m.eval().requires_grad_(False)
    lm.eval().requires_grad_(False)
    frozen = base.state(m)
    assert frozen == load(paths[361]/'setup.json')['frozen']
    count = lambda z:sum(a.numel() for a in z.parameters())
    record = bind(paths[257],SPEC,CODE)
    record.update(archives=audit.PINS,writer=frozen,reader=cfg['frozen'][0],
                  writer_device=torch.cuda.get_device_name(1),
                  parameters={k:count(v) for k,v in dict(reader=lm,tree=m.tree,key=m.key,
                              checkpoint=m).items()})
    return record,paths,previous,packet,lm,m,letters


def projection(m,x,children=False):
    """Use F361's original batch sizes, keeping children before any parent exchange."""
    parts = []
    with torch.cuda.device(next(m.parameters()).device):
        for i in range(0,len(x),2048):
            root,child = base.reader.send(m.tree,x[i:i+2048],16)
            wire = child if children else root
            parts.append(m.key(base.gpu(base.values(wire))).half().cpu().numpy())
    return np.vstack(parts)


def projected(m,x):
    assert x.shape[1] in (64,96)
    # The parent lookup in F361 computed four 16-ID pieces in parallel per row.
    # A query uses six independent excerpt calls, as in F361's standalone queries.
    if x.shape[1]==64:
        a = projection(m,x,children=True)
    else:
        a = projection(m,x.reshape(-1,16))
    a = a.reshape(len(x),-1,128)
    return dict(pieces=a,mean=index.pool(a))


def writing(m,x,t):
    keys = clock('project',t,projected,m,x)
    keys['bits'] = clock('signs',t,index.signs,keys['mean'])
    keys['direct'] = clock('diagnostic-direct',t,projection,m,x)
    return keys


def build(bank,text,letters,stored,t):
    trace,objects = {},{}
    for name,source in [('Mean','mean'),('Sign','bits')]:
        with tree.charge(t,name):
            items = []
            for positions in bank:
                packet = stored[source][positions]
                items.append((index.build(packet),packet))
            objects[name] = items
        for k,i in zip(('layout','summary'),(0,1)):
            trace[name+'-'+k] = np.stack([z[0][i] for z in objects[name]])
    with tree.charge(t,'Rare'):
        objects['Rare'] = [rare_index.Rare(text[positions],letters) for positions in bank]
    trace['info'] = np.stack([obj.info for obj in objects['Rare']])
    return objects,trace


def retrieve(m,objects,queries,tag,t):
    """No bank membership labels, source number, trial index or future text."""
    trace = {}
    which = tag.split('+')[0]
    if which in ('Mean','Sign'):
        q = clock('project',t,projected,m,queries)
        trace.update(q)
        if which == 'Sign':
            x = trace['bits'] = clock('signs',t,index.signs,q['mean'])
        else:
            x = q['mean']
        final,steps = clock('tree',t,index.multiple,objects[which],x)
        trace.update({which+'-'+k:v for k,v in steps.items()})
    if 'Rare' in tag:
        other,usage = clock('rare',t,old.lexical_search,objects['Rare'],queries)
        trace.update(usage)
        if which=='Rare':
            final = other
        else:
            final = clock('merge',t,rare_index.mixed,final.reshape(-1,4),
                          other.reshape(-1,4)).reshape(final.shape)
    assert np.all(np.diff(np.sort(final,axis=-1),axis=-1)>0)
    return final,trace


def pilot_paths(m,objects,queries,choices):
    for k in ('Mean','Sign'):
        layout,keys = objects[k][0]
        ids = np.arange(16)
        for selected in (ids,np.roll(ids,1)):
            q = keys[selected]
            path,leaf,actual = index.search(layout,keys,q,128)
            eq(actual,index.scan(keys,q))
            eq(actual[:,0],selected)
            assert path.shape == (16,254) and leaf.shape == (16,384)
    rng = np.random.default_rng(3651)
    ix = np.stack([rng.permutation(256) for _ in range(2)])
    ix[:,128:] = ix[:,-1:]
    rows = np.arange(2)[:,None]
    changed = queries.reshape(2,256,96)[rows,ix].reshape(-1,96)
    for k in probe.METHODS:
        eq(retrieve(m,objects,changed,k,{})[0],choices[k]['final'][rows,ix])


def select(plan,m,lm,stored,records,letters,questions,pilot=False):
    n = plan['bank'].shape[1]
    times = {'build':{}}
    objects,trace = build(plan['bank'],records,letters,stored,times['build'])
    queries = questions[plan['query'].ravel()]
    selections = {}
    for tag in probe.METHODS:
        t = times[tag] = {}
        final,details = retrieve(m,objects,queries,tag,t)
        with tree.charge(t,'fetch'):
            row = old.probe.previous.gather(plan,final)
            candidates = records[row]
        observed = clock('price',t,old.price,lm,candidates,queries)
        reference = clock('reference',t,old.prior.reference_cost,lm,queries)
        decision = clock('guard',t,tree.price,observed,reference,n)
        selections[tag] = dict(final=final,observed=observed,**decision)
        for k,v in dict(**details,reference=reference).items():
            if k in trace:
                eq(v,trace[k])
            else:
                trace[k] = v
        if pilot:
            old.prior.audit352.refusal(observed,reference,n,decision)
            for j in range(4):
                eq(suffix.price(lm,candidates[:32,j],queries[:32]),observed[:32,j])
    if pilot:
        pilot_paths(m,objects,queries,selections)
    steps = 126 if pilot else 318
    for k in ('Mean','Sign'):
        assert trace[k+'-path'].shape==(2,len(questions),steps)
        assert trace[k+'-leaf'].shape==(2,len(questions),48)
    assert trace['used'][:,:,2].max() <= 16*(n-1).bit_length()
    return selections,trace,times


def transfer(m,paths,previous,flat=False):
    x = previous['windows'][previous['arrival'].ravel()[512:1536],:64].copy()
    q = projection(m,x.reshape(-1,16))
    original = q.reshape(-1,4,128) if flat else projected(m,x)['pieces']
    mean = original.mean(1,dtype='f8')
    direct = projection(m,x)
    src = paths[361]
    key = unpack(src/'Original.npz')
    examples = dict(query=(q,unpack(src/'query.npz')['query'][:4096]),
                    mean=(mean,key['keys'][:1024]),
                    direct=(direct,unpack(src/'Direct.npz')['keys'][:1024]))
    stats = {}
    for name,(new,ref) in examples.items():
        cosine = (index.unit(new)*index.unit(ref)).sum(1)
        stats[name] = dict(minimum=float(cosine.min()),changed=int((ref!=new).any(1).sum()))
    top = index.scan(mean,q)[:,0]
    archived = probe.archived_first(key['ids'],1024)
    assert archived.shape==top.shape==(4096,)
    stats['agreement'] = int((archived==top).sum())
    stats['hits'] = int((top==np.arange(4096)//4).sum())
    print('F361 bank',torch.cuda.get_device_name(next(m.parameters()).device),
          'flat' if flat else 'original',stats,flush=True)
    return stats


def compare_archive(m,paths,previous):
    stats = transfer(m,paths,previous)
    assert all(stats[key]['minimum']>=.999 for key in ('query','mean','direct'))
    assert stats['agreement']>=.99*4096
    return stats


def check_rare(src,packet,lm,letters):
    active,fill = old.panel.split(packet,False)
    plan = unpack(src/'bank-24576.npz')
    idx = plan['query'][0,:32]
    q,y = active[idx,160:256],active[idx,256:]
    x = np.vstack((active[:,:64],fill))[plan['bank'][0]]
    history = unpack(src/'choice-96-24576-Rare.npz')
    rank = rare_index.Rare(x,letters).batch(q)[0]
    eq(rank,history['final'][0,:32])
    obs = old.price(lm,x[rank],q)
    eq(obs,history['observed'][:32])
    taken = tree.price(obs,old.prior.reference_cost(lm,q),N)
    for k,v in taken.items():
        eq(v,history[k][:32])
    full = np.column_stack((x[rank[np.arange(32),taken['rank']]],q))
    got = old.conditional(lm,full,q,y,taken['accepted'])
    eq(got,unpack(src/'read-96-24576-Rare.npz')['guard'][:32])


def preflight(out,cfg,paths,previous,packet,lm,m,letters):
    old.audit360.qualify(paths[360],paths[257].parent.parent)
    cfg['transfer'] = compare_archive(m,paths,previous)
    check_rare(paths[360],packet,lm,letters)
    for pilot,n in [(False,N),(True,384)]:
        plan = old.panel.assignments(pilot)[n]
        old.probe.visibility(plan)
        if not pilot:
            for k,v in unpack(paths[360]/'bank-24576.npz').items():
                eq(plan[k],v)
    active,fill = old.panel.split(packet,True)
    q,y = active[:,160:256],active[:,256:]
    refs = old.references(lm,active,{})
    pilot = {k:float(v.mean()) for k,v in refs.items()}
    assert pilot==load(paths[360]/'setup.json')['pilot']
    assert min(pilot['suffix']-v for k,v in pilot.items() if k!='suffix')>=.02
    altered = np.column_stack((q[:32],(y[:32,:-1]+1)%10000))
    pred = suffix.scoring.predict(lm,None,None,writer.gpu(altered),writer.gpu(y[:32]))['cost']
    eq(pred[:,0],refs['suffix'][:32,0])
    assert not np.array_equal(pred[:,1:],refs['suffix'][:32,1:])
    records = np.vstack((active[:,:64],fill))
    decisions,trace,timing = select(plan,m,lm,writing(m,records,{}),records,letters,q,True)
    old.read(lm,plan,decisions,records,q,y,refs['suffix'],timing)
    print('Pilot',pilot,flush=True)
    counts = dict(archives=4,paired=1536,records=25344,keys=6144,prior=4096,rare=32,
                  opportunity=768,exact=32,damage=32,order=512,causal=32,paths=512,refusal=512,
                  thresholds=probe.check())
    cfg.update(pilot=pilot,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    check_frozen(cfg,lm,m)
    write(out/'setup.json',cfg)


def check_frozen(cfg,lm,m):
    assert base.state(m)==cfg['writer']
    assert writer.frozen((lm,))[0]==cfg['reader']


def older(src,g,kind,tag):
    return unpack(src/f'{kind}-{g}-24576-{tag}.npz')


def controls(src,g,plan,stored,trace,t):
    # Diagnostics only. All sparse choices have been bound before any full-bank scan.
    earlier = np.vstack((unpack(src/f'active-{g}.npz')['bits'],unpack(src/'fill.npz')['bits']))
    z = unpack(src/f'trace-{g}-24576.npz')
    eq(trace['used'],z['used'])
    eq(trace['reference'],z['reference'])
    combinations = dict(Direct=(stored['direct'],trace['mean']),Mean=(stored['mean'],trace['mean']),
                        Sign=(stored['bits'],trace['bits']),Grouped=(earlier,z['qs']))
    output = {}
    for kind,(keys,queries) in combinations.items():
        with tree.charge(t,kind):
            output[kind] = np.stack([index.scan(keys[j],q) for j,q in
                                 zip(plan['bank'],np.split(queries,2),strict=True)])
    return output


def join(main,filler):
    return {k:np.vstack((main[k],filler[k])) for k in ('mean','bits','direct')}


def check_equal(a,b):
    assert a.keys()==b.keys()
    for k,v in a.items():
        eq(v,b[k])


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify','diagnose')
    torch.set_float32_matmul_precision('highest')
    for device in (0,1):
        torch.cuda.set_per_process_memory_fraction(.30,device)
    cfg,paths,previous,packet,lm,m,letters = inputs(data,cache)
    if mode=='diagnose':
        # Reconstruct the first failed transfer check and isolate the batch-size effect.
        # This diagnostic never scores the F360 report and cannot admit a run.
        for device in (0,1):
            m.to(device)
            for flat in (True,False):
                transfer(m,paths,previous,flat)
        return
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        return preflight(out,cfg,paths,previous,packet,lm,m,letters)
    setup = load(out/'setup.json')
    assert all(v['value']==0 for v in setup.pop('observations'))
    assert setup.pop('pilot') and setup.pop('transfer') and setup==cfg
    verify = mode=='verify'
    raw,tables = {},{}
    def save(name,contents):
        raw[name] = suffix.reader.store(out,name,contents,verify)
    src = paths[360]
    plan = unpack(src/'bank-24576.npz')
    active,fill = old.panel.split(packet,False)
    questions,targets = active[:,160:256],active[:,256:]
    times = {'fill':{},'controls':{}}
    fillers = writing(m,fill,times['fill'])
    save('fill',fillers)
    all_keys,all_selections,all_traces = {},{},{}
    for g in GAPS:
        key = str(g)
        print('Starting gap',g,flush=True)
        q = old.panel.headers(active,g)
        t = {}
        a = writing(m,q,t)
        save('active-'+key,a)
        all_keys[g] = join(a,fillers)
        selections,trace,timing = select(plan,m,lm,all_keys[g],np.vstack((q,fill)),letters,questions)
        timing.update(active=t,diagnostic={})
        times[key] = timing
        check_equal(selections['Rare'],older(src,g,'choice','Rare'))
        for method,row in selections.items():
            save('choice-'+key+'-'+method,row)
        save('trace-'+key,trace)
        all_traces[g],all_selections[g] = trace,selections
        print('All sparse choices fixed at gap',g,flush=True)
    refs = old.references(lm,active,times['controls'])
    check_equal(refs,unpack(src/'references.npz'))
    save('references',refs)
    for g in GAPS:
        key = str(g)
        choices,trace,timing = all_selections[g],all_traces[g],times[key]
        records = np.vstack((old.panel.headers(active,g),fill))
        reads = old.read(lm,plan,choices,records,questions,targets,refs['suffix'],timing)
        check_equal(reads['Rare'],older(src,g,'read','Rare'))
        for method,row in reads.items():
            save('read-'+key+'-'+method,row)
        for method in probe.CACHED:
            choices[method] = older(src,g,'choice',method)
            reads[method] = older(src,g,'read',method)
        print('Conditional predictions done for gap',g,flush=True)
        full = controls(src,g,plan,all_keys[g],trace,timing['diagnostic'])
        save('full-'+key,full)
        tables[key] = probe.table(plan,choices,reads,old.same_refs(refs,g),full,trace['used'])
        print('Results',key,tables[key]['decision'],tables[key]['effects'],flush=True)
        print('Elapsed seconds',key,{k:timing[k]['total'] for k in probe.METHODS},flush=True)
    check_frozen(cfg,lm,m)
    size = {k:index.footprint(N,k=='Sign') for k in ('Mean','Sign')}
    result = dict(setup=digest(out/'setup.json'),raw=raw,conditions=tables,
                  footprint=size,decision=tables['96']['decision'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'timings.json',times)
        write(out/'scores.json',result)
    print('Primary',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
