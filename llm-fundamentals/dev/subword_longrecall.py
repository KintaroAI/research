"""F360. Compare bounded lexical probes and grouped sign search under the F352 decision."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit360
import longrecall_panel as panel
import longrecall_probe as probe
import rare_index
import storybank_index as tree
import subword_storybank as prior
import subword_suffix as old
from subword_common import bind, digest, load, observations, write

MODULES = sorted(set(prior.MODULES) | set(panel.code()) |
                 {'audit360','longrecall_probe','rare_index','subword_longrecall','test_subword_longrecall'})
eq = np.testing.assert_array_equal
clock = old.clock


def inputs(out,data,cache):
    source = load(out/'source.json')
    assert source['code'] == panel.code() and source['spec'] == digest(panel.SPEC)
    for name,ext in [('panel','.npz'),('rows','.json')]:
        assert source[name] == digest(out/(name+ext))
    cfg, previous, lm, models, pieces, centers = prior.inputs(data,cache)
    f352 = audit360.bound(data)
    assert cfg['frozen'] == f352['frozen']
    paths = panel.previous.recent.paths(data)
    record = bind(paths[257],panel.SPEC,MODULES)
    record.update(f352=audit360.F352,source=digest(out/'source.json'),
                  frozen=cfg['frozen'],parameters=cfg['parameters'])
    packet = prior.unpack(out/'panel.npz')
    return record,previous,packet,lm,models,rare_index.alphabet(pieces),centers


def previous_checks(data, packet, lm, models, centers):
    path = data/'exp_00352/001_storybank'
    records, queries, targets = prior.texts(packet,False)
    ranking = prior.unpack(path/'384-ranking.npz')
    raw = prior.unpack(path/'keys.npz')
    new, _, _ = prior.features(models,records[:256],queries[:256],centers,{})
    for k,v in new.items():
        eq(v,raw[k][:len(v)])
    bank = ranking['bank'][0]
    trial = ranking['query'][0,:32]
    packet = raw['ps'][bank]
    actual = tree.search(tree.build(packet,'Grouped'),packet,raw['qs'][trial])[2]
    eq(actual,ranking['Grouped'][0,:32])
    conditional = prior.unpack(path/'384-Grouped-choice.npz')
    prices = np.stack([old.price(lm,records[bank[k]],queries[trial]) for k in actual.T],axis=1)
    eq(prices,conditional['observed'][:32])
    selected = tree.price(prices,prior.reference_cost(lm,queries[trial]),384)
    for k,v in selected.items():
        eq(v,conditional[k][:32])
    chosen = bank[actual[np.arange(32),selected['rank']]]
    history = np.column_stack((records[chosen],queries[trial]))
    eq(old.story(lm,history,targets[trial])['cost'],
       prior.unpack(path/'384-Grouped-read.npz')['priced'][:32])
    return len(trial)


def stored(models,ids,center):
    wire, _, bits = old.index(models,ids,center,1)
    return dict(wire=wire,bits=bits)


def query_keys(models,queries,center):
    wire, _, bits = old.index(models,queries.reshape(-1,16),center,6)
    return dict(query=wire,qs=bits)


def build(records,bits,letters,plan,timing):
    grouped,lexical = [],[]
    for j,bank in enumerate(plan['bank']):
        with tree.charge(timing,'build-grouped'):
            packet = bits[bank].copy()
            grouped.append((tree.build(packet,'Grouped'),packet))
        with tree.charge(timing,'build-rare'):
            lexical.append(rare_index.Rare(records[bank],letters))
    trace = dict(layout=np.stack([t[0][0] for t in grouped]),
                 summary=np.stack([t[0][1] for t in grouped]),
                 info=np.stack([t.info for t in lexical]))
    return grouped,lexical,trace


def tree_search(grouped,qs):
    packets = qs.reshape(2,-1,48)
    results = [tree.search(index,keys,q) for (index,keys),q in zip(grouped,packets,strict=True)]
    path,leaf,final = [np.stack(z) for z in zip(*results,strict=True)]
    return final,dict(path=path,leaf=leaf)


def lexical_search(lexical,queries):
    parts = queries.reshape(2,-1,96)
    answers = [index.batch(q) for index,q in zip(lexical,parts,strict=True)]
    final,used = [np.stack(z) for z in zip(*answers,strict=True)]
    return final,dict(used=used)


def retrieve(models,center,queries,grouped,lexical,tag,timing):
    """The query path sees neither support nor source IDs. Mixed pays for both searches."""
    trace = {}
    if tag in ('Grouped','Mixed'):
        keys = clock('query-encoder',timing,query_keys,models,queries,center)
        a,details = clock('search-grouped',timing,tree_search,grouped,keys['qs'])
        trace.update(**details,**keys)
        final = a
    if tag in ('Rare','Mixed'):
        b,details = clock('search-rare',timing,lexical_search,lexical,queries)
        trace.update(**details)
        final = b
    if tag == 'Mixed':
        final = clock('merge',timing,rare_index.mixed,a.reshape(-1,4),b.reshape(-1,4)).reshape(a.shape)
    assert np.all(np.diff(np.sort(final,axis=-1),axis=-1)>0)
    return final,trace


def price(lm,past,query):
    return old.price(lm,past.reshape(-1,64),np.repeat(query,4,axis=0)).reshape(len(query),4,96)


def select(plan,models,lm,center,records,bits,letters,queries,check):
    timing = {'static':{}}
    grouped,lexical,trace = build(records,bits,letters,plan,timing['static'])
    seen = queries[plan['query'].ravel()]
    choices = {}
    n = plan['bank'].shape[1]
    for tag in probe.METHODS:
        t = timing[tag] = {}
        final,meta = retrieve(models,center,seen,grouped,lexical,tag,t)
        if tag == 'Mixed':
            for k,x in meta.items():
                eq(trace[k],x)
        else:
            trace.update(meta)
        with tree.charge(t,'fetch'):
            addresses = probe.previous.gather(plan,final)
            candidates = records[addresses]
        observed = clock('price',t,price,lm,candidates,seen)
        reference = clock('reference',t,prior.reference_cost,lm,seen)
        decision = clock('guard',t,tree.price,observed,reference,n)
        if 'reference' in trace:
            eq(reference,trace['reference'])
        else:
            trace['reference'] = reference
        choices[tag] = dict(final=final,observed=observed,**decision)
        if check:
            # Independently align each candidate with its own suffix before measuring.
            for j in range(4):
                eq(old.price(lm,candidates[:32,j],seen[:32]),observed[:32,j])
            prior.audit352.refusal(observed,reference,n,decision)
    if check:
        check_anonymous(models,center,seen,grouped,lexical,choices)
    return choices,trace,timing


def check_anonymous(models,center,seen,grouped,lexical,choices):
    # Scramble anonymous rows within each bank. Retain just one distinct query in the
    # second half to check that changing unrelated rows does not influence a decision.
    rng = np.random.default_rng(3607)
    ix = np.stack([rng.permutation(len(seen)//2) for _ in range(2)])
    ix[:,ix.shape[1]//2:] = ix[:,-1:]
    bank = np.arange(2)[:,None]
    subset = seen.reshape(2,-1,96)[bank,ix].reshape(-1,96)
    for tag in probe.METHODS:
        rerun = retrieve(models,center,subset,grouped,lexical,tag,{})[0]
        eq(rerun,choices[tag]['final'][bank,ix])


def conditional(lm,histories,queries,targets,mask):
    """Physically perform exactly one kind of read per row, padding only final minibatches."""
    costs = np.empty((len(queries),32),dtype='f8')
    for use,context in ((True,histories),(False,queries)):
        positions = np.flatnonzero(mask==use)
        if not len(positions):
            continue
        padded = np.pad(positions,(0,-len(positions)%32),mode='edge')
        out = old.story(lm,context[padded],targets[padded])
        costs[positions] = out['cost'][:len(positions)]
    return costs


def read(lm,plan,choices,records,queries,targets,suffix,timing):
    order = plan['query'].ravel()
    x,y = queries[order],targets[order]
    rows = np.arange(len(x))
    values = {}
    for tag,decision in choices.items():
        t = timing[tag]
        with tree.charge(t,'pack'):
            ids = probe.previous.gather(plan,decision['final'])
            priced = np.column_stack((records[ids[rows,decision['rank']]],x))
        direct = clock('conditional',t,conditional,lm,priced,x,y,decision['accepted'])
        # Also score the unguarded actions on every case, outside the deployment timers.
        first = np.column_stack((records[ids[:,0]],x))
        a = clock('control-first',t,old.story,lm,first,y)['cost']
        b = clock('control-price',t,old.story,lm,priced,y)['cost']
        eq(direct,np.where(decision['accepted'][:,None],b,suffix[order]))
        values[tag] = dict(first=a,priced=b,guard=direct)
        t['total'] = sum(v for k,v in t.items() if not k.startswith('control-'))
    return values


def references(lm,active,timing):
    x,y = active[:,160:256],active[:,256:]
    result = {}
    for name,history in [('suffix',x),('full',active[:,:256])]:
        result[name] = clock(name,timing,old.story,lm,history,y)['cost']
    for gap in panel.GAPS:
        joined = np.column_stack((panel.headers(active,gap),x))
        name = 'located-'+str(gap)
        result[name] = clock(name,timing,old.story,lm,joined,y)['cost']
    return result


def same_refs(refs,gap):
    return dict(suffix=refs['suffix'], full=refs['full'], located=refs['located-'+str(gap)])


def admission(cfg,out,data,previous,packet,lm,models,letters,centers,qualification):
    matched = previous_checks(data,previous,lm,models,centers)
    for plan in panel.assignments(False).values():
        probe.visibility(plan)
    plan = panel.assignments(True)[384]
    probe.visibility(plan)
    active, filler = panel.split(packet,True)
    q, y = active[:,160:256], active[:,256:]
    refs = references(lm,active,{})
    pilot = {k:float(v.mean()) for k,v in refs.items()}
    print('Pilot bits over 256 fresh continuations',pilot,flush=True)
    short = pilot['suffix']
    fail = int(any(short-v < .02 for k,v in pilot.items() if k!='suffix'))
    # Perturb all future input positions, preserving context and original target labels.
    full = active[:32,:-1].copy()
    full[:,256:] = (full[:,256:]+1)%10000
    altered = old.scoring.predict(lm,None,None,old.old.gpu(full),old.old.gpu(y[:32]))['cost']
    eq(altered[:,0],refs['full'][:32,0])
    assert not np.array_equal(altered[:,1:],refs['full'][:32,1:])
    records = np.vstack([panel.headers(active,96),filler])
    keys = stored(models,records,centers[0])
    bits = keys['bits']
    bank = plan['bank'][0]
    index = tree.build(bits[bank],'Grouped')
    frames = bits[bank]
    for z in (frames[:16],np.roll(frames[:16],1,axis=0)):
        exact = tree.search(index,frames,z,128)[2]
        eq(exact,tree.exact(tree.directions(frames),tree.directions(z)))
    eq(exact[:,0],np.roll(np.arange(16),1))
    x = records[bank]
    rare = rare_index.Rare(x,letters)
    assert len(rare.df) and rare.cap == 9
    # Compare the first sixteen searches to an independent document scan.
    sparse, usage = rare.batch(x[:16])
    direct, usage2, _ = audit360.lexical(x,x[:16],letters)
    eq(sparse,direct)
    eq(usage,usage2)
    eq(sparse[:,0],np.arange(16))
    choices,trace,timing = select(plan,models,lm,centers[1],records,bits,letters,q,True)
    assert trace['path'].shape == (2,256,126) and trace['leaf'].shape == (2,256,48)
    assert trace['used'][:,:,2].max() <= 144
    actual = read(lm,plan,choices,records,q,y,refs['suffix'],timing)
    assert len(actual) == 3
    counts = dict(archives=(0,4),pilots=(0,512),report=(0,25344),paired=(0,1536),
                  opportunity=(fail,1024),prior=(0,matched),exact=(0,16),damage=(0,16),
                  order=(0,512),causal=(0,32),paths=(0,512),refusal=(0,512),
                  thresholds=(0,probe.checks()))
    cfg.update(pilot=pilot,qualification=qualification,observations=observations(panel.SPEC,counts))
    assert cfg['frozen'] == old.old.frozen((lm,*models))
    write(out/'setup.json',cfg)


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    if mode == 'preflight':
        qualified = audit360.qualify(out,data)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.30)
    cfg,previous,packet,lm,models,letters,centers = inputs(out,data,cache)
    if mode == 'preflight':
        return admission(cfg,out,data,previous,packet,lm,models,letters,centers,qualified)
    setup = load(out/'setup.json')
    assert all(v['value']==0 for v in setup.pop('observations'))
    pilot = setup.pop('pilot')
    assert min(pilot['suffix']-v for k,v in pilot.items() if k!='suffix') >= .02
    assert setup.pop('qualification') and cfg == setup
    verify = mode == 'verify'
    hashes, tables = {}, {}
    times = {'keys':{},'controls':{}}

    def save(tag,fields):
        hashes[tag] = old.reader.store(out,tag,fields,verify)
    active,filler = panel.split(packet,False)
    q,y = active[:,160:256].copy(),active[:,256:].copy()
    other = clock('fill',times['keys'],stored,models,filler,centers[0])
    save('fill',other)
    plans = panel.assignments(False)
    for n,plan in plans.items():
        save('bank-'+str(n),plan)
    for g in panel.GAPS:
        print('Encoding gap',g,flush=True)
        record = panel.headers(active,g)
        main_keys = clock(str(g),times['keys'],stored,models,record,centers[0])
        save('active-'+str(g),main_keys)
        records = np.vstack((record,filler))
        bits = np.vstack((main_keys['bits'],other['bits']))
        for n,plan in plans.items():
            k = str(g)+'-'+str(n)
            choices,trace,times[k] = select(plan,models,lm,centers[1],records,bits,letters,q,False)
            save('trace-'+k,trace)
            for method,chosen in choices.items():
                save('choice-'+k+'-'+method,chosen)
            print('Selections bound',k,times[k]['static'],flush=True)
    # All three policies in all conditions are now fixed. Only now score the targets.
    refs = references(lm,active,times['controls'])
    save('references',refs)
    for g in panel.GAPS:
        records = np.vstack((panel.headers(active,g),filler))
        for n,plan in plans.items():
            k = str(g)+'-'+str(n)
            choices = {method:prior.unpack(out/('choice-'+k+'-'+method+'.npz'))
                       for method in probe.METHODS}
            trace = prior.unpack(out/('trace-'+k+'.npz'))
            costs = read(lm,plan,choices,records,q,y,refs['suffix'],times[k])
            for method,value in costs.items():
                save('read-'+k+'-'+method,value)
            tables[k] = probe.evaluate(n,plan,choices,costs,same_refs(refs,g),trace)
            print(k,tables[k]['decision'],tables[k]['effects'],flush=True)
            print('Deployment seconds',k,{m:times[k][m]['total'] for m in probe.METHODS})
    result = dict(setup=digest(out/'setup.json'),raw=hashes,conditions=tables,
                  decision=tables['96-24576']['decision'])
    assert cfg['frozen'] == old.old.frozen((lm,*models))
    print('Primary',result['decision'])
    if verify:
        assert result == load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'timings.json',times)
        write(out/'scores.json',result)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
