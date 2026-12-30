"""F389. Independent rolling bank replays with fixed search keys, reader and acceptance rules."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit389 as audit
import rare_index
import streambank_plan as panel
import streambank_probe as probe
import subword_confirm as prior
from subword_common import bind,digest,load,observations,write

SPEC = panel.SPEC
CODE = sorted(set(prior.CODE)|{'streambank_plan','streambank_probe','subword_streambank',
                                  'audit389','test_subword_streambank'})
clock = prior.clock
width = prior.width
eq = np.testing.assert_array_equal


def inputs(data,cache):
    folder = data/'exp_00386/001_confirm'
    saved = panel.archive(folder)
    p,x,_,_,lm,m,initial,letters = prior.inputs(folder,data,cache)
    assert all(saved[k]==v for k,v in x.items())
    p[386] = folder
    cfg = bind(p[257],SPEC,CODE)
    cfg.update(f386=panel.F386,rules=saved['rules'],frozen=saved['frozen'])
    return p,cfg,lm,m,initial,letters


def references(active,meta,frame,rotation,lm,t):
    current,truth = panel.references(active,meta,frame['query'].ravel(),rotation)
    y,q = current[:,256:],current[:,160:256]
    context = dict(suffix=q,located=np.column_stack((truth,q)),full=current[:,:256])
    return {k:clock(k,t,prior.prior.old.story,lm,v,y)['cost'] for k,v in context.items()}


def pad512(x):
    return np.pad(x,((0,-len(x)%512),(0,0)),mode='edge')


def encode(model,x):
    # Every live key gets the same projection batch shape. Trim padding before use.
    return width.encode(model,pad512(x))[:len(x)]


def retrieval(x,q,frame,letters,m,initial,t):
    with width.tree.charge(t['static'],'pad'):
        padded = pad512(x)
    trees,lexical,trace = width.build(m,padded,frame,letters,t['static'])
    trace['keys'] = trace['keys'][:len(x)]
    vectors = clock('query',t,encode,m,q)
    rank,which = clock('tree',t,width.learned,trees,vectors,'W64')
    rare,used = clock('lexical',t,prior.prior.lexical_search,lexical,q)
    trace.update(tree=rank,q=vectors,rare=rare,**which,**used)
    trace['initial'] = clock('initial-store',t['static'],encode,initial,x)
    trace['initial-q'] = clock('initial-query',t,encode,initial,q)
    return trace


def qualify(frame,x,q,trace,m,letters):
    a = frame['bank'][0]
    keys = trace['keys'][a]
    layout = trace['layout'][0],trace['summary'][0]
    for ix in [np.arange(16),np.roll(np.arange(16),1)]:
        ranked = width.index.search(layout,keys,keys[ix],128)[2]
        eq(ranked,width.index.scan(keys,keys[ix]))
        eq(ranked[:,0],ix)
    bank = x[a]
    lexical = rare_index.Rare(bank,letters)
    best,usage = lexical.batch(bank[:16])
    expected,work,_ = audit.audit360.lexical(bank,bank[:16],letters)
    eq(best,expected)
    eq(usage,work)
    eq(best[:,0],np.arange(16))
    ix = np.r_[np.arange(31,-1,-1),np.repeat(0,32)]
    changed = encode(m,q[ix])
    eq(width.index.search(layout,keys,changed,64)[2],trace['tree'][0,ix])
    eq(lexical.batch(q[ix])[0],trace['rare'][0,ix])


def archived(p,lm,m,initial,letters,rules):
    """Repeat both banks' first 256 trials at the original addresses."""
    source = p[386]
    original = prior.unpack(source/'panel.npz')
    active = original['active'][256:]
    x = np.vstack((active[:,:64],original['fill'][256:]))
    plan = prior.unpack(source/'bank.npz')
    plan['query'] = plan['query'][:,:256].copy()
    query = plan['query'].ravel()
    q = active[query,160:256]
    t = {'static':{}}
    trace = prior.retrieval(x,q,plan,letters,m,initial,t,False)
    ix = np.r_[0:256,3840:4096]
    with np.load(source/'trace.npz') as f:
        for key in ('tree','rare','W64-path','W64-leaf'):
            eq(trace[key],f[key][:,:256])
        small = np.r_[0:32,256:288]
        for k,model in [('q',m),('initial-q',initial)]:
            eq(trace[k],f[k][ix])
            eq(trace[k][small],encode(model,q[small]))
            subset = width.encode(model,q[small])
            print('64 vs 512 key coordinate mismatches',k,int((subset!=trace[k][small]).sum()),flush=True)
    decisions = prior.select(lm,x,q,plan,trace,rules,t,False)
    with np.load(source/'references.npz') as f:
        base = f['suffix'][query]
    reads = prior.read(lm,x,q,active[query,256:],plan,trace,decisions,base,t)
    for tag,choice in decisions.items():
        original = prior.unpack(source/('choice-'+tag+'.npz'))
        for key,value in choice.items():
            eq(value,original[key][ix])
        if tag in reads:
            previous = prior.unpack(source/('read-'+tag+'.npz'))
            for key,value in reads[tag].items():
                eq(value,previous[key][ix])
    print('Repeated F386 paths, costs and choices on both banks',flush=True)


def play_wave(panel_data,meta,frame,rotation,wave,models,letters,rules,pilot,t,save):
    active,fill = panel_data
    lm,m,initial = models
    t.update(static={},references={})
    x,q = clock('materialize',t,panel.materialize,active,fill,meta,frame,rotation)
    # Local addresses are enough. No query identifiers, timestamps or source flags reach search.
    layout = dict(bank=frame['bank'],query=np.zeros_like(frame['query']))
    trace = retrieval(x,q,layout,letters,m,initial,t)
    check = pilot and rotation==0 and wave==0
    if check:
        qualify(layout,x,q,trace,m,letters)
    budget = prior.probe.paths(layout,trace)
    choices = prior.select(lm,x,q,layout,trace,rules,t,check)
    name = f'r{rotation}-w{wave}'
    packet = {**frame,**trace}
    for k,fields in choices.items():
        packet.update({k+'-'+a:v for a,v in fields.items()})
    save(name+'-choices',packet)
    # Commit all choices in this wave before computing any continuation losses.
    order = frame['query'].ravel()
    refs = references(active,meta,frame,rotation,lm,t['references'])
    if check:
        width.causality(lm,active[order],refs)
    reads = prior.read(lm,x,q,active[order,256:],layout,trace,choices,refs['suffix'],t)
    results = dict(refs)
    for k,fields in reads.items():
        results.update({k+'-'+a:v for a,v in fields.items()})
    save(name+'-reads',results)
    return budget,probe.outcomes(meta,frame,trace,choices,reads,refs,rotation,wave)


def play_rotation(active,fill,models,letters,cfg,rotation,pilot,save):
    """Reconstruct the schedule from scratch and retain only completed outcomes."""
    meta,frames = panel.schedule(pilot)
    history = []
    for wave,frame in enumerate(frames):
        timing = {}
        budget,(rows,counts) = play_wave((active,fill),meta,frame,rotation,wave,models,
                                         letters,cfg['rules'],pilot,timing,save)
        print('Completed rotation',rotation,'wave',wave,'questions',len(rows['id']),flush=True)
        history.append((rows,counts,budget,timing))
    assert cfg['frozen']==width.old.writer.frozen(models)
    return history


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    p,cfg,lm,m,initial,letters = inputs(data,cache)
    pilot = mode=='preflight'
    if pilot:
        out.mkdir(exist_ok=True,parents=True)
        archived(p,lm,m,initial,letters,cfg['rules'])
        qualified = audit.qualify(p)
    else:
        setup = load(out/'setup.json')
        assert setup.pop('qualification') and setup.pop('pilot')
        assert all(v['value']==0 for v in setup.pop('observations')) and setup==cfg
    raw = {}
    def save(k,values):
        if not pilot:
            raw[k] = width.old.reader.store(out,k,values,mode=='verify')
    active,fill,ids = panel.sources(p,pilot)
    save('schedule',dict(meta=panel.schedule(pilot)[0],distractors=ids))
    history = []
    for rotation in range(3):
        history.extend(play_rotation(active,fill,(lm,m,initial),letters,cfg,rotation,pilot,save))
    rows,counts,budgets,timing = zip(*history,strict=True)
    table = probe.table(rows,len(active))
    save('table',table)
    if pilot:
        costs = {k:table[k].mean(1).tolist() for k in ('suffix','located','full')}
        failures = sum(a-max(b,c)<.02 for a,b,c in zip(costs['suffix'],costs['located'],costs['full'],strict=True))
        gates = dict(archives=2,stories=46848,pilots=736,schedule=36,paired=11520,prior=512,
                     opportunity=768,exact=16,damage=16,order=32,causality=32,price=32,cost=1536,
                     decision=probe.tests())
        results = {k:(failures if k=='opportunity' else 0,v) for k,v in gates.items()}
        cfg.update(pilot=costs,qualification=qualified,observations=observations(SPEC,results))
        write(out/'setup.json',cfg)
        print('Pilot',costs,flush=True)
        assert not failures
        return
    scores = probe.summarize(table,counts,list(budgets))
    scores.update(raw=raw,setup=digest(out/'setup.json'))
    if mode=='run':
        write(out/'timings.json',timing)
        write(out/'scores.json',scores)
    else:
        assert scores==load(out/'scores.json')
        write(out/'verified.json',scores)
    print('Primary',scores['decision'],flush=True)
    for k,v in scores['gaps'].items():
        print('Gap',k,v['status'],v['effects']['Two'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
