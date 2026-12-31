"""F472. Literal evidence within the fixed F467 Even shortlist."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import lexvote_index as index
import lexvote_probe as probe
import subword_depthbudget as prior
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00460-subword-lexvote.json'
PIN = '83fe3f74961dc65e5138e226ab9906bae57d604ad3aa17c1355aec1b011d1353'
CODE = sorted(set(prior.CODE)|{'rare_index','lexvote_index','lexvote_probe','subword_lexvote',
                               'test_subword_lexvote','audit472'})
eq = np.testing.assert_array_equal
read,restore = prior.read,prior.restore
original = prior.prior


def inputs(root):
    previous,paths,panels,fixed,models = prior.inputs(root)
    src = root/'exp_00467/001_depthbudget'
    assert digest(src/'verified.json')==PIN
    result = load(src/'verified.json')
    assert result==load(src/'scores.json') and result['setup']==digest(src/'setup.json')
    assert result['timing_sha']==digest(src/'timings.json')
    for k,h in result['raw'].items():
        assert digest(src/(k+'.npz'))==h
    old = load(src/'setup.json')
    assert all(old[k]==v for k,v in previous.items())
    corpus = root/'exp_00257/001_corpus'
    vocab = [bytes.fromhex(s) for s in load(corpus/'pieces.json')]
    letters = index.rare_index.alphabet(vocab)
    eq(letters,models[1].letters.cpu().numpy())
    base = bind(corpus,SPEC,CODE)
    base.update(f467=PIN,rule=old['rule'],frozen=old['frozen'],letters=fingerprint(np.asarray(letters)))
    return base,paths,panels,fixed,models,src,letters


def reference(src,p,wave):
    return read(src/f'{p}-paired{wave}.npz')


def qualify_route(parent,p,b,wave,even,key,v,ids):
    ref = prior.anchor(parent,p,b,wave)
    tree = prior.index.layers(wave,ref['summary'])
    path,seen,top = prior.index.search(wave,'Even',tree,ref['order'],key,v[ids])
    assert fingerprint(restore(path,ids,len(v)))==even['path'].item()
    eq(restore(seen,ids,len(v)),even['visited'],strict=True)
    eq(restore(top,ids,len(v)),even['final'],strict=True)


def timed(row,k,func,*args):
    start = perf_counter()
    result = func(*args)
    row[k] = perf_counter()-start
    return result


def run_bank(p,b,paths,panels,fixed,models,src,letters,rule,mode,save):
    lm = models[0]
    packet = panels[p]
    x,q,ask,key,v = prior.bank(paths[p],fixed,p,packet,b)
    ids = original.panel.order(len(q),mode=='verify')
    preflight = mode=='preflight'
    names = ('Even',) if preflight else index.ARMS
    times,work,shorts,choices,records = {},{},{},{},{}
    counter = index.Frequencies(letters)
    tag = p+f'-b{b}-'
    for wave in probe.STOPS:
        n = wave*probe.BLOCK
        prefix = tag+str(wave)+'-'
        even = read(src/(prefix+'Even.npz'))
        if preflight:
            qualify_route(paths[p],p,b,wave,even,key,v,ids)
        t = times[str(wave)] = {}
        seen = even['visited'][ids]
        assert seen.min()>=0 and seen.max()<n
        short = timed(t,'sort',index.shortlist,key[:n],v[ids],seen)
        shorts[wave] = restore(short,ids,len(q))
        eq(shorts[wave][:,:2],even['final'],strict=True)
        if not preflight:
            start = perf_counter()
            for row in x[counter.n:n]:
                counter.append(row)
            t['extend'] = perf_counter()-start
            assert counter.n==n
            f = timed(t,'lookup',counter.lookup,x[:n],q[ids],short)
            work[str(wave)] = dict(space=counter.space(),cost=index.work(f))
            save(prefix+'features',dict(short=shorts[wave],df=counter.snapshot(),
                                         **{k:restore(a,ids,len(q)) for k,a in f.items()}))
        else:
            f = None
        for k in names:
            final = timed(t,k,index.decide,k,short,q[ids],f)
            choice = original.pricing.price(lm,x[:n],q[ids],final,rule)
            record = {field:restore(arr,ids,len(q)) for field,arr in choice.items()}
            if k=='Even':
                for field,a in record.items():
                    eq(a,even[field],strict=True)
            save(prefix+k,record)
            choices[wave,k] = choice
            records[wave,k] = dict(visited=even['visited'],**record)
        print('Finalists and prices sealed',p,b,wave,flush=True)
    known,target,y = prior.release(packet,p,ask,b)
    eq(x[y[y>=0]],known[y>=0,:128])
    eq(known[:,128:],q)
    assert set(map(bytes,known[y<0,64:128])).isdisjoint(map(bytes,x[:,64:128]))
    recent = original.reader.story(lm,q[ids],target[ids])['cost']
    located = original.reader.story(lm,known[ids],target[ids])['cost']
    common = dict(recent=restore(recent,ids,len(q)),located=restore(located,ids,len(q)))
    steps = {}
    for wave in probe.STOPS:
        n = wave*probe.BLOCK
        rows = dict(asked=ask,source=y,recent=common['recent'].mean(1),located=common['located'].mean(1))
        short = shorts[wave]
        rows['place'] = probe.position(short,y)
        cost = common.copy()
        prefix = tag+str(wave)+'-'
        for k in names:
            choice = choices[wave,k]
            r = records[wave,k]
            eq(r['final'][:,0],short[:,0])
            rows[k+'-slot'] = probe.position(short,r['final'][:,1])
            assert (rows[k+'-slot']>=2).all()
            pred = original.reader.predict(lm,x[:n],q[ids],target[ids],recent,choice,{})
            for field,a in zip(('full','mix'),pred,strict=True):
                cost[k+'-'+field] = restore(a,ids,len(q))
            original.prior.score_one(rows,k,y,n,r,cost)
        gold = read(src/(prefix+'read.npz'))
        for k in ('recent','located','Even-full','Even-mix'):
            eq(cost[k],gold[k],strict=True)
        save(prefix+'read',cost)
        steps[wave] = rows
        print('Matched all original predictions',p,b,wave,flush=True)
    return steps,times,work


def qualify(out,base,paths,panels,fixed,models,src,letters):
    from test_subword_lexvote import Controls
    test = Controls()
    test.test_events()
    test.test_choices()
    test.test_aggregation()
    test.test_limits()
    test.test_cost()
    pilot = original.pilot(models[0],panels['F460']['pilot'])
    assert pilot==load(src/'setup.json')['pilot']
    total,found = 0,0
    for p in probe.PANELS:
        banks = [run_bank(p,b,paths,panels,fixed,models,src,letters,base['rule'],
                          'preflight',lambda *a:None)[0] for b in (0,1)]
        for wave in probe.STOPS:
            truth = reference(src,p,wave)
            rows = [r[wave] for r in banks]
            check = [{k:v for k,v in r.items() if k in truth} for r in rows]
            # This helper compares with the corresponding parent naming.
            orig = prior.reference(paths[p],p,wave)
            prior.check_pair(check,orig,p,wave)
            total += truth['source'].shape[1]
            if wave==64:
                ids = np.concatenate([r['asked'] for r in rows])
                y = np.concatenate([r['source'] for r in rows])
                ix = np.flatnonzero(y>=0)
                ix = ix[np.argsort(ids[ix])]
                eq(ids[ix],truth['asked'][0])
                ranks = truth['rank'][0]
                take = (ranks>=3)&(ranks<=16)&truth['Even-reached'][0]&~truth['Even-covered'][0]
                picked = np.concatenate([r['place'] for r in rows])[ix][take]
                assert ((picked>=3)&(picked<=16)).all()
                assert len(picked)==(274 if p=='F460' else 199)
                found += len(picked)
                print('Confirmed shortlist opportunities',p,len(picked),flush=True)
    counts = dict(archive=3,support=total,shortlist=found,even=8,pilot=96,features=6,
                  policies=7,synthetic=4,copies=2,limits=6)
    assert original.pricing.frozen(models)==base['frozen']
    base.update(pilot=pilot,observations=observations(SPEC,{k:(0,n) for k,n in counts.items()}))
    return write(out/'setup.json',base)


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    base,paths,panels,fixed,models,src,letters = inputs(root)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return qualify(out,base,paths,panels,fixed,models,src,letters)
    setup = out/'setup.json'
    cfg = load(setup)
    assert cfg.pop('pilot')==load(src/'setup.json')['pilot']
    assert all(r['value']==0 for r in cfg.pop('observations')) and cfg==base
    verify = mode=='verify'
    x,raw,timing,work = {},{},{},{}
    def save(tag,arrays):
        raw[tag] = store(out,tag,arrays,verify)[0]
    for p in probe.PANELS:
        banks = []
        timing[p],work[p],x[p] = [],[],{}
        for b in (0,1):
            rows,clock,cost = run_bank(p,b,paths,panels,fixed,models,src,letters,base['rule'],mode,save)
            banks.append(rows)
            timing[p].append(clock)
            work[p].append(cost)
            assert original.pricing.frozen(models)==base['frozen']
        for wave in probe.STOPS:
            truth = reference(src,p,wave)
            table = probe.pair([r[wave] for r in banks],truth,wave)
            save(p+'-paired'+str(wave),table)
            x[p][str(wave)] = probe.assess(table,p,wave)
    path = out/'timings.json'
    if not verify:
        write(path,timing)
    else:
        # Different padded copies have identical forecasts but can have
        # different counts of lexical hits. Replay saved costs separately.
        original_work = load(out/'scores.json')['work']
        for p in work:
            for bank,old in zip(work[p],original_work[p],strict=True):
                for w in ('56','64'):
                    assert bank[w]['space']==old[w]['space']
                    assert bank[w]['cost']['queries']==old[w]['cost']['queries']
        work = original_work
    x.update(raw=raw,setup=digest(setup),timing_sha=digest(path),work=work,
             timing=probe.clock(load(path)),decision=probe.decision(x))
    if verify:
        assert x==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),x)
    print('Literal vote',x['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
