"""F542. Decide whether to price retrieved text from preceding unlabelled scores."""
from pathlib import Path
import sys

import numpy as np
import torch

import lexbank_index as index
import recsa_calibration_data as data
import recsa_calibration_stats as stats
import recsa_selective_gate as gate
import recsa_stream_read as reader
from recsa_selective import close, weights
from recsa_utility import save
from recsa_utility_data import archive
from recsa_utility_model import issued
from subword_common import digest, fingerprint, load, observations, write

eq = np.testing.assert_array_equal


def retrieve(bank, q, key, v, letters):
    tree,_ = index.folded(bank,key)
    groups = [index.shortlist(tree,v[i:i+128]) for i in range(0,len(v),128)]
    visited = np.vstack([row['visited'] for row in groups])
    short = np.vstack([row['short'] for row in groups])
    posting = index.Posting(bank,letters)
    rare = posting.batch(q)
    pool = rare['pool'][:,:16]
    finalists = index.decide('RareKeys',q,None,None,pool,key,v)
    return dict(Even=short[:,:2],RareKeys=finalists,visited=visited,pool=pool,
                work=rare['work'],key=key,v=v)


def score(q, records, similarity, tables, fit):
    # No addresses, labels, stream history, prices or outcomes.
    a = gate.evidence(q,gate.prompt(q,tables),records,similarity,tables)
    values = [gate.evaluate({k:fit[name+'-'+k] for k in ('b','mean','sd')},a)
              for name in ('After','Address')]
    return a,np.column_stack([*values,similarity.max(1)])


def fixed(fit):
    return np.array([fit[name+'-cuts'][1] for name in stats.SCORES])


def anchors(paths,tables,fit):
    panel = archive(paths[478],'sources')
    old = data.arrays(paths[537]/'478-choices.npz')
    saved = {}
    for b in (0,1):
        x = data.panel.material(panel,b)
        q = panel['active'][panel['ask'][b],224:320]
        trace = archive(paths[478],f'b{b}-keys','key','v')
        for name in stats.SELECTORS:
            ids = archive(paths[478],f'b{b}-'+name,'final')['final']
            sims = reader.cosine(trace['key'][ids],trace['v'])
            features,values = score(q,x[ids],sims,tables,fit)
            saved[b,name] = values
            if name == 'RareKeys':
                ix = slice(b*len(q),(b+1)*len(q))
                eq(features,old['after'][ix])
                for k,call in zip(stats.SCORES,(values>fixed(fit)).T,strict=True):
                    eq(call,old['call-'+k][ix])
    return {name:np.median(np.vstack((saved[0,name],saved[1,name])),axis=0)
            for name in stats.SELECTORS}


def forecast(lm, scorer, q, records, cosine, y):
    observed,reference = reader.visible(lm,records,q)
    w = weights(scorer,observed,reference,cosine)
    values = reader.read(lm,q,y,records,'Two',w)
    return dict(observed=observed,reference=reference,w=w,read=values,cost=issued(w,values))


def qualify(models,tables,paths,fit,pilot):
    from test_recsa_calibration import checks
    checks()
    lm,writer,scorer = models
    q,y,x = pilot[:,224:320],pilot[:,320:],pilot[:,:128]
    recent = reader.future(lm,q,y)
    known = reader.future(lm,q,y,x)
    shuffled = reader.future(lm,q,y,np.roll(x,1,axis=0))
    good = float((recent-known).mean())
    damaged = float((recent-shuffled).mean())
    print('Supplied and shuffled pilot savings',good,damaged,flush=True)
    assert good >= .02 and good > damaged and len(pilot) == 256
    # Independent historical replay includes F478 search and the exact prices.
    historical = archive(paths[478],'sources')
    old = data.arrays(paths[537]/'478-read.npz')
    hashes = []
    for b in (0,1):
        bank = data.panel.material(historical,b)
        held = historical['active'][historical['ask'][b,:32]]
        q = held[:,224:320]
        pair = archive(paths[478],f'b{b}-keys','key','v')
        key = reader.combine(reader.encode(writer,bank[:512,64:]),reader.encode(writer,bank[:512,:64]))
        eq(key,pair['key'][:512])
        v = reader.encode(writer,q)
        eq(v,pair['v'][:32])
        routed = retrieve(bank,q,pair['key'],v,tables[1])
        for name in stats.SELECTORS:
            ids = routed[name]
            price = archive(paths[478],f'b{b}-'+name,'final','observed','reference')
            eq(ids,price['final'][:32])
            cos = reader.cosine(pair['key'][ids],v)
            a,z = score(q,bank[ids],cos,tables,fit)
            eq(z,score(q,bank[ids[:,::-1]],cos[:,::-1],tables,fit)[1])
            hashes.append(fingerprint(a))
            trace = forecast(lm,scorer,q,bank[ids],cos,held[:,320:])
            for k in ('observed','reference'):
                eq(trace[k],price[k][:32])
            if name == 'RareKeys':
                ix = slice(3072*b,3072*b+32)
                close(trace['cost'],old['exact-cost'][ix])
                close(trace['w'],old['exact-weight'][ix])
        print('Historical replay bank',b,flush=True)
    return dict(supplied=good,shuffled=damaged,features=hashes)


def decide(bank, q, writer, v, tables, fit, cuts):
    key = reader.combine(reader.encode(writer,bank[:,64:]),reader.encode(writer,bank[:,:64]))
    routes = retrieve(bank,q,key,v,tables[1])
    permissions = {}
    for name in stats.SELECTORS:
        ids = routes[name]
        cos = reader.cosine(key[ids],v)
        _,scores = score(q,bank[ids],cos,tables,fit)
        permission = stats.route(scores,fixed(fit),cuts[name])
        permissions[name] = dict(ids=ids,cosine=cos,**permission)
    return routes,permissions


def study(out,models,tables,fit,cuts,packet,order,verify):
    lm,writer,scorer = models
    q = packet['active'][:,224:320][order]
    v = reader.encode(writer,q)
    raw,decisions,prices = {},{},{}

    def record(tag,values):
        raw[tag] = save(out/(tag+'.npz'),values,verify)

    for b in (0,1):
        bank = data.panel.material(packet,b)
        routes,policies = decide(bank,q,writer,v,tables,fit,cuts)
        record(f'b{b}-routes',routes)
        for name,path in policies.items():
            decisions[b,name] = path
            record(f'b{b}-'+name,path)
        print('Recorded both selectors and all permissions for bank',b,flush=True)

    # Prices, continuations and support labels are used only after all routes are saved.
    target = packet['active'][:,320:][order]
    for b in (0,1):
        bank = data.panel.material(packet,b)
        for name in stats.SELECTORS:
            path = decisions[b,name]
            z = forecast(lm,scorer,q,bank[path['ids']],path['cosine'],target)
            prices[b,name] = z
            record(f'b{b}-'+name+'-read',z)
    return dict(raw=raw,**stats.evaluate(packet,order,decisions,prices))


@torch.no_grad()
def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    paths,cfg = data.bind(root)
    setup = out/'setup.json'
    if mode == 'preflight':
        # Fork CPU workers before any CUDA setup.
        prepared = data.prepare(root,paths)
    io = data.prior.io
    base,_,_,_,_,models = io.setup(root)
    cfg.update({k:base[k] for k in ('device','torch','numpy','frozen')})
    fit = data.arrays(paths[537]/'fit.npz')
    tables = models[1].prior.cpu().numpy().astype('f8'),models[1].letters.cpu().numpy()
    cuts = anchors(paths,tables,fit)
    cfg.update(fixed=fixed(fit).tolist(),anchor={k:a.tolist() for k,a in cuts.items()})
    if mode == 'preflight':
        packet,rows,screen = prepared
        order = data.schedule(rows['active'])
        cfg['pilot'] = qualify(models,tables,paths,fit,packet['pilot'])
        cfg.update(data.store(out,prepared))
        cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),
            stories=(0,screen['n']),order=(0,len(order)//128),pilot=(0,256),replay=(0,64),
            causal=(0,5),costs=(0,4),thresholds=(0,3)))
        assert cfg['frozen'] == io.frozen(models)
        write(setup,cfg)
        print('Qualified',len(order)//128,'separate chronological streams.')
        return
    reference = load(setup)
    assert all(reference[k] == val for k,val in cfg.items())
    assert not any(row['value'] for row in reference['observations'])
    packet,order = data.restore(out,reference)
    result = study(out,models,tables,fit,cuts,packet,order,mode == 'verify')
    result['setup'] = digest(setup)
    assert cfg['frozen'] == io.frozen(models)
    if mode == 'verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode == 'verify' else 'scores.json'),result)
    print('F542 budget, prediction, protection, selector shift',
          result['budget'],result['quality'],result['protect'],result['shift'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
