"""F444. Test balanced routing against the same full scan on a frozen reader."""
from pathlib import Path
import sys
import torch
import numpy as np
import recsa_locate as prior
import recsa_partition as split
from recsa_locate import ev,dist,route,locator,contrast
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00432-recsa-index.json'
MODULES = prior.MODULES+['recsa_partition','recsa_index','audit444','test_recsa_index']


def decide(gap,lead):
    g,s = gap['Group'],gap['Scan']
    pass_scan = (g['hits']>=.8*s['hits'] and g['wins']>=.75*s['wins']
                 and g['work']<=.25*s['work'] and lead['Group']['wins']>=.9*lead['Scan']['wins'])
    diffs = [gap['change'][a] for a in ['Time','Shuffle']]
    point = all(d['hits'][0]>=5 and d['wins'][0]>=0 for d in diffs)
    clear = all(d['hits'][1]>0 for d in diffs)
    return dict(scan='success' if pass_scan else 'negative',
                grouping='negative' if not point else 'success' if clear else 'inconclusive')


def embed(f441):
    state = torch.load(f441/'lookup-8192.pt',map_location='cpu',weights_only=True)
    model = locator.fresh(state['words'][:-1])
    model.load_state_dict(state)
    return model.eval()


def ranker(views,question,borders,model,old):
    keys = locator.embed(model,views,0)[0]
    queries = locator.embed(model,question,1)[0]
    idx = torch.as_tensor(np.repeat(np.arange(len(question)),np.diff(borders)),device='cuda')
    np.testing.assert_array_equal((keys*queries[idx]).sum(1).cpu().numpy(),old)
    return keys.cpu().numpy(),queries.cpu().numpy()


def lookup(keys,q,borders,case,arm):
    ids,costs = [],[]
    for i,(a,b) in enumerate(zip(borders[:-1],borders[1:])):
        ref = split.levels(keys[a:b],arm,4441+case*128+i)
        rank,cost = split.search(ref,q[i])
        assert cost<=16*int(b-a-1).bit_length()
        ids.append(rank+a)
        costs.append(cost)
    return np.stack(ids),np.array(costs)


def describe(rows,positions,cue):
    scores,results,paired = {},{},{}
    for arm,(idx,cost,raw) in rows.items():
        wins = ev.wins(raw)
        hit = (positions[idx]//8==cue[:,None]//8).astype(int)
        scores[arm] = dict(hits=hit[:,0],wins=wins)
        results[arm] = dict(hits=int(sum(hit[:,0])),wins=int(sum(wins)),
                            eight=int(hit.any(1).sum()),work=int(cost.sum()),
                            agreement=int((idx[:,0]==rows['Scan'][0][:,0]).sum()))
    for arm in ('Time','Shuffle','Scan'):
        paired[arm] = {k:contrast(v,scores[arm][k]) for k,v in scores['Group'].items()}
    return dict(results,change=paired)


def sanity():
    d = dict(Group=dict(hits=8,wins=6,work=25),Scan=dict(hits=10,wins=8,work=100),
             change={k:dict(hits=[5,1,10],wins=[0]) for k in ('Time','Shuffle')})
    assert decide(d,d)['scan']=='negative'
    d['Group']['wins'] = 8
    assert decide(d,d)==dict(scan='success',grouping='success')


def main(mode,out,*argv):
    setup,panel,models = dist.sources(SPEC,MODULES,*argv[:-3])
    model,pools = models['Learned']
    f257,f431,f438,f441 = argv[0],*argv[-3:]
    for name,folder in [('f431',f431),('f438',f438),('f441',f441)]:
        record = load(folder/'verified.json')
        prev = load(folder/'setup.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        setup[name] = digest(folder/'verified.json')
    assert record['raw']==digest(f441/'outputs.npz')
    assert record['training']['weights'][-1]==digest(f441/'lookup-8192.pt')
    assert prev['pairs']==digest(f441/'pairs.npz') and prev['f431']==setup['f431']
    assert load(f431/'verified.json')['raw']==digest(f431/'predictions.npz')
    scorer = embed(f441)
    old = dict(np.load(f441/'outputs.npz'))
    lex = dict(np.load(f441/'pairs.npz'))
    out.mkdir(exist_ok=True,parents=True)
    pilot = mode=='preflight'
    if not pilot:
        trial = load(out/'setup.json')
        assert all(setup[k]==trial[k] for k in setup) and all(o['value']==0 for o in trial['observations'])
    results,raw = {},{}
    for case,(name,inp,views) in enumerate(prior.inputs(panel,f257,f431,lex,pilot)):
        x,q,cue,tgt = inp
        positions,view,question,borders = views
        p = name+'_'
        for k,v in zip(('positions','views','query','borders'),views,strict=True):
            np.testing.assert_array_equal(v,old[p+k])
        keys,queries = ranker(view,question,borders,scorer,old[p+'Learned_rank'])
        baseline = old[p+'Learned_index']
        previous = old[p+'Learned_scores']
        if pilot:
            test = route.evaluate(model,pools,x[:4],q[:4],positions[baseline[:4,0]],tgt[:4],'Exact')
            np.testing.assert_array_equal(test['scores'],previous[:4])
            continue
        raw.update({p+'keys':keys,p+'queries':queries})
        rows = dict(Scan=(baseline,np.diff(borders),dict(scores=previous)))
        for arm in split.ARMS:
            idx,work = lookup(keys,queries,borders,case,arm)
            part = p+arm+'_'
            chosen = positions[idx[:,0]]
            # Preserve the exact F441 group of four sequences for any recomputed batch.
            refresh = np.repeat((chosen//8!=positions[baseline[:,0]]//8).reshape(-1,2).any(1),2)
            scores = previous.copy()
            parents = old[p+'Learned_parents'].copy()
            if refresh.any():
                r = route.evaluate(model,pools,x[refresh],q[refresh],chosen[refresh],tgt[refresh],'Exact')
                scores[refresh],parents[refresh] = r['scores'],r['parents']
            assert (parents==chosen[:,None,None,None,None]//8).any(-1).all()
            rows[arm] = idx,work,dict(scores=scores)
            raw.update({part+k:v for k,v in dict(index=idx,cost=work,scores=scores,parents=parents).items()})
            print(name,arm,int(work.sum()),int(ev.wins(rows[arm][2]).sum()),flush=True)
        results[name] = describe(rows,positions,cue)
    if pilot:
        sanity()
        setup['observations'] = observations(SPEC,dict(archives=(0,3),views=(0,512),scan=(0,4),
                           readout=(0,4),traversal=(0,split.examples()),budget=(0,2)))
        write(out/'setup.json',setup)
        return
    path = out/'outputs.npz'
    if mode=='verify':
        check = dict(np.load(path))
        assert raw.keys()==check.keys()
        for k in raw:
            np.testing.assert_array_equal(raw[k],check[k])
    else:
        assert mode=='run'
        np.savez(path,**raw)
    result = decide(results['Gap16384'],results['Lead16384'])
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(
        results,setup=digest(out/'setup.json'),raw=digest(path),decision=result))
    print(result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
