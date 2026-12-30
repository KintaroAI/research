"""F236. Per-head searches within a frozen archive at the last residual block."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch

import audit236
from crossed_graph import digest,write
import forest_window as window
import path_attention as path

tree,scatter,frozen,shift = window.tree,window.scatter,window.frozen,window.shift
SPEC = frozen.HERE.parent/'tasks/00224-forest-paths.json'
ARMS = path.POLICIES


def bind(cache,archive,prior,base,scattered):
    meta = scatter.sources(cache,archive,prior,base)
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(scattered/'verified.json')==window.F228
    setup = frozen.load(scattered/'setup.json')
    scatter.require(setup['observations'])
    assert setup['code']==frozen.sources(*setup['code'])
    meta.update(spec_sha256=digest(SPEC),f228=window.F228,stream=setup['stream'])
    meta['code'].update(frozen.sources('path_attention','forest_paths','audit236',
                                       'forest_attention','forest_frontier','forest_window',
                                       'audit230','audit234','fold_scatter','audit228',
                                       'prompt_shift','audit217'))
    rows,x = scatter.fixtures(scattered,cache)
    p = setup['pilot']
    y = scatter.pack(p,(cache/'report.bin').read_bytes(),setup['selection']['shards'])
    assert sha256(y.numpy()).hexdigest()==setup['pilot_stream']
    assert all(r['gap']>=640 for r in rows[128:]+p[4:])
    dense = {s:frozen.load(scattered/'verified.json')['results'][s]['Dense']['scores'][128:]
             for s in scatter.SEEDS}
    return meta,(rows[128:],x[128:]),(p[4:],y[4:]),dense


def requests(rows):
    batch,positions,hints,owner = [],[],[],[]
    for i,row in enumerate(rows):
        n = len(row['pair'][0])
        assert n==len(row['pair'][1])
        for v in range(4):
            for j in range(n):
                batch.append(4*i+v)
                positions.append(row['target']-1+j)
                hints.append((row['first'],n))
                owner.append(i)
    return batch,positions,hints,owner


def setup_bank(model,tokens,batch,positions):
    x,z = path.layers(model,tokens)
    archive = path.Archive(z,batch,positions)
    return archive,x[batch,positions],z


def per_query(model,x,bank,hints):
    for arm in ARMS:
        y,a,l = bank.read(arm,hints if arm=='Given' else None)
        yield arm,path.logits(model,x,y),y,a,l


def metrics(bank,a,l,hints,arm):
    """Read statistics per requested output, including each of the four heads."""
    h = bank.h
    n = len(hints)
    active = (l>=0).sum(1)
    base = (bank.l>=0).sum(1)
    splits = active-base if arm!='Full' else torch.zeros_like(base)
    if arm in ('Given','Full'):
        dots = active
        padded = l.shape[1]
    else:
        dots = base+2*splits
        k = 0 if arm=='Base' else int(arm[3:]) if arm.startswith('Key') else 32
        padded = bank.l.shape[1]+2*k*bank.max_level
    p,w = torch.tensor(hints,device=a.device).repeat_interleave(h,dim=0).T
    units = (a>=p[:,None])&(a<(p+w)[:,None])&(l==0)
    hits = units.sum(1)
    assert (hits<=w).all()
    if arm=='Given':
        assert torch.equal(hits,w)
    match = hits.reshape(n,h)
    whole = match==w.view(n,h)
    stats = torch.stack((splits,dots,active,torch.full_like(base,padded),hits,w),dim=-1)
    names = ['splits','dots','live','padded','hits','possible']
    result = dict(zip(names,stats.sum(0).tolist()))
    result.update(any_head=int(whole.any(1).sum()),all_heads=int(whole.all(1).sum()),
                  heads=n*h,queries=n)
    return result,splits,whole.cpu().numpy()


def reduce_scores(z,labels,batch,count,verify):
    if verify:
        logits = z.double().cpu().numpy()
        targets = labels.cpu().numpy()
        ll = logits[np.arange(len(labels)),targets]-np.logaddexp.reduce(logits,axis=1)
        sums = np.bincount(batch,weights=ll,minlength=count*4)
    else:
        p = z.double().log_softmax(-1).gather(1,labels[:,None])[:,0].cpu().numpy()
        sums = np.add.reduceat(p,np.where(np.diff(batch,prepend=-1)!=0)[0])
    return sums.reshape(count,2,2)/np.log(2.)


def evaluate(model,rows,ids,verify=False,check=None):
    values = defaultdict(list)
    coverage = defaultdict(list)
    costs = {arm:defaultdict(int) for arm in ARMS}
    for i in range(0,len(rows),2):
        few = rows[i:i+2]
        tokens = ids[i:i+2].flatten(0,2).long().cuda()
        batch,positions,hints,owner = requests(few)
        label = tokens[batch,np.asarray(positions)+1]
        bank,x,z = setup_bank(model,tokens,batch,positions)
        for arm,logits,y,a,l in per_query(model,x,bank,hints):
            raw = reduce_scores(logits,label,batch,len(few),verify)
            assert np.isfinite(raw).all()
            values[arm].append(raw)
            stats,splits,whole = metrics(bank,a,l,hints,arm)
            for j in range(len(few)):
                # Each head's discoveries at the query immediately before the
                # spelling, and any time over the four candidate sequences.
                hit = whole[np.array(owner)==j].reshape(4,-1,bank.h)
                coverage[arm].append(dict(first=hit[:,0].sum(0).tolist(),
                                          ever=hit.any(1).sum(0).tolist(),
                                          complete=int(hit.any(2).all(1).sum())))
            if arm=='Key32':
                matched = splits
            if arm=='Shift':
                assert torch.equal(splits,matched)
            for key,v in stats.items():
                costs[arm][key] += v
            if check is not None:
                # Check the first position of every pilot story and all heads.
                for j in (0,batch.index(4)):
                    sl = slice(j*4,j*4+4)
                    a0,l0 = a[sl].cpu().numpy(),l[sl].cpu().numpy()
                    source = z[batch[j]].cpu().numpy()
                    out = audit236.direct(source,positions[j],a0,l0)
                    check['layout'].extend([0]*4)
                    check['row'].append(float(abs(y[j].cpu().numpy()-out).max()))
        del bank,x,z,y,a,l
    for arm in ARMS:
        costs[arm]['stories'] = coverage[arm]
    return {a:np.concatenate(values[a]) for a in ARMS},costs


def check_future(m,row,tokens):
    q = row['target']-1
    hint = [(row['first'],len(row['pair'][0]))]
    def at(byte_data):
        a,x,_ = setup_bank(m,byte_data,[0],[q])
        return torch.stack([z for _,z,_,_,_ in per_query(m,x,a,hint)])
    x = tokens[None].long().cuda()
    first = at(x)
    x[:,q+1:] = (x[:,q+1:]+53)%256
    changed = at(x)
    x[:,q] = (x[:,q]+1)%256
    other = at(x)
    return (changed-first).abs().amax(dim=(1,2)).tolist(),float((changed-other).abs().max())


def admission(archive,pilots,dense):
    facts = defaultdict(list)
    rows,ids = pilots
    for s in scatter.SEEDS:
        m = tree.install(frozen.frozen(archive,int(s)),'Recent')
        facts['dense'].append(int(window.src.pairs(np.asarray(dense[s])).sum()))
        raw,_ = evaluate(m,rows,ids,check=facts)
        edit,visible = check_future(m,rows[0],ids[0,0,0])
        facts['future'].extend(edit)
        facts['visible'].append(visible)
        target = scatter.score(m,rows,ids,independent=True)
        facts['base'].extend(abs(raw['Base']-target).ravel())
        layer = m.layers[-1]
        layer.forward = MethodType(tree.fold.crossed.Layer.forward,layer)
        all_keys = scatter.score(m,rows,ids,independent=True)
        facts['full'].extend(abs(raw['Full']-all_keys).ravel())
        print('pilot',s,max(facts['base']),max(facts['full']),flush=True)
    return shift.observations(frozen.load(SPEC),facts)


def analyze(rows,raw,costs,seed=236):
    assert all(np.isfinite(x).all() for x in raw.values())
    picks = np.random.default_rng(seed).integers(0,len(rows),(5000,len(rows)))
    results = {}
    for a,x in raw.items():
        vs = {b:shift.paired(x,raw[b],picks) for b in ('Dense','Base','Shift','Near','Full')}
        r = results[a] = dict(shift.describe(x,rows),vs=vs,scores=x.tolist())
        if a in costs:
            r['cost'] = dict(costs[a])
    exposed = np.array([r['complete']==4 for r in costs['Base']['stories']])
    for a,x in raw.items():
        wins = window.src.pairs(x)
        results[a]['base_pooled'] = dict(count=int(sum(~exposed)),both=int(wins[~exposed].sum()))
        if a in costs:
            early = np.array([r['first'] for r in costs[a]['stories']])
            ever = np.array([r['ever'] for r in costs[a]['stories']])
            results[a]['base_pooled'].update(
                early=early[~exposed].sum(0).tolist(),ever=ever[~exposed].sum(0).tolist(),
                found_early=int((early[~exposed].sum(1)>0).sum()),
                found_ever=int((ever[~exposed].sum(1)>0).sum()))
    r = results['Key32']
    passed = (all(r['vs'][b]['gain']>=.05 and r['vs'][b]['ci'][0]>0 for b in ('Base','Shift'))
              and r['correct_bits']<results['Base']['correct_bits'])
    return results,passed


def run(mode,archive,out,cases,dense,seed=236):
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    results = {}
    passed = True
    for s in scatter.SEEDS:
        model = tree.install(frozen.frozen(archive,int(s)),'Recent')
        raw,costs = evaluate(model,*cases,verify=replay)
        raw['Dense'] = np.array(dense[s])
        if replay:
            for a,x in list(raw.items()):
                reference = np.array(saved['results'][s][a]['scores'])
                np.testing.assert_allclose(x,reference,rtol=0,atol=1e-6)
                raw[a] = reference
        results[s],ok = analyze(cases[0],raw,costs,seed)
        passed &= ok
        for a,r in results[s].items():
            print(s,a,r['both'],round(r['correct_bits'],3),flush=True)
    data = dict(setup=digest(out/'setup.json'),results=results,
                decision='success' if passed else 'negative')
    audit236.check(data,seed)
    if replay:
        assert data==saved
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,data['decision'])


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('Keep verification enabled')
    meta,cases,pilots,dense = bind(cache,archive,*sources)
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    if mode=='preflight':
        obs = admission(archive,pilots,dense)
        print(obs,flush=True)
        write(setup,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    check = frozen.load(setup)
    assert all(check[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),check['observations'])
    run(mode,archive,out,cases,dense)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
