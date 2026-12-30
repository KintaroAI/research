"""F255. Separate refinement of attention scores from refinement of values."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch

import audit255
from crossed_graph import digest, write
import path_hit as hit

search,scatter,shift,frozen = hit.search,hit.scatter,hit.shift,hit.frozen
SPEC = frozen.HERE.parent/'tasks/00243-path-values.json'
F251 = '1b5ebc41ad4ba7fa307baf2f8ad5bc43ab5226864b010b079de784f11ebdfdef'
ARMS = ('Base','Key4','KeysOnly','ValuesOnly','Swap')
SEEDS = hit.SEEDS


def bind(cache,archive,source,probe):
    meta,cases,pilot,widths,ref = hit.bind(cache,archive,source)
    old = frozen.load(probe/'setup.json')
    prior = frozen.load(probe/'verified.json')
    assert digest(probe/'verified.json')==F251 and prior['setup']==digest(probe/'setup.json')
    assert all(old[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(hit.SPEC),old['observations'])
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta['code'].update(frozen.sources('path_values','audit255','test_path_values'))
    meta.update(f251=F251,spec_sha256=digest(SPEC),uuid=old['uuid'])
    return meta,cases,pilot,widths,ref,prior['results']


def weighted(z,l):
    return (z+l.float()*math.log(2.)).masked_fill(l<0,-torch.inf).softmax(-1)


def read(weights,v):
    return torch.bmm(weights[:,None],v).reshape(-1,256)


class Split:
    """Compute the score refinement from keys only. No name location is supplied."""
    def __init__(self,bank):
        self.bank = bank
        self.a,self.l,self.z = bank.descend('Key4')
        self.n = bank.l.shape[1]
        self.pick = bank.z.masked_fill(bank.l<=0,-torch.inf).topk(4,dim=1).indices
        self.left,self.depth = [x.gather(1,self.pick) for x in (bank.a,bank.l)]
        self.leaf = self.a[:,-4:]
        self.index = torch.arange(len(self.a),device=self.a.device)[:,None]
        ranks = torch.arange(4,device=self.a.device)
        self.sibling = self.n+4*(self.depth.long()-1)+ranks
        assert torch.all(self.depth>0)
        assert torch.all((self.left<=self.leaf)&(self.leaf<self.left+(1<<self.depth)))
        assert torch.all(self.l[:,-4:]==0)
        assert torch.all(self.l[self.index,self.sibling]==0)
        assert torch.equal(self.a[self.index,self.sibling],self.leaf^1)
        self.exact = weighted(self.z,self.l)
        self.coarse = weighted(bank.z,bank.l)
        self.live = bank.vectors(bank.a,bank.l,1)
        self.owner = self.pick.repeat(1,bank.max_level+1)

    def keys(self):
        """Repeat four live values across their selected subtrees using original parent indices."""
        children = self.live[self.index,self.owner]
        return read(self.exact,torch.cat([self.live,children],1))

    def collapsed(self):
        """Independent check. Sum normalized child weights into their original parent slots."""
        mass = self.exact[:,:self.n].clone()
        mass.scatter_add_(1,self.owner,self.exact[:,self.n:])
        return read(mass,self.live)

    def outputs(self):
        out = dict(Base=read(self.coarse,self.live),KeysOnly=self.keys())
        # Only the full-value controls below need to gather retired values.
        v = self.bank.vectors(self.a,self.l,1)
        out['Key4'] = read(self.exact,v)
        constants = self.bank.z.gather(1,self.owner)
        parent_z = torch.cat([self.bank.z,constants],1)
        out['ValuesOnly'] = read(weighted(parent_z,self.l),v)
        twin = v[self.index,self.sibling]
        swapped = v.clone()
        swapped[self.index,self.sibling] = v[:,-4:]
        swapped[:,-4:] = twin
        out['Swap'] = read(self.exact,swapped)
        return out


def evaluate(m,cases,obs=None,replay=False):
    rows,ids = cases
    raw = defaultdict(list)
    work = defaultdict(int)
    for i in range(0,len(rows),2):
        group = rows[i:i+2]
        x = ids[i:i+2].flatten(0,2).long().cuda()
        b,p,hints,_ = search.requests(group)
        labels = x[b,np.asarray(p)+1]
        bank,residual,z = search.setup_bank(m,x,b,p)
        split = Split(bank)
        out = split.outputs()
        stats,n,_ = search.metrics(bank,split.a,split.l,hints,'Key4')
        assert torch.equal(n,split.depth.sum(1))
        for key,v in stats.items():
            work[key] += v
        for a in ARMS:
            logits = search.path.logits(m,residual,out[a])
            scores = search.reduce_scores(logits,labels,b,2,replay)
            assert np.isfinite(scores).all()
            raw[a].append(scores)
        if obs is not None:
            obs['cover'].extend(audit255.cover(split))
            def error(k,y,ref):
                obs[k].extend((y-ref).abs().amax(-1).tolist())
            for a in ('Base','Key4'):
                error('native',out[a],bank.read(a)[0])
            error('identity',out['ValuesOnly'],out['Base'])
            error('keys',out['KeysOnly'],split.collapsed())
            obs['damage'].append(float((out['Swap']-out['Key4']).abs().max()))
            for k in (0,b.index(4)):
                truth = audit255.direct(z[b[k]].cpu().numpy(),p[k],split,k)
                for a in ARMS:
                    obs['direct'].append(float(abs(out[a][k].cpu().numpy()-truth[a]).max()))
        del split,bank,residual,z,out
    return {a:np.concatenate(raw[a]) for a in ARMS},dict(work)


def edits(m,row,tokens,obs):
    q = row['target']-1
    def predict(x):
        bank,residual,_ = search.setup_bank(m,x,[0],[q])
        y = Split(bank).outputs()
        return torch.stack([search.path.logits(m,residual,y[a]) for a in ARMS])
    x = tokens[None].long().cuda()
    old = predict(x)
    x[:,q+1:] = (x[:,q+1:]+53)%256
    new = predict(x)
    x[:,q] = (x[:,q]+61)%256
    alt = predict(x)
    obs['future'].extend((old-new).abs().amax((1,2)).tolist())
    obs['visible'].extend((new-alt).abs().amax((1,2)).tolist())


def thresholds(net,total,kept,count,low,bits,full):
    return dict(net=total>0 and 5*net>=4*total,retained=count>0 and 5*kept>=4*count,
                positive=low>0,cost=full>0 and 5*bits>=4*full)


def synthetic():
    def meets(**changes):
        x = dict(net=80,total=100,kept=80,count=100,low=.02,bits=2,full=2.5)
        return all(thresholds(**{**x,**changes}).values())
    tie = np.array([[[1,1],[0,1]]])
    return [meets(),not meets(net=79),not meets(kept=79),not meets(low=0),
            not meets(bits=1.99),not meets(total=0),not meets(full=0),hit.wins(tie)[0]==0]


def preflight(archive,cases,pilot,widths,ref,prior):
    obs = hit.input_checks(cases,pilot,widths)
    obs['decision'] = [int(not ok) for ok in synthetic()]
    for s in SEEDS:
        prev = prior[s]['records']
        obs['dense'].append(ref[s]['Dense']['both'])
        obs['gain'].append(prev['Base']['correct_bits']-prev['Key4']['correct_bits'])
        m = search.tree.install(frozen.frozen(archive,int(s)),'Recent')
        evaluate(m,pilot,obs)
        edits(m,pilot[0][0],pilot[1][0,0,0],obs)
        print(s,'pilot',max(obs['direct']),max(obs['identity']),max(obs['keys']),flush=True)
        del m
    return shift.observations(frozen.load(SPEC),obs)


def paired(x,y,draw):
    stats = shift.paired(x,y,draw)
    change = scatter.costs(x)-scatter.costs(y)
    return dict(stats,cost=float(change.mean()),cost_ci=np.percentile(
        change[draw].mean(1),[2.5,97.5]).tolist())


def agreement(x,y):
    error = float(np.max(abs(x-y)))
    assert error<=.001
    np.testing.assert_array_equal(hit.wins(x),hit.wins(y))
    return error


def analyze(rows,raw,work,ref,old):
    if old:
        for a,y in raw.items():
            target = np.asarray(old['records'][a]['scores'])
            np.testing.assert_allclose(y,target,rtol=0,atol=1e-6)
            raw[a] = target
    errors = {a:agreement(raw[a],np.asarray(ref[a]['scores'])) for a in hit.ENDPOINTS}
    errors['identity'] = agreement(raw['ValuesOnly'],raw['Base'])
    assert work=={k:v for k,v in ref['Key4']['cost'].items() if k!='stories'}
    draw = np.random.default_rng(255).integers(0,256,(5000,256))
    short = np.asarray([r['gap']<1024 for r in rows])
    saved = {}
    mask = hit.rescued(raw)
    count = int(mask.sum())
    for a,y in raw.items():
        item = saved[a] = dict(scatter.group(rows,y),scores=y.tolist(),
                vs={b:paired(y,raw[b],draw) for b in hit.ENDPOINTS},
                retained=int(hit.wins(y)[mask].sum()))
        for k,use in (('short',short),('long',~short)):
            item[k] = scatter.group([r for r,t in zip(rows,use,strict=True) if t],y[use])
    v = saved['KeysOnly']
    low = v['vs']['Base']['ci'][0]
    base,key = saved['Base'],saved['Key4']
    tests = thresholds(v['both']-base['both'],key['both']-base['both'],v['retained'],count,low,
                       base['correct_bits']-v['correct_bits'],base['correct_bits']-key['correct_bits'])
    return dict(records=saved,conditions=tests,passed=all(tests.values()),rescued=count,
                errors=errors,work=work)


@torch.inference_mode()
def main(mode,out,cache,archive,source,probe):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,cases,pilot,widths,ref,prior = bind(cache,archive,source,probe)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert str(torch.cuda.get_device_properties(0).uuid)==info['uuid']
    assert torch.get_float32_matmul_precision()=='highest'
    setup = out/'setup.json'
    spec = frozen.load(SPEC)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        obs = preflight(archive,cases,pilot,widths,ref,prior)
        write(setup,dict(**info,observations=obs))
        print('Admission',obs,flush=True)
        assert shift.admitted(spec,obs)
        return
    meta = frozen.load(setup)
    assert all(meta[k]==v for k,v in info.items()) and shift.admitted(spec,meta['observations'])
    replay = mode=='verify'
    previous = frozen.load(out/'scores.json') if replay else None
    results = {}
    for s in SEEDS:
        m = search.tree.install(frozen.frozen(archive,int(s)),'Recent')
        raw,work = evaluate(m,cases,replay=replay)
        result = analyze(cases[0],raw,work,ref[s],previous['results'][s] if replay else None)
        print(s,{a:d['both'] for a,d in result['records'].items()},result['conditions'],flush=True)
        results[s] = result
        del m
    verdict = all(v['passed'] for v in results.values())
    final = dict(setup=digest(setup),decision='success' if verdict else 'negative',results=results)
    if replay:
        assert final==previous
    write(out/('verified.json' if replay else 'scores.json'),final)
    print(mode,final['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
