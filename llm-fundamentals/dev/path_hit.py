"""F251. Keep Key4 selection fixed, restoring classified parents at the final read."""
from collections import defaultdict
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import audit236
import audit242
import audit251
from crossed_graph import digest,write
import path_transfer as prior

search,scatter,frozen,shift = prior.search,prior.scatter,prior.frozen,prior.shift
SPEC = frozen.HERE.parent/'tasks/00239-path-hit.json'
F242 = '65ec3558b893e54ac8cb988458c8493b9434fce3c6a8a36059e89833db4de132'
ENDPOINTS = ('Base','Key4')
ARMS = ENDPOINTS+('Hit','Miss','Before','BeforeOnly')
SEEDS = scatter.SEEDS
wins = search.window.src.pairs


def selected(rows):
    return sorted(i for band in (True,False)
                  for i in [j for j,r in enumerate(rows) if (r['gap']<1024)==band][:8])


def bind(cache,archive,source):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(archive/'verified.json')==scatter.F157
    frozen.inputs(cache,archive,'report')
    setup = frozen.load(source/'setup.json')
    old = frozen.load(source/'verified.json')
    assert digest(source/'verified.json')==F242
    assert old['setup']==digest(source/'setup.json') and old['decision']=='success'
    assert setup['spec_sha256']==digest(prior.SPEC) and setup['f157']==scatter.F157
    assert shift.admitted(frozen.load(prior.SPEC),setup['observations'])
    assert setup['code']==frozen.sources(*setup['code']) and setup['torch']==str(torch.__version__)
    assert setup['weights']=={str(k):v for k,v in frozen.WEIGHTS.items()}
    code = setup['code'].copy()
    code.update(frozen.sources('path_hit','audit251','test_path_hit'))
    cases = prior.deep.fixtures(source,cache)
    pilot = prior.deep._read(source,setup,True)
    assert len(cases[0])==256 and len(pilot[0])==8
    examples = selected(cases[0])
    assert len(examples)==16
    info = dict(f157=scatter.F157,f242=F242,stream=setup['stream'],pilot_stream=setup['pilot_stream'],
                spec_sha256=digest(SPEC),code=code,torch=str(torch.__version__),weights=setup['weights'],
                gpu='NVIDIA GeForce RTX 3090',examples=examples)
    return info,cases,pilot,setup['widths'],old['results']


def classify(a,l,start,width):
    """a and l are the original parents, one row of four choices per query/head."""
    end = a+(1<<l)
    hit = (a<start+width)&(end>start)
    before = (a<start)&(end>start-width)
    return dict(Base=torch.zeros_like(hit),Key4=torch.ones_like(hit),Hit=hit,Miss=~hit,
                Before=before,BeforeOnly=before&~hit)


class Choices:
    """Reuse the exact F236 descents. Filtering may only undo a whole selected path."""
    def __init__(self,bank,hints):
        self.bank = bank
        self.a,self.l,self.z = bank.descend('Key4')
        self.pick = bank.z.masked_fill(bank.l<=0,-torch.inf).topk(4,dim=1).indices
        self.left,self.depth = [v.gather(1,self.pick) for v in (bank.a,bank.l)]
        self.leaf = self.a[:,-4:]
        assert torch.all(self.depth>0)
        assert torch.all((self.left<=self.leaf)&(self.leaf<self.left+(1<<self.depth)))
        assert torch.all(self.l[:,-4:]==0)
        self.n = bank.l.size(1)
        assert self.l.size(1)==self.n+4*(bank.max_level+1)
        self.hints = torch.tensor(hints,device=bank.q.device).repeat_interleave(bank.h,0)
        self.keep = classify(self.left,self.depth,self.hints[:,:1],self.hints[:,1:])
        self.values = bank.vectors(self.a,self.l,1)
        # Restore original values at all base addresses for counterfactuals.
        self.values[:,:self.n] = bank.vectors(bank.a,bank.l,1)

    def read(self,arm):
        active = self.keep[arm]
        parent = torch.where(active,-1,self.depth)
        base = self.bank.l.scatter(1,self.pick,parent)
        # bank.descend appends four siblings per level, then the four terminal keys.
        levels = self.l[:,self.n:].reshape(len(base),-1,4)
        tail = levels.masked_fill(~active[:,None,:],-1)
        l = torch.cat([base,tail.flatten(1)],1)
        score = (self.z+l.float()*math.log(2.)).masked_fill(l<0,-torch.inf)
        y = torch.bmm(score.softmax(-1)[:,None],self.values).reshape(-1,256)
        return y,self.a,l

    def trace(self,index):
        ix = slice(index*4,(index+1)*4)
        item = torch.stack((self.left,self.depth,self.leaf,self.keep['Hit'],self.keep['Before']),-1)
        heads = []
        for choices in item[ix].cpu().tolist():
            head = []
            for a,l,leaf,hit,before in choices:
                parts = [[leaf,leaf+1]]
                for j in range(l):
                    u = ((leaf>>j)^1)<<j
                    parts.append([u,u+(1<<j)])
                head.append(dict(start=a,end=a+(1<<l),depth=l,leaf=leaf,hit=bool(hit),
                                 before=bool(before),parts=sorted(parts)))
            heads.append(head)
        return heads


def summary_trace(paths,r,j,i,batch):
    presentations = []
    for v in range(2):
        q = batch.index(4*j+2*v)
        heads = paths.trace(q)
        assert heads==paths.trace(batch.index(4*j+2*v+1))
        presentations.append(dict(spelling=r['pair'][v],heads=heads))
    return dict(index=i,pair=r['pair'],original=r['original'],first=r['first'],target=r['target'],
                gap=r['gap'],query=r['target']-1,presentations=presentations)


def input_checks(cases,pilot,widths):
    obs = defaultdict(list)
    for r,expected in zip(cases[0]+pilot[0],widths,strict=True):
        actual = audit242.coverage(r,search.path.ranges)
        obs['hidden'].append(int(actual!=expected))
    for rows,ids in (cases,pilot):
        for r,x in zip(rows,ids.numpy(),strict=True):
            a,b = r['first'],r['target']
            for i,name in enumerate(r['pair']):
                for j,ans in enumerate(r['pair']):
                    buf = x[i,j].tobytes()
                    obs['inputs'].append(int(buf[a:a+len(name)]!=name.encode() or
                        buf[b:b+len(ans)]!=ans.encode() or any(buf[b+len(ans):])))
    obs['decision'] = [int(not v) for v in synthetic()]
    return obs


def evaluate(m,cases,indices,obs=None,replay=False):
    rows,ids = cases
    examples,raw = [],defaultdict(list)
    totals = {a:defaultdict(int) for a in ARMS}
    stories = defaultdict(list)
    for i in range(0,len(rows),2):
        group = rows[i:i+2]
        x = ids[i:i+2].flatten(0,2).long().cuda()
        b,p,hints,owner = search.requests(group)
        labels = x[b,np.asarray(p)+1]
        bank,residual,z = search.setup_bank(m,x,b,p)
        paths = Choices(bank,hints)
        if obs is not None:
            obs['classification'].extend(audit251.intervals(paths))
        for j,r in enumerate(group):
            if i+j in indices:
                examples.append(summary_trace(paths,r,j,i+j,b))
        for a in ARMS:
            y,addr,levels = paths.read(a)
            logits = search.path.logits(m,residual,y)
            scores = search.reduce_scores(logits,labels,b,2,replay)
            assert np.isfinite(scores).all()
            raw[a].append(scores)
            if obs is not None:
                for k in (0,b.index(4)):
                    sl = slice(4*k,4*k+4)
                    target = audit236.direct(z[b[k]].cpu().numpy(),p[k],addr[sl].cpu().numpy(),
                                             levels[sl].cpu().numpy())
                    obs['direct'].append(float(np.max(abs(y[k].cpu().numpy()-target))))
                if a in ENDPOINTS:
                    ref = bank.read(a)[0]
                    obs['native'].extend((ref-y).abs().amax(-1).tolist())
                    if a=='Base':
                        original = y
                    else:
                        obs['damage'].append(float((original-y).abs().max()))
            # Filtering happens after all four paths are known. "dots" counts only
            # retained work while discovery always pays Key4's actual dots and padding.
            metrics,splits,whole = search.metrics(bank,addr,levels,hints,'Base' if a=='Base' else 'Key4')
            keep = paths.keep[a]
            assert torch.equal(splits,(paths.depth*keep).sum(1))
            metrics['kept'] = int(keep.sum())
            metrics['both_spans'] = int((keep&paths.keep['Hit']&paths.keep['Before']).sum())
            counts = keep.view(-1,4,4).sum((1,2)).cpu().numpy()
            for j in range(2):
                which = np.asarray(owner)==j
                found = whole[which].reshape(4,-1,4)
                active = counts[which].reshape(4,-1)
                stories[a].append(dict(first=found[:,0].sum(0).tolist(),
                    ever=found.any(1).sum(0).tolist(),complete=int(found.any(2).all(1).sum()),
                    first_paths=int(active[:,0].sum()),paths=int(active.sum())))
            for key,v in metrics.items():
                totals[a][key] += v
        del bank,paths,z,y,levels,addr,residual
    cost = {a:dict(v,stories=stories[a],discovery_dots=totals['Key4']['dots'],
                   discovery_padded=totals['Key4']['padded']) for a,v in totals.items()}
    return {a:np.concatenate(v) for a,v in raw.items()},cost,examples


def edits(m,row,tokens,obs):
    q = row['target']-1
    hints = [(row['first'],len(row['pair'][0]))]
    def predict(x):
        bank,residual,_ = search.setup_bank(m,x,[0],[q])
        candidates = Choices(bank,hints)
        return torch.stack([search.path.logits(m,residual,candidates.read(a)[0]) for a in ARMS])
    x = tokens[None].long().cuda()
    old = predict(x)
    x[:,q+1:] = (x[:,q+1:]+41)%256
    new = predict(x)
    x[:,q] = (x[:,q]+73)%256
    changed = predict(x)
    obs['future'].extend((old-new).abs().amax((1,2)).tolist())
    obs['visible'].extend((changed-new).abs().amax((1,2)).tolist())


def rescued(raw):
    return (wins(raw['Key4'])==1)&(wins(raw['Base'])==0)


def specific(record):
    return record['gain']>=.05 and record['ci'][0]>0


def enough(aligned,n):
    return 5*aligned>=4*n and n>0


def synthetic():
    matrix = np.array([[[1,0],[0,1]],[[1,1],[0,1]],[[0,1],[1,0]]])
    return [wins(matrix).tolist()==[1,0,0],enough(80,100),not enough(79,100),not enough(0,0),
            specific(dict(gain=.05,ci=[.01,.12])),not specific(dict(gain=.05,ci=[0,.13])),
            not specific(dict(gain=.049,ci=[.01,.08])),
            rescued(dict(Key4=matrix,Base=matrix[::-1])).tolist()==[True,False,False]]


def preflight(archive,cases,pilot,widths,old):
    obs = input_checks(cases,pilot,widths)
    for s in SEEDS:
        ref = old[s]
        m = search.tree.install(frozen.frozen(archive,int(s)),'Recent')
        obs['dense'].append(ref['Dense']['both'])
        with patch.object(search,'ARMS',ENDPOINTS):
            raw,cost = search.evaluate(m,*cases)
        for a in ENDPOINTS:
            target = np.asarray(ref[a]['scores'])
            obs['endpoints'].extend(abs(raw[a]-target).ravel())
            obs['flips'].extend((wins(raw[a])!=wins(target)).tolist())
            assert cost[a]==ref[a]['cost']
        obs['rescues'].append(int(rescued(raw).sum()))
        print(s,'endpoints',max(obs['endpoints']),sum(obs['flips']),obs['rescues'][-1],flush=True)
        evaluate(m,pilot,[],obs)
        edits(m,pilot[0][0],pilot[1][0,0,0],obs)
        print(s,'pilots',max(obs['native']),max(obs['direct']),flush=True)
        del m
    return shift.observations(frozen.load(SPEC),obs)


def mechanism(raw,records):
    mask = rescued(raw)
    n = int(mask.sum())
    hits,misses = ((wins(raw[a])[mask]>0) for a in ('Hit','Miss'))
    draws = np.random.default_rng(251).integers(0,n,(5000,n))
    def stat(values):
        return dict(n=int(sum(values)),ci=np.percentile(values[draws].mean(1),[2.5,97.5]).tolist())
    tests = dict(sufficient=enough(int(hits.sum()),n),necessary=enough(int((~misses).sum()),n),
                 miss=specific(records['Hit']['vs']['Miss']),
                 nearby=specific(records['Hit']['vs']['BeforeOnly']))
    return dict(n=n,indices=np.flatnonzero(mask).tolist(),sufficient=stat(hits),necessary=stat(~misses),
                unique=int((hits&~misses).sum()),either=int((hits&misses).sum()),
                joint=int((~hits&~misses).sum()),miss_only=int((~hits&misses).sum()),
                tests=tests,passed=all(tests.values()))


def analyze(rows,raw,cost,old,examples,previous):
    for a in ENDPOINTS:
        ref = np.asarray(old[a]['scores'])
        np.testing.assert_allclose(raw[a],ref,rtol=0,atol=.001)
        np.testing.assert_array_equal(wins(raw[a]),wins(ref))
        audit251.cost_matches(cost[a],old[a]['cost'])
    picks = np.random.default_rng(251).integers(0,len(rows),(5000,len(rows)))
    short = np.asarray([r['gap']<1024 for r in rows])
    records = {}
    for a,y in raw.items():
        if previous is not None:
            target = np.asarray(previous['records'][a]['scores'])
            np.testing.assert_allclose(y,target,rtol=0,atol=1e-6)
            raw[a] = target
    for a,y in raw.items():
        rec = records[a] = dict(scatter.group(rows,y),scores=y.tolist(),cost=cost[a],
                               vs={b:shift.paired(y,raw[b],picks) for b in ENDPOINTS+('Miss','BeforeOnly')})
        for label,mask in (('short',short),('long',~short)):
            rec[label] = scatter.group([r for r,t in zip(rows,mask,strict=True) if t],y[mask])
    for trace in examples:
        trace['scores'] = {a:raw[a][trace['index']].tolist() for a in ARMS}
    return dict(records=records,mechanism=mechanism(raw,records))


@torch.inference_mode()
def main(mode,out,cache,archive,source):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,cases,pilot,widths,old = bind(cache,archive,source)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==info['gpu']
    assert torch.get_float32_matmul_precision()=='highest'
    out.mkdir(parents=True,exist_ok=True)
    info.update(uuid=str(torch.cuda.get_device_properties(0).uuid))
    setup = out/'setup.json'
    spec = frozen.load(SPEC)
    if mode=='preflight':
        obs = preflight(archive,cases,pilot,widths,old)
        write(setup,dict(**info,observations=obs))
        print('Admission',obs,flush=True)
        assert shift.admitted(spec,obs)
        return
    meta = frozen.load(setup)
    assert all(meta[k]==v for k,v in info.items()) and shift.admitted(spec,meta['observations'])
    replay = mode=='verify'
    previous = frozen.load(out/'scores.json') if replay else None
    results = {}
    traces = dict(offsets='zero-based byte positions, [start,end)',units='log2 probability',
                  score_axes=['first spelling','answer candidate'],starts={})
    for s in SEEDS:
        m = search.tree.install(frozen.frozen(archive,int(s)),'Recent')
        raw,cost,examples = evaluate(m,cases,info['examples'],replay=replay)
        results[s] = analyze(cases[0],raw,cost,old[s],examples,previous['results'][s] if replay else None)
        traces['starts'][s] = examples
        print(s,{a:r['both'] for a,r in results[s]['records'].items()},results[s]['mechanism']['tests'],flush=True)
        del m
    verdict = all(r['mechanism']['passed'] for r in results.values())
    trace = out/'traces.json'
    if replay:
        assert frozen.load(trace)==traces
    else:
        import json
        trace.write_text(json.dumps(traces,separators=(',',':'),allow_nan=False)+'\n')
    data = dict(setup=digest(setup),traces=digest(trace),results=results,decision='success' if verdict else 'negative')
    if replay:
        assert data==previous
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,data['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
