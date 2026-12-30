"""F246. Change only the resolution of the starting cover on F242's exact queries."""
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np
import torch

import audit236
import audit246
from crossed_graph import digest,write
import path_transfer as previous

search,scatter,frozen,tree = previous.search,previous.scatter,previous.frozen,previous.tree
path,shift = search.path,previous.shift
SPEC = frozen.HERE.parent/'tasks/00234-path-coarse.json'
F242 = '65ec3558b893e54ac8cb988458c8493b9434fce3c6a8a36059e89833db4de132'
RESTORE = ('Base','Key4','Shift4','Key32')
ARMS = (*RESTORE,'Shift32')
FACTORS = (1,2,4,8,16)
B = 128


def bind(cache,archive,prior):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(prior/'verified.json')==F242
    data = frozen.load(prior/'verified.json')
    assert data['setup']==digest(prior/'setup.json') and data['decision']=='success'
    old = frozen.load(prior/'setup.json')
    assert old['code']==frozen.sources(*old['code'])
    assert shift.admitted(frozen.load(previous.SPEC),old['observations'])
    assert torch.get_float32_matmul_precision()=='highest'
    assert torch.cuda.get_device_name()==old['gpu'] and old['torch']==str(torch.__version__)
    assert digest(archive/'verified.json')==old['f157']
    frozen.inputs(cache,archive,'report')
    report,pilot = (previous.deep._read(prior,old,flag) for flag in (False,True))
    assert len(report[0])==256 and len(pilot[0])==8
    code = {**old['code'],**frozen.sources('path_coarse','audit246','path_transfer','audit242')}
    return dict(code=code,spec_sha256=digest(SPEC),source=F242,weights=old['weights'],
                gpu=old['gpu'],torch=old['torch'],stream=old['stream'],pilot=old['pilot_stream']), \
           report,pilot,data['results']


@lru_cache(maxsize=8192)
def ranges(q,factor):
    """Group remote entries, including remote level-zero nodes. Preserve every local key."""
    if factor not in FACTORS:
        raise ValueError(factor)
    a,l = path.ranges(q)
    count = B*max(0,q//B-4).bit_length()
    return (np.r_[a[:count:factor],a[count:]],
            np.r_[l[:count:factor]+(factor.bit_length()-1),l[count:]])


class Bank(path.Archive):
    """One original archive, extended by four coarser levels. Reuse across all reads."""
    def __init__(self,z,batch,positions):
        b,t,h,_,d = z.shape
        assert t==8192 and h*d==256
        self.h,self.t = h,t
        self.positions = np.asarray(positions)
        bi,pi = (torch.as_tensor(a,device=z.device,dtype=torch.long) for a in (batch,self.positions))
        self.ids = (bi[:,None]*h+torch.arange(h,device=z.device)).reshape(-1,1)
        self.q = z[bi,pi,:,0].reshape(-1,1,d)/math.sqrt(d)
        levels = [z[:,:,:,1:].transpose(0,1).reshape(t,b*h,2,d)]
        while len(levels[-1])>8:
            levels.append(levels[-1].view(-1,2,b*h,2,d).mean(1))
        offsets = np.cumsum([0]+[len(v) for v in levels[:-1]])
        self.offsets = torch.as_tensor(offsets,device=z.device)
        self.kv = torch.cat(levels).transpose(0,1)

    def start(self,factor):
        self.factor = factor
        self.max_level = 6+factor.bit_length()-1
        rows = [ranges(int(i),factor) for i in self.positions]
        self.a,self.l = self.repeat(path.pad(rows,self.q.device))
        self.z = self.dots(self.a,self.l)

    def choices(self,k):
        selected = self.z.masked_fill(self.l<=0,-torch.inf).topk(k,dim=1).indices
        displaced = selected^(64//self.factor)
        lev = self.l.gather(1,selected)
        assert (lev>0).all() and torch.equal(lev,self.l.gather(1,displaced))
        return selected,displaced

    def open(self,choice):
        """F236 descent from explicit starts. The retained sibling always has one vote."""
        a,l,z = [v.gather(1,choice) for v in (self.a,self.l,self.z)]
        starts,levels,scores = [self.a],[self.l.scatter(1,choice,-1)],[self.z]
        for _ in range(self.max_level):
            valid = l>0
            child = torch.where(valid,l-1,-1)
            right = torch.where(valid,a+(1<<child.clamp_min(0)),a)
            left_score,right_score = self.dots(torch.cat([a,right],1),
                                                torch.cat([child,child],1)).chunk(2,1)
            move = right_score>left_score
            starts.append(torch.where(move,a,right))
            levels.append(child)
            scores.append(torch.where(move,left_score,right_score))
            a = torch.where(move,right,a)
            z = torch.where(valid,torch.where(move,right_score,left_score),z)
            l = torch.where(valid,child,l)
        starts.append(a)
        levels.append(l)
        scores.append(z)
        a,l,z = [torch.cat(v,1) for v in (starts,levels,scores)]
        logits = (z+l.float()*math.log(2)).masked_fill(l<0,-torch.inf)
        y = torch.bmm(logits.softmax(-1)[:,None],self.vectors(a,l,1)).reshape(-1,256)
        return y,a,l

    def policies(self):
        yield 'Base',self.read('Base'),None
        for k in (4,32):
            choices = self.choices(k)
            yield f'Key{k}',self.open(choices[0]),choices
            yield f'Shift{k}',self.open(choices[1]),choices[::-1]


def contact(bank,choices,hints,batch):
    """Audit after scoring. Count starting choices crossing the first spelling, before any descent."""
    if choices is None:
        return {}
    q = np.flatnonzero(np.diff(batch,prepend=-1)!=0)
    idx = torch.as_tensor((q[:,None]*bank.h+np.arange(bank.h)).ravel(),device=bank.q.device)
    a,b = (v.index_select(0,idx) for v in choices)
    k = a.shape[1]
    low = bank.a.index_select(0,idx).gather(1,a)
    high = low+(1<<bank.l.index_select(0,idx).gather(1,a))
    first,size = torch.as_tensor(np.array(hints)[q],device=a.device).repeat_interleave(bank.h,0).T
    touched = (low<(first+size)[:,None]) & (high>first[:,None])
    overlap = (a[:,:,None]==b[:,None,:]).any(2)
    # Per-head means over both spellings and both alternatives, all at the first query.
    return dict(first_heads=len(idx),choices=len(idx)*k,selected=int(touched.sum()),
                contact=int(touched.any(1).sum()),overlap=int(overlap.sum()))


def evaluate(m,cases,factors,verify=False,checks=None):
    rows,ids = cases
    readings = {(f,a):[] for f in factors for a in ARMS}
    costs = {name:defaultdict(int) for name in readings}
    for i in range(0,len(rows),2):
        few = rows[i:i+2]
        tokens = ids[i:i+2].flatten(0,2).long().cuda()
        batch,pos,hints,owner = search.requests(few)
        labels = tokens[batch,np.asarray(pos)+1]
        x,z = path.layers(m,tokens)
        bank = Bank(z,batch,pos)
        query = x[batch,pos]
        for f in factors:
            bank.start(f)
            for arm,(y,a,l),choices in bank.policies():
                logits = path.logits(m,query,y)
                scores = search.reduce_scores(logits,labels,batch,len(few),verify)
                assert np.isfinite(scores).all()
                readings[f,arm].append(scores)
                alias = 'Key'+arm[5:] if arm.startswith('Shift') else arm
                stat,splits,whole = search.metrics(bank,a,l,hints,alias)
                if arm.startswith('Key'):
                    matched = splits
                if arm.startswith('Shift'):
                    assert torch.equal(matched,splits)
                    if checks is not None:
                        checks['cost'].extend((matched!=splits).tolist())
                stat.update(contact(bank,choices,hints,batch))
                for j in range(len(few)):
                    coverage = whole[np.asarray(owner)==j].reshape(4,-1,bank.h)
                    stat['first'] = stat.get('first',0)+int(coverage[:,0].any())
                    stat['ever'] = stat.get('ever',0)+int(coverage.any())
                for key,v in stat.items():
                    costs[f,arm][key] += v
                if checks is not None:
                    for j in (0,batch.index(4)):
                        sl = slice(4*j,4*j+4)
                        direct = audit236.direct(z[batch[j]].cpu().numpy(),pos[j],
                                                 a[sl].cpu().numpy(),l[sl].cpu().numpy())
                        checks['direct'].append(float(np.max(abs(y[j].cpu().numpy()-direct))))
        del bank,x,z
    return {key:np.concatenate(v) for key,v in readings.items()},costs


def edits(m,sample):
    q = sample[0][0]['target']-1
    tokens = sample[1][0:1,0,0].cuda().long()
    def at():
        x,z = path.layers(m,tokens)
        bank = Bank(z,[0],[q])
        output = []
        for f in FACTORS:
            bank.start(f)
            output.append(torch.cat([path.logits(m,x[:,q],value[0]) for _,value,_ in bank.policies()]))
        return torch.stack(output)
    start = at()
    tokens[:,q+1:] = (tokens[:,q+1:]+71)%256
    modified = at()
    tokens[:,q] = (tokens[:,q]+1)%256
    after = at()
    err = (start-modified).abs().amax(2)
    seen = (after-modified).abs().amax(2)
    return err.flatten().tolist(),seen.flatten().tolist()


def preflight(out,archive,meta,report,pilot,ref):
    checks = defaultdict(list)
    for f in FACTORS:
        for r in report[0]+pilot[0]:
            audit246.layout(r,f,ranges)
            checks['layout'].append(0)
    for s in scatter.SEEDS:
        m = tree.install(frozen.frozen(archive,int(s)),'Recent')
        actual,_ = evaluate(m,report,(1,))
        for a in RESTORE:
            old = np.asarray(ref[s][a]['scores'])
            v = actual[1,a]
            checks['restore'].extend(abs(old-v).ravel())
            checks['wins'].extend(previous.deep.window.src.pairs(old)!=previous.deep.window.src.pairs(v))
        scores,_ = evaluate(m,pilot,FACTORS,checks=checks)
        repeat,_ = evaluate(m,pilot,FACTORS,True)
        for name in scores:
            checks['audit'].extend(abs(scores[name]-repeat[name]).ravel())
        future,visible = edits(m,pilot)
        checks['future'].extend(future)
        checks['visible'].extend(visible)
        print('Restored',s,max(checks['restore']),max(checks['direct']),flush=True)
        del m
    obs = shift.observations(frozen.load(SPEC),checks)
    write(out/'setup.json',dict(**meta,observations=obs))
    print('Checks',obs,flush=True)


def analyze(raw,costs,rows,reference):
    draws = np.random.default_rng(246).integers(0,len(rows),(5000,len(rows)))
    floor = max(reference[a]['both'] for a in ('Dense','Key4'))
    records = {}
    for f in FACTORS:
        results = records[str(f)] = {}
        for a in ARMS:
            x = raw[f,a]
            refs = {b:raw[f,b] for b in ('Base','Shift4','Shift32','Key4')}
            refs['fine'] = raw[1,'Key4']
            contrasts = {b:shift.paired(x,y,draws) for b,y in refs.items()}
            results[a] = dict(scatter.group(rows,x),scores=x.tolist(),cost=dict(costs[f,a]),vs=contrasts)
        for a,b in [('Key4','Shift4'),('Key32','Shift32')]:
            for k in ('padded','dots','live','splits','overlap'):
                assert results[a]['cost'][k]==results[b]['cost'][k]
        for name,control in (('Key4','Shift4'),('Key32','Shift32')):
            r = results[name]
            others = ('Base',control) if name=='Key4' else ('Key4',control)
            r['passed'] = (r['median']>0 and 5*r['both']>=4*floor and
                           all(r['vs'][a]['gain']>=.05 and r['vs'][a]['ci'][0]>0 for a in others))
    return records


def summary(results):
    by = {f:all(r[f]['Key4']['passed'] for r in results.values()) for f in map(str,FACTORS)}
    rescue = [f for f in by if not by[f] and all(r[f]['Key32']['passed'] for r in results.values())]
    deepest = 0
    for f,passed in by.items():
        if not passed:
            break
        deepest = int(f)
    return dict(decision='success' if by['2'] and by['4'] else 'negative',passed=by,
                deepest=deepest,rescue=rescue)


@torch.inference_mode()
def main(mode,out,cache,archive,prior):
    if not __debug__:
        raise RuntimeError('Verification must be enabled')
    out.mkdir(exist_ok=True,parents=True)
    meta,report,pilot,ref = bind(cache,archive,prior)
    setup = out/'setup.json'
    if mode=='preflight':
        return preflight(out,archive,meta,report,pilot,ref)
    assert mode in ('run','verify')
    info = frozen.load(setup)
    assert all(info[k]==v for k,v in meta.items()) and shift.admitted(frozen.load(SPEC),info['observations'])
    verify = mode=='verify'
    saved = frozen.load(out/'scores.json') if verify else None
    results = {}
    for s in scatter.SEEDS:
        m = tree.install(frozen.frozen(archive,int(s)),'Recent')
        raw,costs = evaluate(m,report,FACTORS,verify)
        if verify:
            for (f,a),values in raw.items():
                prior_values = saved['results'][s][str(f)][a]['scores']
                np.testing.assert_allclose(values,prior_values,atol=1e-6,rtol=0)
                raw[f,a] = np.asarray(prior_values)
        results[s] = records = analyze(raw,costs,report[0],ref[s])
        print(s,{k:[r[a]['both'] for a in ARMS] for k,r in records.items()},flush=True)
        del m
    data = dict(setup=digest(setup),results=results,summary=summary(results))
    if verify:
        assert saved==data
        write(out/'audit.json',audit246.check(out,prior))
    write(out/('verified.json' if verify else 'scores.json'),data)
    print(mode,data['summary'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
