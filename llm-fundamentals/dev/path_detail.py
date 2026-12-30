"""F256. Retain exact search keys and recursively reconstruct sibling values."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

import audit255
import audit256
from crossed_graph import digest, write
import path_values as pv

search,scatter,shift,frozen,hit = pv.search,pv.scatter,pv.shift,pv.frozen,pv.hit
SPEC = frozen.HERE.parent/'tasks/00244-path-detail.json'
F255 = '3a881187d7bf381b0708d3e0ef2539f5f0b4d41032275f8513933d4ec06a4d51'
ARMS = ('Base','Key4','KeysOnly','Detail32','Detail8')
SEEDS = hit.SEEDS


def bind(cache,archive,source,probe,values):
    meta,cases,pilot,widths,ref,_ = pv.bind(cache,archive,source,probe)
    old = frozen.load(values/'setup.json')
    prior = frozen.load(values/'verified.json')
    assert digest(values/'verified.json')==F255 and prior['setup']==digest(values/'setup.json')
    assert all(old[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(pv.SPEC),old['observations'])
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta['code'].update(frozen.sources('path_detail','audit256','test_path_detail'))
    meta.update(f255=F255,spec_sha256=digest(SPEC))
    return meta,cases,pilot,widths,ref,prior['results']


def quantize(diff):
    maximum = diff.abs().amax(-1,keepdim=True)
    scale = torch.where(maximum>0,(maximum.double()/127).float(),1.)
    codes = (diff/scale).round().clamp(-127,127).to(torch.int8)
    return codes.contiguous(),scale.contiguous()


def encode(bank):
    """One detail per parent. Levels are packed from the finest pair upward."""
    children = bank.kv[:,:2*(bank.t-128),1,:]
    diff = ((children[:,0::2]-children[:,1::2])*.5).contiguous()
    assert diff.dtype==torch.float32 and diff.shape[2]==64
    codes,scale = quantize(diff)
    batch = len(children)//bank.h
    def size(t):
        assert t.untyped_storage().nbytes()==t.numel()*t.element_size()
        return t.untyped_storage().nbytes()//batch
    storage = dict(children=children.numel()*children.element_size()//batch,
                   details=size(diff),codes=size(codes),scales=size(scale))
    return {'Detail32':(diff,None),'Detail8':(codes,scale)},storage


def decode(live,ids,pick,leaf,depth,offsets,details,scale):
    """Only the initial cover, selected paths and detail tensors enter this read."""
    current = live[torch.arange(len(ids),device=ids.device)[:,None],pick]
    parts = [live]
    for step in range(len(offsets)-1):
        # For a level-d parent, all details for levels 1..d-1 precede its row.
        level = (depth.long()-step).clamp_min(1)
        index = offsets[level]-offsets[1]+(leaf.long()>>level)
        delta = details[ids,index].float()
        if scale is not None:
            delta = delta*scale[ids,index]
        right = ((leaf.long()>>(level-1))&1).bool()
        change = torch.where(right[...,None],-delta,delta)
        change = change.masked_fill((depth<=step)[...,None],0)
        parts.append(current-change)
        current = current+change
    return torch.cat([*parts,current],1)


def outputs(split,obs=None):
    bank = split.bank
    out = dict(Base=pv.read(split.coarse,split.live),KeysOnly=split.keys(),
               Key4=pv.read(split.exact,bank.vectors(split.a,split.l,1)))
    payloads,storage = encode(bank)
    args = (split.live,bank.ids,split.pick,split.leaf,split.depth,bank.offsets)
    decoded = {}
    for a,payload in payloads.items():
        values = decode(*args,*payload)
        out[a] = pv.read(split.exact,values)
        if obs is not None:
            decoded[a] = values
    if obs is not None:
        # Separate live cover and payload tensors must suffice even if backing V is lost.
        original = bank.kv
        try:
            bank.kv = original.clone()
            bank.kv[:,:,1].fill_(torch.nan)
            for a,payload in payloads.items():
                check = pv.read(split.exact,decode(*args,*payload))
                obs['poison'].extend((check-out[a]).abs().amax(-1).tolist())
        finally:
            bank.kv = original
    return out,storage,decoded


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
        split = pv.Split(bank)
        out,storage,decoded = outputs(split,obs)
        assert work.setdefault('storage',storage)==storage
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
            assert not any(audit255.cover(split))
            obs['identity'].extend((out['Detail32']-out['Key4']).abs().amax(-1).tolist())
            obs['damage'].append(float((out['KeysOnly']-out['Key4']).abs().max()))
            for k in (0,b.index(4)):
                for a,v in decoded.items():
                    truth,errors = audit256.direct(z[b[k]].cpu().numpy(),p[k],split,k,v,a=='Detail8')
                    obs['decoded'].extend(errors)
                    obs['direct'].append(float(abs(out[a][k].cpu().numpy()-truth).max()))
        del split,bank,residual,z,out,decoded
    return {a:np.concatenate(raw[a]) for a in ARMS},dict(work)


def edits(m,row,tokens,obs):
    q = row['target']-1
    def predict(x):
        bank,residual,_ = search.setup_bank(m,x,[0],[q])
        y = outputs(pv.Split(bank))[0]
        return torch.stack([search.path.logits(m,residual,y[a]) for a in ARMS])
    x = tokens[None].long().cuda()
    old = predict(x)
    x[:,q+1:] = (x[:,q+1:]+53)%256
    new = predict(x)
    x[:,q] = (x[:,q]+61)%256
    alt = predict(x)
    obs['future'].extend((old-new).abs().amax((1,2)).tolist())
    obs['visible'].extend((new-alt).abs().amax((1,2)).tolist())


def thresholds(flips,cost,compressed,raw):
    return dict(churn=flips<=5,cost=cost<=.05,bytes=raw>0 and 100*compressed<=15*raw)


def synthetic():
    def meets(n=5,c=.05,b=15):
        return all(thresholds(n,c,b,100).values())
    diff = torch.tensor([[.5,1.5,-2.5,127.],[0.,0.,0.,0.]])
    code,scale = quantize(diff)
    # Left then right. At the first split live=2 gives 3,1. The left pair is 6,0.
    v = decode(torch.tensor([[[2.]]]),torch.tensor([[0]]),torch.tensor([[0]]),
               torch.tensor([[1]]),torch.tensor([[2]]),torch.tensor([0,4,6]),
               torch.tensor([[[3.],[0.],[1.]]]),None)
    return [meets(),not meets(n=6),not meets(c=.051),not meets(b=16),
            code.tolist()==[[0,2,-2,127],[0,0,0,0]],scale.tolist()==[[1.],[1.]],
            v.flatten().tolist()==[2.,1.,6.,0.],code.dtype==torch.int8]


def preflight(archive,cases,pilot,widths,ref,prior):
    obs = hit.input_checks(cases,pilot,widths)
    obs['decision'] = [int(not ok) for ok in synthetic()]
    for s in SEEDS:
        prev = prior[s]['records']
        obs['dense'].append(ref[s]['Dense']['both'])
        obs['gain'].append(prev['KeysOnly']['correct_bits']-prev['Key4']['correct_bits'])
        m = search.tree.install(frozen.frozen(archive,int(s)),'Recent')
        evaluate(m,pilot,obs)
        edits(m,pilot[0][0],pilot[1][0,0,0],obs)
        print(s,'pilot',max(obs['direct']),max(obs['identity']),max(obs['decoded']),flush=True)
        del m
    return shift.observations(frozen.load(SPEC),obs)


def analyze(rows,raw,work,ref,old):
    if old:
        for a,y in raw.items():
            target = np.asarray(old['records'][a]['scores'])
            np.testing.assert_allclose(y,target,rtol=0,atol=1e-6)
            raw[a] = target
    errors = {a:pv.agreement(raw[a],np.asarray(ref['records'][a]['scores'])) for a in ARMS[:3]}
    errors['identity'] = pv.agreement(raw['Detail32'],raw['Key4'])
    storage = work.pop('storage')
    assert work==ref['work']
    draw = np.random.default_rng(256).integers(0,256,(5000,256))
    short = np.asarray([r['gap']<1024 for r in rows])
    saved = {}
    mask = hit.rescued(raw)
    count = int(mask.sum())
    for a,y in raw.items():
        item = saved[a] = dict(scatter.group(rows,y),scores=y.tolist(),
                vs={b:pv.paired(y,raw[b],draw) for b in hit.ENDPOINTS},
                retained=int(hit.wins(y)[mask].sum()))
        for k,use in (('short',short),('long',~short)):
            item[k] = scatter.group([r for r,t in zip(rows,use,strict=True) if t],y[use])
    result = saved['Detail8']['vs']['Key4']
    tests = thresholds(result['won']+result['lost'],result['cost'],
                       storage['codes']+storage['scales'],storage['children'])
    return dict(records=saved,conditions=tests,passed=all(tests.values()),rescued=count,
                errors=errors,work=work,storage=storage)


@torch.inference_mode()
def main(mode,out,cache,archive,source,probe,values):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info,cases,pilot,widths,ref,prior = bind(cache,archive,source,probe,values)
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
        result = analyze(cases[0],raw,work,prior[s],previous['results'][s] if replay else None)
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
