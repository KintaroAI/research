"""F153. Rebuild using the short-run auditor, then score native 8192-byte rows."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

import check_story_depth as short

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00141-story-long.json'
T=8192
B=2
ARMS=('Dense','Cross')
SEEDS=(1461,1462)
digest=short.digest


def read(p):
    return json.loads(p.read_text())


def independent_schedule():
    n=np.arange(1,100001,dtype=np.float64)
    rate=.00012*np.minimum(1,n/1000)
    c=(n[70000:]-70000)/30000
    rate[70000:]=.000012+.000108*np.cos(np.pi*c/2)**2
    return sha256(rate.astype('<f4')).hexdigest()


def inputs(out,cache,prior,rates):
    info=read(out/'setup.json')
    assert info['prior149']==digest(prior/'setup.json') and info['prior148']==digest(rates/'verified.json')
    assert info['schedule']==independent_schedule() and read(rates/'verified.json')['trial']
    assert info['shape']==[2,8192] and info['gpu']==torch.cuda.get_device_name()
    assert info['torch']==torch.__version__
    assert all(digest(HERE/(k+'.py'))==v for k,v in info['files'].items())
    data,manifest=short.corpus(cache)
    with patch.multiple(short,SPEC=SPEC,B=B,T=T):
        draws={str(s):short.draw_sha(s) for s in SEEDS}
        short.preflight(info,manifest,draws)
    prev=read(prior/'setup.json')
    for split in ('train','validation','report'):
        assert manifest[split]==prev['corpus'][split]
    reserved=set()
    for k,n in (('validation',64),('report',1024),('train',200000)):
        raw=np.fromfile(cache/(k+'.bin'),np.uint8)
        x=raw[:-1].reshape(n,T)
        y=raw[1:].reshape(n,T)
        assert reserved.isdisjoint(sha256(row).digest() for row in y)
        if k!='train':
            reserved.update(sha256(row).digest() for row in y)
            assert np.array_equal(x,data[k][0].numpy().reshape(n,T))
            assert np.array_equal(y,data[k][1].numpy().reshape(n,T))
            data[k]=tuple(v.reshape(n,T).cuda() for v in data[k])
    for arm in ARMS:
        assert info['fits'][arm]['initial']==prev['fits'][arm]['initial']
        assert len(info['fits'][arm]['future'])==5
        assert info['attention'][arm]['n']==256 and info['attention'][arm]['max_error']<1.e-8
    return data,info


@torch.inference_mode()
def score(model,data,obs,erase=False):
    x,y=data
    blocks=[]
    correct=0
    for i in range(0,len(x),B):
        a,b=x[i:i+B],y[i:i+B]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=model(a,erase=erase)
            if not i:
                for cuts in ([1,127],[128,129],[2048,4096],[7935,8191]):
                    keep=torch.arange(T,device='cuda')[None,:]<x.new_tensor(cuts)[:,None]
                    changed=model(torch.where(keep,a,255-a),erase=erase)
                    assert torch.equal(z[keep],changed[keep]) and not torch.equal(z[~keep],changed[~keep])
        ce=torch.nn.functional.cross_entropy(z.float().transpose(1,2).contiguous(),b,reduction='none')
        # Class-strided log_softmax reductions need not round identically.
        if not i:
            d=z.double()
            ref=d.logsumexp(-1)-d.gather(-1,b.unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(ce.double(),ref,rtol=2e-6,atol=2e-6)
        correct=correct+(z.argmax(-1)==b).sum()
        blocks.append(ce)
    bits=torch.cat(blocks).double().cpu().numpy()/math.log(2)
    assert np.isfinite(bits).all() and bits.shape==(len(x),T)
    stats=dict(bpb=float(bits.mean()),edge=float(bits.reshape(-1,128)[:,:16].mean()),
               accuracy=float(correct)/bits.size)
    for k,v in stats.items():
        if erase and k!='bpb':
            continue
        assert abs(v-obs[k])<(1e-12 if k=='accuracy' else 2e-6),(k,v,obs[k])
    return stats,bits.reshape(-1,65536).mean(1)


def paired(left,right,x,y):
    assert len(x)==len(y)==128
    delta=y-x
    samples=np.random.default_rng(146).choice(delta,size=(2000,128)).mean(1)
    change=right['bpb']-left['bpb']
    assert abs(delta.mean()-change)<1e-12
    return dict(bpb=change,ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                within_margin=bool(change<=.05))


def stable(raw,fit):
    curve=[v['bpb'] for v in raw['validation']]
    for i,v in enumerate(curve):
        if v<=1.5 and max(curve[i:])>=v+.5:
            return False
    return curve[-1]<=1.5 and fit['final']['bpb']<=1.5


def audit(out,cache,prior,rates):
    data,info=inputs(out,cache,prior,rates)
    report=data['report']
    example=report[0][0].cpu()
    fits,pairs,losses={},{},{}
    for seed in SEEDS:
        keys=[f'{a}-{seed}' for a in ARMS]
        if not any((out/(k+'.json')).exists() for k in keys):
            continue
        records={k:read(out/(k+'.json')) for k in keys}
        valid2,valid4=set(short.TIMES),set(short.TIMES)
        for arm,key in zip(ARMS,keys):
            row=records[key]
            assert row['source']==info['source']
            with patch.multiple(short,B=B,T=T):
                valid,milestone=short.check_record(row,arm,seed,info['draws'][str(seed)],info['corpus']['bigram'])
            valid2.intersection_update(valid)
            valid4.intersection_update(t for t in short.TIMES if str(t) in row['clock']
                                       and 0<=row['clock'][str(t)]['seconds']-t<=4)
            fits[key]=dict(milestone=milestone,peak_MiB=row['peak_MiB'])
        clock=max(valid4,default=None)
        strict=max(valid2,default=None)
        sections={'final':'final'}
        if clock:
            sections['clock']=str(clock)
        if strict and strict!=clock:
            sections['strict']=str(strict)
        for arm,key in zip(ARMS,keys):
            row,fit=records[key],fits[key]
            losses[key]={}
            for part,tag in sections.items():
                ckpt=out/f'{key}-{tag}.pt'
                model=short.load_model(ckpt,arm)
                final=part=='final'
                obs=row[part] if final else row['clock'][tag]
                if final:
                    fit['fp64_error']=short.fp64_check(model,arm,example)
                model.cuda()
                stats,losses[key][part]=score(model,report,obs)
                fit[part]=dict(**stats,step=obs['step'],bytes=B*T*obs['step'],seconds=obs['seconds'],
                               checkpoint_sha=digest(ckpt))
                if final:
                    fit['validation'],_=score(model,data['validation'],row['validation'][-1])
                    if arm=='Cross':
                        fit['erased'],_=score(model,report,dict(bpb=obs['erased_bpb']),erase=True)
                        fit['erased_delta']=fit['erased']['bpb']-stats['bpb']
                print(key,tag,stats)
            fit['stable']=stable(row,fit)
        left,right=keys
        ratio=fits[left]['final']['seconds']/fits[right]['final']['seconds']
        pair=dict(seconds=clock,seconds_strict=strict,speed=ratio,
                  healthy=all(fits[k]['stable'] for k in keys))
        for part in sections:
            pair[part]=paired(fits[left][part],fits[right][part],losses[left][part],losses[right][part])
        pair['passes']=bool(pair['healthy'] and ratio>=1.25 and clock and
                            pair['final']['within_margin'] and pair['clock']['within_margin'])
        print(seed,pair)
        pairs[str(seed)]=pair
    assert '1461' in pairs
    result=dict(fits=fits,pairs=pairs,setup_sha=digest(out/'setup.json'),blocks=losses,
                passes=len(pairs)==2 and all(p['passes'] for p in pairs.values()))
    (out/'verified.json').write_text(json.dumps(result,allow_nan=False,default=np.ndarray.tolist)+'\n')


if __name__=='__main__':
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        audit(*map(Path,sys.argv[1:]))
