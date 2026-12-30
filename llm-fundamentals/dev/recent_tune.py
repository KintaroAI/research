"""F238. Native Recent updates and a full fourth-layer diagnostic without retraining."""
from collections import defaultdict
import gc
from hashlib import sha256
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import audit230
import audit238
import crossed
from crossed_graph import digest, write
import forest_attention as tree
import fold_tune as previous

frozen,train,shift,scatter = previous.frozen,previous.train,previous.shift,previous.scatter
SEEDS,GAPS,PROBES = previous.SEEDS,previous.GAPS,previous.PROBES
SPEC = frozen.HERE.parent/'tasks/00226-recent-tune.json'
F230 = 'b39ab33e11def190b178b7fd32e654ec1157f955126cb549259f7fa403a45573'
F231 = '4a622785b78c3162c655d9dce97f1f72e27efd1a5aa1217bdedfe8dc8d0d5bbc'
F234 = '1868e6708816231a718e78af333bcfc5e0d2b9c8fa410f754a87a91e2f03c81f'
NATIVE,DIAG = 'Recent','FullLast'
B,T = tree.B,train.T
original_levels = tree.levels


def install(m,arm):
    """Keep the first three layers. FullLast restores the original fourth forward."""
    if arm not in (NATIVE,DIAG):
        raise ValueError(arm)
    tree.install(m,NATIVE)
    if arm==DIAG:
        m.layers[-1].forward = MethodType(crossed.Layer.forward,m.layers[-1])
    return m


def training_levels(x):
    """Keep each intermediate reduction in FP32, casting only the copies for attention."""
    assert x.dtype==torch.bfloat16
    for node in original_levels(x.float()):
        yield node.to(x.dtype)


def explicit(z,prior):
    """One head, final block. Average raw positions directly by independent F230 widths."""
    flat = z[0,:,0]
    old = len(flat)//B-1-prior
    chunks,counts = [],[]
    start = 0
    for width in audit230.ranges(old,NATIVE):
        end = start+width*B
        chunks.append(flat[start:end,1:].view(B,width,2,64).mean(1))
        counts.extend([width]*B)
        start = end
    assert start==old*B
    k,v = torch.cat([*chunks,flat[start:,1:]]).unbind(1)
    scores = flat[-B:,0]@k.T/8 + z.new_tensor(counts+[1]*(len(flat)-start)).log()
    mask = torch.ones_like(scores,dtype=torch.bool).triu(len(k)-B+1)
    return scores.masked_fill(mask,-torch.inf).softmax(1)@v


def derivative(prior,device='cuda',length=T):
    z = torch.randn(1,length,1,3,64,generator=torch.Generator(device=device).manual_seed(238+prior),
                    device=device,dtype=torch.bfloat16,requires_grad=True)
    h = z.detach().double().requires_grad_(True)
    direction = torch.randn(B,64,generator=torch.Generator(device=device).manual_seed(2380+prior),
                            device=device,dtype=z.dtype)
    with patch.object(tree,'levels',training_levels):
        y = tree.attend(z,prior,NATIVE)[0,-B:]
    ref = explicit(h,prior)
    grad, = torch.autograd.grad(y,z,direction)
    oracle, = torch.autograd.grad(ref,h,direction.double())
    def rel(a,b):
        assert b.norm()>0
        return float(((a.double()-b).norm()/b.norm()).detach())
    return rel(y,ref),[rel(a,b) for a,b in zip(grad.unbind(3),oracle.unbind(3),strict=True)]


@torch.inference_mode()
def direct_last(m,x):
    """Compare actual fourth-layer attention to full FP64 on the same projected inputs."""
    last = m.layers[-1]
    buf = []
    a = last.qkv.register_forward_hook(lambda mod,args,y:buf.append(y))
    b = last.out.register_forward_pre_hook(lambda mod,args:buf.append(args[0]))
    try:
        m(x)
    finally:
        a.remove()
        b.remove()
    z,y = buf
    q,k,v = z[0].double().reshape(z.size(1),4,3,64).transpose(0,1).unbind(2)
    errors = []
    for i in (18,z.size(1)-129,z.size(1)-1):
        scores = q[:,i:i+1]@k[:,:i+1].transpose(1,2)/8
        expected = scores.softmax(2)@v[:,:i+1]
        errors.append(float((y[0,i]-expected.flatten()).abs().max()))
    return errors


def fixtures(cache,archive,late,ordinary,placement,fresh,canopy,tuned,window):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta,inputs,probes,report,_ = previous.fixtures(cache,archive,late,ordinary,placement,fresh)
    source,controls = previous.source(tuned,F231)
    assert all(v==source[k] for k,v in meta.items())
    a,old = previous.source(canopy,F230)
    b,recent = previous.source(window,F234)
    assert a['stream']==meta['shift'] and b['stream']==meta['scatter']
    for setup in (a,b):
        assert setup['weights']==meta['weights']
        assert setup['code']==frozen.sources(*setup['code'])
        meta['code'].update(setup['code'])
    meta['code'].update(frozen.sources('recent_tune','audit238','forest_attention','audit230'))
    meta.update(spec_sha256=digest(SPEC),canopy=F230,continuation=F231,window=F234)
    return meta,inputs,probes,report,controls['results'],dict(shift=old['results'],scatter=recent['results'])


def measure(m,arm,probes,report,saved=None):
    # F231's exact scoring and independent replay, replacing only the installer.
    with patch.object(previous,'fold',SimpleNamespace(install=install)):
        return previous.measure(m,arm,probes,report,saved)


def preflight(out,archive,meta,inputs,probes,report,controls,old):
    checks = defaultdict(list)
    baseline,pilots = {},{}
    for prior in (1,4):
        value,grads = derivative(prior)
        checks['output'].append(value)
        checks['gradient'].extend(grads)
    for s in SEEDS:
        idx = np.random.default_rng(231000+int(s)).permutation(200000)[:10000]
        assert sha256(idx).hexdigest()==meta['orders'][s]['order']
        assert sha256(inputs[s].numpy()).hexdigest()==meta['orders'][s]['bytes']
        checks['schedule'].extend((train.schedule(s)!=idx).tolist())
        for key in ('0','5000'):
            for p in PROBES:
                for g in GAPS:
                    scores = controls[s][key]['Dense'][p][g]
                    checks['dense'].append(scores['both'])
                    checks['effect'].append(scores['median'])
        m = install(frozen.frozen(archive,int(s)),NATIVE).train().requires_grad_(True)
        with patch.object(tree,'levels',training_levels):
            pilots[s] = train.pilot(m,inputs[s][:24].cuda())
        for group in ('future','visible','optimizer'):
            checks[group].append(pilots[s][group])
        print('Disposable',s,pilots[s],flush=True)
        del m
        gc.collect()
        tree.geometry.cache_clear()
        m = frozen.frozen(archive,int(s))
        baseline[s] = {}
        for arm in (NATIVE,DIAG):
            install(m,arm)
            if arm==DIAG:
                checks['last'].extend(direct_last(m,report[:T].reshape(1,T)))
            rows,ids = probes['scatter']
            sample = [0,128]
            pilot = scatter.check_pilot(m,[rows[i] for i in sample],ids[sample])
            for k in ('visible','future'):
                checks[k].append(pilot[k])
            repeated = scatter.score(m,[rows[i] for i in sample],ids[sample],independent=True)
            item = baseline[s][arm] = measure(m,arm,probes,report)
            errors = abs(np.asarray(item['scatter']['scores'])[sample]-repeated).ravel()
            checks['audit'].extend(errors)
            assert pilot['score']<=1e-6
            previous.show(s,0,arm,item)
            if arm==NATIVE:
                ref = old['shift'][s][arm]
                checks['text'].extend(abs(np.array(item['text']['windows'])-ref['text']['windows']))
                for p in PROBES:
                    saved = old[p][s][arm]
                    checks[p].extend(abs(np.array(item[p]['scores'])-saved['scores']).ravel())
                    for g in GAPS:
                        checks['wins'].append(abs(item[p][g]['both']-saved[g]['both']))
            else:
                for p in PROBES:
                    for g in GAPS:
                        checks['full'].append(item[p][g]['both'])
                        checks['effect'].append(item[p][g]['median'])
        del m
    spec = frozen.load(SPEC)
    obs = shift.observations(spec,checks)
    print('Admission',obs,flush=True)
    write(out/'initial.json',baseline)
    write(out/'setup.json',dict(**meta,observations=obs,pilots=pilots,initial=digest(out/'initial.json')))
    assert shift.admitted(spec,obs)


def compare(results,controls,draws):
    changes = {}
    for s,data in results.items():
        initial,end = data['0'],data['5000']
        dense,fold = (controls[s]['5000'][a] for a in train.ARMS)
        contrasts = dict(start=(end[NATIVE],initial[NATIVE]),dense=(end[NATIVE],dense),
                         fold=(end[NATIVE],fold),initial_full=(initial[DIAG],initial[NATIVE]),
                         final_full=(end[DIAG],end[NATIVE]),both_full=(end[DIAG],initial[DIAG]))
        changes[s] = {k:previous.comparison(x,y,draws) for k,(x,y) in contrasts.items()}
    return changes


def decide(results,controls,changes):
    records = {}
    for s,rows in results.items():
        before,after = (rows[k][NATIVE] for k in ('0','5000'))
        anchors = [controls[s][k]['Dense'] for k in ('0','5000')]
        stat = records[s] = {}
        text = changes[s]['start']['text']
        stat['gain'] = text['diff']<=-.005 and text['ci'][1]<0
        stat['guard'] = all(after['text']['bpb']<=a['text']['bpb']+.03 for a in anchors)
        for p in PROBES:
            for g in GAPS:
                n = after[p][g]['both']
                initial = before[p][g]['both']
                ok = all(5*n>=4*anchor[p][g]['both'] for anchor in anchors)
                if g=='far' and 5*initial<4*anchors[0][p][g]['both']:
                    ok &= n>initial
                stat[p+'-'+g] = ok and after[p][g]['median']>0
    return dict(checks=records,decision='success' if all(all(r.values()) for r in records.values())
                else 'negative')


def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('Verification must be enabled')
    out.mkdir(parents=True,exist_ok=True)
    meta,inputs,probes,report,controls,old = fixtures(cache,archive,*sources)
    if mode=='preflight':
        return preflight(out,archive,meta,inputs,probes,report,controls,old)
    assert mode in ('run','verify')
    setup = frozen.load(out/'setup.json')
    assert all(v==setup[k] for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),setup['observations'])
    assert setup['initial']==digest(out/'initial.json')
    baseline = frozen.load(out/'initial.json')
    verify = mode=='verify'
    saved = frozen.load(out/'scores.json') if verify else None
    fits,results = {},{}
    for s in SEEDS:
        key = s+'-Recent'
        path = out/(key+'.json')
        if not verify:
            tree.geometry.cache_clear()
            m = install(frozen.frozen(archive,int(s)),NATIVE).train().requires_grad_(True)
            with patch.object(tree,'levels',training_levels):
                fit = train.fit(out,m,key,inputs[s])
            del m
            gc.collect()
            write(path,dict(order=meta['orders'][s],**fit))
        info = frozen.load(path)
        assert info['order']==meta['orders'][s]
        fits[key] = digest(path)
        records = results[s] = {'0':baseline[s]}
        for i in ([0,*train.SAVE] if verify else train.SAVE):
            k = str(i)
            records[k] = {}
            m = frozen.frozen(archive,int(s))
            if i:
                pt = out/f'{key}-{k}.pt'
                assert digest(pt)==info['states'][k]
                m.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
            for arm in ((NATIVE,DIAG) if i in (0,train.STEPS) else (NATIVE,)):
                ref = saved['results'][s][k][arm] if verify else None
                entry = records[k][arm] = measure(m,arm,probes,report,ref)
                previous.show(s,i,arm,entry)
            del m
    changes = compare(results,controls,previous.draws(probes))
    record = dict(setup=digest(out/'setup.json'),fits=fits,results=results,changes=changes,
                  summary=decide(results,controls,changes))
    if verify:
        assert record==saved
        write(out/'audit.json',audit238.check(out,sources[0],sources[3],sources[5]))
    write(out/('verified.json' if verify else 'scores.json'),record)
    print(mode,record['summary'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
