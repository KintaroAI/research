"""F221. Give the early story the positions of the late story before adding history."""
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import sys

import numpy as np
import torch
import torch.nn.functional as F

import crossed
from crossed_graph import write, digest
import native_retry as pin
import prompt_shift as shift

names, files, old = pin.names, pin.files, pin.old
SPEC = files.HERE.parent/'tasks/00209-name-place.json'
VIEWS = ('Early', 'Phase', 'Late')
T, OFFSET = shift.T, shift.SHIFT


@contextmanager
def place(view):
    if view not in VIEWS:
        raise ValueError(view)
    if view == 'Phase':
        original = crossed.sinusoid
        with patch.object(crossed, 'sinusoid', lambda w,d: original(w,d)[OFFSET:]):
            yield
    else:
        yield


def direct(model, tokens, positions):
    """Unmodified F202 layers, inject position codes explicitly."""
    assert model.order is None and model.inv is None
    x = model.embed(tokens) + positions
    for layer in model.layers:
        x = layer(x, model.kind)
    return F.linear(model.norm(x), model.embed.weight)


def bind(cache, prior, recall, root, placement):
    assert torch.cuda.device_count()==1 and '3090' in torch.cuda.get_device_name()
    assert torch.are_deterministic_algorithms_enabled() and torch.get_float32_matmul_precision()=='highest'
    assert files.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert digest(root/'setup.json')==pin.F202 and names.probe.T==names.audit.WIDTH==T
    cfg, s = (files.load(f/'setup.json') for f in (root,placement))
    assert cfg['torch']==s['torch']==str(torch.__version__)
    assert digest(old.SPEC)==cfg['spec_sha256'] and digest(shift.SPEC)==s['spec_sha256']
    assert cfg['prior']==digest(prior/'verified.json') and s['fixture']==digest(prior/'setup.json')
    assert cfg['recall']==s['recall']==digest(recall/'verified.json')
    for group in (s['code'], cfg['sources'],cfg['source']):
        assert files.sources(*group)==group
    assert digest(placement/'verified.json')==digest(placement/'scores.json')
    assert files.load(placement/'verified.json')['setup']==digest(placement/'setup.json')
    assert s['report']==digest(cache/'report.bin')==files.STREAM['report']
    report = np.fromfile(cache/'report.bin',np.uint8)
    all_rows, fixture = names.fixtures(prior)
    rows, x = all_rows[256:512], fixture[256:512].contiguous()
    assert len(rows)==256 and x.shape==(256,2,2,T)
    assert not x[...,T-OFFSET:].any()
    changed,y = shift.move(rows,x[...,:T-OFFSET],report)
    assert changed==s['rows'] and sha256(y.contiguous().numpy()).hexdigest()==s['stream']
    assert not any(shift.audit217.check_inputs(rows,x[...,:T-OFFSET].numpy(),changed,report,s['stream']))
    assert torch.equal(y[...,OFFSET:],x[...,:T-OFFSET])
    models, signatures, reference = {}, {}, {}
    for seed in old.SEEDS:
        for arm in ('Dense','Key'):
            name = f'{arm}-{seed}'
            signatures[name],models[name],saved = pin.restore(root,seed,arm,cfg)
            reference[name] = np.asarray(saved['scores'])
            assert saved['measure']==names.measure(reference[name],rows[:128])
    code = files.sources(*s['code'],*cfg['sources'],*cfg['source'],'native_retry','audit219','name_place')
    evidence = dict(spec_sha256=digest(SPEC), training=pin.F202, checkpoints=signatures,
                    code=code, version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                    inputs=s['stream'], shifted=digest(placement/'verified.json'))
    return evidence,models,reference,dict(Early=(rows,x),Phase=(rows,x),Late=(changed,y))


def qualify(models, reference, streams):
    rows,x=streams['Early']
    orig = crossed.sinusoid(256,torch.device('cuda'))
    positions = [r[k] for r in rows for k in ('first','target')]
    assert max(positions)+4 <= T-OFFSET
    with place('Phase'):
        shifted = crossed.sinusoid(256,torch.device('cuda'))[:T]
        assert torch.equal(shifted[positions],orig[[i+OFFSET for i in positions]])
    before,after,manual,delta,drifts=[],[],[],[],{}
    for key,m in models.items():
        raw = names.probe.score(m,rows[:128],x[:128])
        drifts[key]=pin.drift(raw,reference[key])
        for view,(cases,z) in streams.items():
            for offset in (0,128):
                pilot=[next(i for i in range(offset,offset+128)
                            if (cases[i]['pair'][0][0]==cases[i]['pair'][1][0])==same)
                       for same in (True,False)]
                pair=[cases[i] for i in pilot]
                inputs=z[pilot].contiguous()
                tokens=inputs.flatten(0,2).long().cuda()
                pos=torch.arange(T,device=tokens.device)
                with place(view):
                    base=m(tokens)
                    first=names.probe.score(m,pair,inputs)
                    check=names.audit.log_scores(m,pair,inputs.numpy(),False,'cuda')
                    for j in range(4):
                        starts=tokens.new_tensor([r['target']+j for r in pair]).repeat_interleave(4)
                        keep=pos[None,:]<starts[:,None]
                        alt=m(torch.where(keep,tokens,(tokens+41)%256))
                        diff=(base-alt).abs().amax(-1).cpu().numpy()
                        for i,r in enumerate(pair):
                            if j<len(r['pair'][0]):
                                cut=r['target']+j
                                group=diff[4*i:4*i+4]
                                before.append(float(group[:,:cut].max()))
                                after.append(float(group[:,cut].min()))
                        del alt
                delta.append(float(abs(first-check).max()))
                if view=='Phase':
                    manual.append((direct(m,tokens,orig[OFFSET:OFFSET+T])-base).abs().max().item())
                del base
        print(key, drifts[key], flush=True)
    local=[d for key,d in drifts.items() if key.endswith('1462')]
    cross=[d for key,d in drifts.items() if key.endswith('1461')]
    dense=[d['both'] for key,d in drifts.items() if key.startswith('Dense')]
    spec=files.load(SPEC)
    values=[(0,4),(0,1024),(0,512),(sum(d['flips'] for d in local),256),
            (max(d['maximum'] for d in local),256),(max(d['flips'] for d in cross),2),
            (max(d['mean'] for d in cross),2),(min(dense),2),
            (max(before),len(before)),(min(after),len(after)),(max(manual),len(manual)),(max(delta),len(delta))]
    gates=spec['input']+spec['control']+spec['measurement']
    obs=[dict(group=g['group'],metric=g['metric'],value=float(v),count=n)
         for g,(v,n) in zip(gates,values,strict=True)]
    return dict(drifts=drifts,observations=obs)


def contrasts(values):
    draws=np.random.default_rng(221).integers(0,128,(5000,128))
    out={}
    for name, tests in values.items():
        out[name]={}
        for gap,sl in shift.GAPS.items():
            raw={a:np.asarray(d['scores'])[sl] for a,d in tests.items()}
            row={}
            for a,b in [('Phase','Early'),('Late','Phase'),('Late','Early')]:
                d=shift.paired(raw[a],raw[b],draws)
                assert d['won']-d['lost']==tests[a][gap]['both']-tests[b][gap]['both']
                row[a+'-'+b]=d
            early,phase,late=[shift.retry.src.pairs(raw[v]).astype(bool) for v in VIEWS]
            row['new_late']=int((late&~early).sum())
            row['shared_rescues']=int((late&~early&phase).sum())
            out[name][gap]=row
    return out


def judge(values, comparisons):
    status={}
    for seed in old.SEEDS:
        d=values[f'Dense-{seed}']
        early,phase,late=[d[v]['far']['both'] for v in VIEWS]
        effect=late-early
        lo=comparisons[f'Dense-{seed}']['far']['Phase-Early']['ci'][0]
        test=dict(qualified=late>=80 and effect>=20,added=effect,phase_gain=phase-early,
                  fraction=(phase-early)/effect if effect else None,lower=lo,
                  passed=5*(phase-early)>=4*effect and lo>0)
        test['key']={gap:5*values[f'Key-{seed}']['Late'][gap]['both']>=4*d['Late'][gap]['both']
                     for gap in shift.GAPS}
        status[str(seed)]=test
    decision='inconclusive' if not all(t['qualified'] for t in status.values()) else (
             'success' if all(t['passed'] for t in status.values()) else 'negative')
    return dict(starts=status,decision=decision)


@torch.inference_mode()
def main(mode,out,*args):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    evidence,models,reference,streams=bind(*args)
    out.mkdir(exist_ok=True, parents=True)
    path=out/'setup.json'
    if mode=='preflight':
        checks=qualify(models,reference,streams)
        print(checks['observations'])
        write(path,dict(**evidence,**checks))
        return
    initial=files.load(path)
    assert all(initial[k]==v for k,v in evidence.items())
    pin.audit219.admitted(initial,files.load(SPEC))
    assert mode in ('run','verify')
    replay=mode=='verify'
    if replay:
        previous=files.load(out/'scores.json')
    data={}
    for name,m in models.items():
        results=data[name]={}
        for view,(rows,x) in streams.items():
            with place(view):
                if replay:
                    check=names.audit.log_scores(m,rows,x.numpy(),False,'cuda')
                    raw=np.array(previous['records'][name][view]['scores'])
                    np.testing.assert_allclose(raw,check,rtol=0,atol=1e-6)
                else:
                    raw=names.probe.score(m,rows,x)
            assert raw.shape==(256,2,2) and np.isfinite(raw).all()
            if view=='Early':
                assert initial['drifts'][name]==pin.drift(raw[:128],reference[name])
            info=results[view]=dict(scores=raw.tolist())
            for gap,sl in shift.GAPS.items():
                info[gap]=shift.describe(raw[sl],rows[sl])
            print(name,view,info['medium']['both'],info['far']['both'],flush=True)
    comparisons=contrasts(data)
    obj=dict(setup=digest(path),records=data,comparisons=comparisons,summary=judge(data,comparisons))
    if replay:
        assert obj==previous
    write(out/('verified.json' if replay else 'scores.json'),obj)
    print(obj['summary'])


if __name__=='__main__':
    torch.use_deterministic_algorithms(True)
    with old.pilot.native.native():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
