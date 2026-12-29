"""F195. Native 8K paired names. Reuse these exact rows in later reader comparisons."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import check_story_name as audit
from crossed_graph import digest, write
from story_normalized import normalized
import story_name as probe

SPEC = audit.HERE.parent/'tasks/00183-tree-recall.json'
INPUT = '8a63cc8bf16a7ca27b8462d770494fdca9beed95d7557788549e6cb2de9b2c05'
SEEDS = (1461,1462)
NATIVE = 8192
MAIN = slice(256,384)
FAR = slice(384,512)


def fixtures(prior):
    """Restore the same 512 paired stories and 32 pilot cases at 8K capacity."""
    evidence = probe.read(prior/'verified.json')
    info = probe.read(prior/'setup.json')
    assert evidence['setup']==digest(prior/'setup.json') and not evidence['failed']
    assert info['inputs']==INPUT and all(digest(audit.HERE/(k+'.py'))==v for k,v in info['code'].items())
    raw = probe.BASE/'data01.json'
    assert digest(raw)==info['selection']['data01']
    corpus = probe.read(raw)
    rows = info['rows']+info['pilot']
    assert len(set(r['doc'] for r in rows))==len(rows)==544
    assert [r['group'] for r in rows]==[g for g in range(4) for _ in range(128)]+[0]*32
    assert probe.T==audit.WIDTH==NATIVE
    x = probe.expand(rows,corpus)
    assert probe.fingerprint(x[:,:,:,:2048].contiguous().numpy())==INPUT
    np.testing.assert_array_equal(audit.contexts(rows,corpus),x.numpy())
    return rows,x


def bind(dense,prior,tree):
    assert probe.read(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    probe.configure()
    info = dict(spec_sha256=digest(SPEC),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                code={k:digest(audit.HERE/(k+'.py')) for k in ('tree_recall','crossed','story_normalized',
                      'story_name','check_story_name','check_story_depth','story_corpus')},
                selection=digest(prior/'verified.json'),inputs=INPUT,capacity=probe.T)
    models = {}
    files = {}
    for arm,root in (('Dense',dense),('Tree',tree)):
        record = probe.read(root/'verified.json')
        assert record['normalization']=='F151' and record['setup_sha']==digest(root/'setup.json')
        assert probe.read(root/'setup.json')['shape']==[2,8192]
        if arm=='Dense':
            assert record['qualified']
        else:
            assert record['healthy'] and record['prior_verified']==digest(dense/'verified.json')
        for seed in SEEDS:
            k = f'{arm}-{seed}'
            final = record['fits'][k]['final']
            assert final['step']==100000
            m = probe.reader(root,record,k).requires_grad_(False).cuda()
            assert m.kind==arm.lower() and all(len(b.qkv._forward_hooks)==1 for b in m.layers)
            assert sum(p.numel() for p in m.parameters())==3215872
            files[k] = final['checkpoint_sha']
            models[k] = m
    return dict(info, weights=files),models


def measure(raw,rows):
    stats,hit,_ = probe.measures(raw,rows)
    outcomes = audit.outcomes(raw,rows)
    audit.compare_stats(stats,audit.summary(outcomes))
    np.testing.assert_array_equal(hit,outcomes['both'])
    return stats


def compare(study,seed):
    intact,full,erased = [np.asarray(study[f'{a}-{seed}']['scores'])[MAIN]
                          for a in ('Tree','Dense','Erased')]
    def hits(x):
        return (x[:,0,0]>x[:,0,1]) & (x[:,1,1]>x[:,1,0])
    margin = hits(intact).astype(float)-hits(erased)
    draws = np.random.default_rng(195).integers(0,len(margin),(5000,len(margin)))
    ci = np.percentile(margin[draws].mean(1),[2.5,97.5])
    effect = np.median((intact[:,0,0]-intact[:,0,1]+intact[:,1,1]-intact[:,1,0])/2)
    assert hits(full).sum()>=80
    fraction = hits(intact).sum()/hits(full).sum()
    return dict(fraction=float(fraction),gain=float(margin.mean()),ci=ci.tolist(),
                passes=bool(fraction>=.80 and effect>0 and ci[0]>0))


@torch.inference_mode()
def preflight(models,rows,x):
    oracle,rev,prior = probe.controls(rows)
    assert oracle['both']==rev['reversed']==544 and prior['both']==0 and prior['accuracy']==.5
    pilots,medium = {},{}
    for k,m in models.items():
        r,y = rows[512:],x[512:]
        sample = probe.score(m,r,y)
        stats = measure(sample,r)
        gap = abs(sample[:2]-audit.log_scores(m,r[:2],y[:2].numpy(),False,'cuda')).max()
        future = probe.future_error(m,r[:2],y[:2])
        pad = abs(sample[:2]-probe.score(m,r[:2],y[:2],pad=97)).max()
        pilots[k] = dict(stats=stats,gap=float(gap),causal=float(max(future,pad)))
        print(k,'near control',pilots[k],flush=True)
        if k.startswith('Dense'):
            raw = probe.score(m,rows[MAIN],x[MAIN])
            medium[k] = measure(raw,rows[MAIN])
            print(k,'medium control',medium[k],flush=True)
    obs = [(0,4),(0,544),(0,544),(min(v['stats']['accuracy'] for v in pilots.values()),4),
           (min(v['both'] for v in medium.values()),2),(max(v['causal'] for v in pilots.values()),4),
           (max(v['gap'] for v in pilots.values()),4)]
    rules = probe.read(SPEC)
    observations = [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
                    for g,(v,n) in zip(rules['input']+rules['control']+rules['measurement'],obs,strict=True)]
    return dict(pilots=pilots,medium=medium,observations=observations)


def run(mode,out,dense,prior,tree):
    if not __debug__:
        raise RuntimeError('Leave data and measurement checks enabled')
    start = time.monotonic()
    info,models = bind(dense,prior,tree)
    rows,x = fixtures(prior)
    out.mkdir(parents=True,exist_ok=True)
    gate = out/'setup.json'
    if mode=='preflight':
        write(gate,dict(info,**preflight(models,rows,x)))
        return
    setup = probe.read(gate)
    assert all(setup[k]==v for k,v in info.items())
    assert mode in ('run','verify') and all(r['both']>=80 for r in setup['medium'].values())
    rows,x=rows[:512],x[:512]
    check = mode=='verify'
    saved = probe.read(out/'scores.json') if check else None
    fits = {}
    for seed in SEEDS:
        for arm in ('Dense','Tree','Erased'):
            erase = arm=='Erased'
            m = models[f'{"Tree" if erase else arm}-{seed}']
            k = f'{arm}-{seed}'
            if check:
                raw = np.array(saved['fits'][k]['scores'])
                with torch.inference_mode():
                    replay = audit.log_scores(m,rows,x.numpy(),erase,'cuda')
                np.testing.assert_allclose(raw,replay,atol=1e-6,rtol=0)
            else:
                raw = probe.score(m,rows,x,erase=erase)
            assert np.isfinite(raw).all() and raw.shape==(512,2,2)
            if erase:
                assert abs(raw[FAR,0]-raw[FAR,1]).max()<=1e-6
            stats = [measure(raw[i:i+128],rows[i:i+128]) for i in range(0,512,128)]
            if arm=='Dense':
                assert stats[2]==setup['medium'][k]
            fits[k] = dict(stats=stats,scores=raw.tolist())
            print(k,[v['both'] for v in stats],round(time.monotonic()-start,2),flush=True)
    pairs = {str(seed):compare(fits,seed) for seed in SEEDS}
    passed = all(v['passes'] for v in pairs.values())
    obj = dict(setup=digest(gate),fits=fits,contrasts=pairs,decision='success' if passed else 'negative')
    if check:
        assert saved==obj
    write(out/('verified.json' if check else 'scores.json'),obj)
    print(mode,obj['decision'],pairs)


if __name__=='__main__':
    with normalized(capacity=NATIVE):
        run(sys.argv[1],*map(Path,sys.argv[2:]))
