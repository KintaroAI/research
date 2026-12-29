"""F164. Layer-by-layer visibility, fixed F156 Dense weights and positions."""
from itertools import product
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from crossed_graph import digest, write
from crossed import HEAD, sinusoid
import landmark_reference as direct
import landmarks
import name_landmarks as source
from name_landmarks import SEEDS, audit, base, normalized, probe, read

SPEC = Path(__file__).resolve().parents[1]/'tasks/00152-sparse-layers.json'
PATTERNS = tuple(map(''.join,product('FC',repeat=4)))


def forward(model, x, pattern):
    assert pattern in PATTERNS and model.arm=='Dense'
    if 'C' in pattern:
        indices,mask = landmarks._layout(x,'Capitals')
    z = model.embed(x)+sinusoid(model.width,x.device)[:x.shape[1]]
    for option, layer in zip(pattern,model.layers,strict=True):
        if option=='F':
            z = layer(z,'dense')
        else:
            qkv = layer.qkv(layer.norm1(z)).unflatten(-1,(-1,3,HEAD))
            z = z + layer.out(landmarks._attend(qkv,indices,mask))
            z = z + layer.down(F.gelu(layer.up(layer.norm2(z)),approximate='tanh'))
    return F.linear(model.norm(z),model.embed.weight)


def explicit(model, x, pattern):
    # The F162 reference independently constructs weights, positions,
    # normalization, top ranks, causal masks and the direct softmax.
    masks = {k:direct._visible(x,arm) for k,arm in [('F','Full'),('C','Capitals')]}
    step = direct._attention
    seq = iter(pattern)
    def attend(qkv, _):
        return step(qkv,masks[next(seq)])
    with patch.object(direct,'_attention',attend):
        z = direct.forward(model,x,'Full')
    assert next(seq,None) is None
    return z


def bind(model, pattern):
    def call(x, erase=False):
        assert not erase
        return forward(model,x,pattern)
    return call


def inputs(cache,short,names,prior):
    assert read(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    info, rows, pilot, ids, old, fits = source.inputs(cache,short,names)
    check = read(prior/'verified.json')
    assert check['verdict']=='pass' and all(check[k]==v for k,v in info.items())
    assert check['setup']==digest(prior/'setup.json') and check['scores_sha']==digest(prior/'scores.json')
    source.qualified(read(prior/'setup.json'))
    info.update(spec_sha256=digest(SPEC),source=digest(Path(__file__)),prior=digest(prior/'verified.json'))
    return info,rows,pilot,ids,fits,check


def qualify(info):
    metrics = {(r['metric'],r['group']):r for r in info['observations']}
    spec = read(SPEC)
    rules = spec['input']+spec['control']+spec['measurement']
    assert len(metrics)==len(rules)==len(info['observations'])
    assert set(info['cases'])=={s+p for s in SEEDS for p in PATTERNS}
    for rule in rules:
        item = metrics[rule['metric'],rule['group']]
        x,y = item['value'],rule['limit']
        assert np.isfinite(x) and item['count']>=rule['min_count']
        assert {'==':x==y,'>=':x>=y,'<=':x<=y,'<':x<y}[rule['op']],item
    assert 0<info['seconds']<600


def setup(out,cache,short,names,prior):
    start = time.monotonic()
    assert not (out/'setup.json').exists()
    info,rows,pilot,ids,fits,check = inputs(cache,short,names,prior)
    assert source.mask_checks(ids,rows+pilot)==read(prior/'setup.json')['coverage']
    copy,wrong,bias = probe.controls(rows+pilot)
    assert copy['both']==544 and wrong['accuracy']==bias['both']==0 and bias['accuracy']==.5
    data = base.rows(cache,'validation')
    hits,bad,error = base.check_scorer(data)
    assert data.shape==(256,2049) and error<1e-6
    x = data[:1,:-1].cpu().long()
    cases = {}
    for label in SEEDS:
        model = probe.reader(short,fits,label).eval().double()
        assert all(len(l.qkv._forward_hooks)==1 for l in model.layers)
        for p in PATTERNS:
            delta = (explicit(model,x,p)-forward(model,x,p)).abs().max().item()
            assert np.isfinite(delta)
            cases[label+p] = dict(fp64=delta)
        model.float().cuda()
        for p in PATTERNS:
            f = bind(model,p)
            a = probe.score(f,pilot,ids[-32:])
            b = audit.log_scores(f,pilot,ids[-32:].numpy(),False,'cuda')
            near = probe.measures(a,pilot)[0]['both']
            future = probe.future_error(f,pilot[:2],ids[-32:-30])
            cases[label+p].update(both=near,future=future,scorers=float(np.abs(a-b).max()))
            print(label,p,cases[label+p],flush=True)
    obs = []
    def add(metric,group,value,count):
        obs.append(dict(metric=metric,group=group,value=value,count=count))
    add('errors','paired bytes',0,544)
    add('mismatch','models',0,2)
    add('mismatch','selected keys',0,544*4*3)
    add('errors','synthetic scorer',0,544)
    add('both correct','archived full',min(a['Full']['stats'][2]['both'] for a in check['fits'].values()),2)
    add('mismatches','validation scorer',524288-hits+bad,524288)
    add('both correct','near pilot',min(r['both'] for r in cases.values()),len(cases))
    add('logit change','future edits',max(r['future'] for r in cases.values()),len(cases))
    add('max error','explicit FP64',max(r['fp64'] for r in cases.values()),len(cases))
    add('max difference','paired scorers',max(r['scorers'] for r in cases.values()),len(cases))
    info.update(cases=cases,observations=obs,seconds=time.monotonic()-start)
    write(out/'setup.json',info)
    qualify(info)


def validation(f, data):
    loss = []
    error = 0.
    for batch in data.long().split(8):
        z = f(batch[:,:-1])
        y = batch[:,1:]
        ce = F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').view_as(y)
        d = z.double()
        ref = d.logsumexp(-1)-d.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(ce.double(),ref,rtol=2e-6,atol=2e-6)
        loss.extend((ref.mean(1)/np.log(2)).tolist())
        error = max(error,float((ce-ref).abs().max()))
    return dict(rows=loss,max_abs=error)


def decisions(arms):
    assert set(arms)==set(PATTERNS)
    full = arms['FFFF']
    eligible = [p for p in PATTERNS if arms[p]['bpb']-full['bpb']<=.05
                and arms[p]['both'][0]>=.75*full['both'][0]]
    effects = []
    for j in range(4):
        diffs = [arms[p[:j]+'C'+p[j+1:]]['bpb']-arms[p]['bpb'] for p in PATTERNS if p[j]=='F']
        assert len(diffs)==8
        effects.append(dict(mean=sum(diffs)/8,minimum=min(diffs),maximum=max(diffs)))
    return dict(eligible=eligible,effects=effects)


def evaluate(out, cache, short, names, prior, verify):
    start = time.monotonic()
    saved = read(out/'setup.json')
    qualify(saved)
    info,rows,_,ids,fits,check = inputs(cache,short,names,prior)
    assert all(saved[k]==v for k,v in info.items())
    data = base.rows(cache,'validation')
    rows, ids = rows[256:], ids[256:512]
    result = dict(**info,setup=digest(out/'setup.json'),fits={},summary={})
    if verify:
        raw = read(out/'scores.json')
        assert all(raw[k]==v for k,v in result.items() if k not in ('fits','summary'))
        assert set(raw['fits'])==set(SEEDS) and raw['seconds']>saved['seconds']
    else:
        assert not (out/'scores.json').exists()
    for label in SEEDS:
        model = probe.reader(short,fits,label).cuda().eval()
        arms = result['fits'][label] = {}
        for p in PATTERNS:
            f = bind(model,p)
            if verify:
                item = raw['fits'][label][p]
                s = audit.log_scores(f,rows,ids.numpy(),False,'cuda')
                np.testing.assert_allclose(s,item['scores'],atol=1e-8,rtol=0)
                both = [audit.summary(audit.outcomes(s[j:j+128],rows[j:j+128]))['both'] for j in (0,128)]
                assert len(item['rows'])==256 and min(item['rows'])>0 and np.isfinite(item['rows']).all()
                a = arms[p] = dict(both=both,bpb=sum(item['rows'])/256,error=item['max_abs'])
                assert [v['both'] for v in item['stats']]==both
                if p in ('FFFF','CCCC'):
                    ctrl = check['fits'][label]['Full' if p=='FFFF' else 'Capitals']
                    assert abs(a['bpb']-ctrl['bpb'])<1e-5
                    assert both==[v['both'] for v in ctrl['stats'][2:]]
                print(label,p,a)
            else:
                val = validation(f,data)
                s = probe.score(f,rows,ids)
                assert np.isfinite(s).all()
                stats = [probe.measures(s[j:j+128],rows[j:j+128])[0] for j in (0,128)]
                arms[p] = dict(**val,scores=s.tolist(),stats=stats)
                print(label,p,np.mean(val['rows']),[v['both'] for v in stats])
            result['seconds'] = time.monotonic()-start+(raw if verify else saved)['seconds']
            assert result['seconds']<=600
        if verify:
            result['summary'][label] = decisions(arms)
    if verify:
        common = sorted(set.intersection(*(set(v['eligible']) for v in result['summary'].values())))
        fewest = min(p.count('F') for p in common)
        result.update(common=common,fewest=fewest,passed=any(p.count('F')==1 for p in common),
                      scores_sha=digest(out/'scores.json'))
        print('Common',common,'fewest full layers',fewest,'seconds',result['seconds'])
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = tuple(map(Path,sys.argv[2:]))
    paths[0].mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(), normalized(capacity=2048):
        if sys.argv[1]=='setup':
            setup(*paths)
        else:
            assert sys.argv[1] in ('run','verify')
            evaluate(*paths,verify=sys.argv[1]=='verify')
