"""F156 and F157. Same graph trainers with per-head Q/K normalization enabled."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

import check_story_depth as audit
import check_story_long as native_audit
import crossed
from crossed_graph import digest,write
import qk_scale_model as high
import qk_scale_verify as high_check
import story_attention
from story_corpus import fingerprint
import story_depth as base
import story_layers
import story_long as long
from story_normalized import normalized,Reader
import story_pair
import story_rate as rate
import story_sample
import story_view

HERE=Path(__file__).resolve().parent
SPECS={n:HERE.parent/'tasks'/f'{n-12:05d}-story-normalized{suffix}.json'
       for n,suffix in [(156,''),(157,'-long')]}
ORDER=base.FITS[:4]+tuple(f'{a}-{s}' for a in ('Exact','Tree','Local','Small') for s in (1461,1462))


def read(file):
    return json.loads(file.read_text())


def identities(n):
    files=['normalized_stories','story_normalized','story_long','story_rate','qk_scale_model',
           'qk_scale_verify','rate_check','story_sample','story_pair','check_story_depth',
           'check_story_long','story_layers','story_attention']
    return dict(normalization='F151',study=n,rate_sha=fingerprint(rate.lower().numpy()),
                sources_qk={name:digest(HERE/(name+'.py')) for name in files},
                spec_sha256=digest(SPECS[n]))


def recommendation(f151):
    data=read(f151/'verified.json')
    assert data['setup']==digest(f151/'setup.json')
    assert data['verifier']==digest(HERE/'qk_scale_verify.py')
    verdict=high_check.decision(data['fits'])
    assert all(data[k]==v for k,v in verdict.items())
    return verdict['trial']


def independent_schedule():
    idx=np.arange(1,100001,dtype=np.float64)
    values=.0003*np.minimum(idx/1000,1.)
    values[70000:]=.00003+.00027*np.cos(np.pi*(idx[70000:]-70000)/60000)**2
    return fingerprint(values.astype('<f4'))


@contextmanager
def enable(n):
    # Use module-local schedule injection so original source and capsules stay intact.
    peak=SimpleNamespace(schedule=rate.lower,check_schedule=rate.check_schedule)
    size=long.T if n==157 else 2048
    with normalized(capacity=size),patch.multiple(long,SPEC=SPECS[n],smaller=peak), \
         patch.multiple(base,SPEC=SPECS[n],rates=lambda:rate.lower().cuda()), \
         patch.multiple(native_audit,SPEC=SPECS[n],independent_schedule=independent_schedule), \
         patch.object(audit,'SPEC',SPECS[n]):
        assert base.Reader is audit.Reader is story_sample.Reader is Reader
        yield size


@torch.no_grad()
def cpu_test(arm,x):
    torch.manual_seed(1461)
    plain=crossed.Reader(arm).eval().double()
    model=Reader(arm).eval().double()
    model.load_state_dict(plain.state_dict())
    error=audit.fp64_check(model,arm,x)
    z=model.double()(x[None])[0]
    change=float((plain(x[None])[0]-z).abs().max())
    stream=story_sample.Stream(model,1)
    steps=torch.cat([stream.step(x[i:i+1]) for i in range(385)],0)
    return dict(reference=error,cache=float((steps-z[:385]).abs().max()),change=change)


@torch.no_grad()
def gpu_test(arm,batch):
    model=base.reader(arm,1461)
    raw,results=[],[]
    for layer in model.layers:
        layer.qkv.register_forward_hook(lambda m,i,z:raw.append(z),prepend=True)
        layer.qkv.register_forward_hook(lambda m,i,z:results.append(z))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        assert torch.isfinite(model(batch)).all()
    checks=[]
    assert len(raw)==len(results)==4
    for orig,changed in zip(raw,results,strict=True):
        assert orig.dtype==changed.dtype==torch.bfloat16
        expected=high.normalize(orig)
        errors=int(torch.count_nonzero(changed!=expected))
        value_changes=int(torch.count_nonzero(changed.view(-1,3,64)[:,2]!=orig.view(-1,3,64)[:,2]))
        bound=high.bound(changed,arm=='Cross')
        checks.append(dict(bound=bound,errors=errors,values=value_changes))
    return checks


def setup(n,out,cache,f149,f148,f151):
    assert recommendation(f151) and rate.prerequisite(f148)==0
    assert fingerprint(rate.lower().numpy())==independent_schedule() and rate.check_schedule()==0
    old=read(f149/'setup.json')
    assert all(old[k]==v for k,v in rate.identities().items())
    size=8192 if n==157 else 2048
    if n==157:
        long.setup(out,cache,f149,f148)
    else:
        assert '4090' in torch.cuda.get_device_name()
        base.setup(out,cache)
    info=read(out/'setup.json')
    obs=info['observations']
    if n==156:
        obs.extend(rate.prior_checks(out,f149,f148))
    batch=torch.from_numpy(np.fromfile(cache/'validation.bin',dtype='u1',count=16384)).long().view(-1,size)
    controls={}
    for arm in ('Dense','Cross'):
        item=cpu_test(arm,batch[0])
        item['gpu']=gpu_test(arm,batch.cuda())
        controls[arm]=item
        print(arm,item)
    def add(metric,group,value,count):
        obs.append(dict(metric=metric,group=group,value=value,count=count))
    add('failed','F151 decision',int(not recommendation(f151)),1)
    add('mismatch','initialization',sum(v['initial']!=old['fits'][k]['initial']
                                       for k,v in info['fits'].items()),len(info['fits']))
    add('no intervention','plain logits',sum(v['change']<=.001 for v in controls.values()),len(controls))
    for key in ('reference','cache'):
        add('error','normalized '+key,max(v[key] for v in controls.values()),len(controls))
    layers=[r for v in controls.values() for r in v['gpu']]
    add('bound','attention scores',max(r['bound'] for r in layers),len(layers))
    add('invalid','projection',sum(r['errors']+r['values'] for r in layers),len(layers))
    info.update(**identities(n),prior149=digest(f149/'setup.json'),prior148=digest(f148/'verified.json'),
                prior151=digest(f151/'verified.json'),normalization_checks=controls)
    print(obs)
    write(out/'setup.json',info)


def qualified(n,out):
    info=read(out/'setup.json')
    assert all(info[k]==v for k,v in identities(n).items())
    assert info['source']==base.sources() and info['rate_sha']==independent_schedule()
    spec=read(SPECS[n])
    assert spec['plan_sha256']==digest(SPECS[n].with_suffix('.md'))
    gates=spec['input']+spec['control']+spec['measurement']
    obs={(o['group'],o['metric']):o for o in info['observations']}
    assert len(obs)==len(gates)==len(info['observations'])
    for rule in gates:
        item=obs[rule['group'],rule['metric']]
        assert item['count']>=rule['min_count']
        v,limit=item['value'],rule['limit']
        assert {'<':v<limit,'==':v==limit,'<=':v<=limit}[rule['op']],item
    return info


def train(n,out,cache,names):
    qualified(n,out)
    if n==157:
        long.train(out,cache,names)
        return
    for name in names or ORDER[:2]:
        i=ORDER.index(name)
        assert all((out/(k+'.json')).is_file() for k in ORDER[:i])
        if i>=2:
            prev=ORDER[:4] if i>=4 else ORDER[:2]
            if not all(rate.stable(read(out/(k+'.json'))) for k in prev):
                raise RuntimeError('unstable primary pair, stop')
        base.train(out,cache,[name])


def verify(n,out,cache,f149,f148,f151):
    info=qualified(n,out)
    assert info['prior149']==digest(f149/'setup.json') and info['prior148']==digest(f148/'verified.json')
    assert info['prior151']==digest(f151/'verified.json') and recommendation(f151)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if n==157:
            native_audit.audit(out,cache,f149,f148)
            result=read(out/'verified.json')
        else:
            assert info['observations'][9:12]==rate.prior_checks(out,f149,f148)
            result=audit.audit(out,cache,partial=True)
    keys=list(result['fits'])
    assert set(keys)==set(ORDER[:len(keys)]) and len(keys)>=2
    result['stable']={k:rate.stable(read(out/(k+'.json'))) for k in keys}
    result['qualified']=all(result['stable'].get(k,False) for k in ORDER[:4])
    result.update(identities(n))
    print('Stable',result['stable'],'Qualified',result['qualified'])
    (out/'verified.json').write_text(json.dumps(result,allow_nan=False,default=np.ndarray.tolist)+'\n')


def page(n,out,preview=None):
    template=story_view.PAGE
    if n==157:
        template=template.replace('A 2,048-byte context','An 8,192-byte context')
    if not preview and not (out/'Dense-1462.json').is_file():
        template=template.replace('<option>1462</option>','')
    size='8,192' if n==157 else '2,048'
    note='Both readers normalize each query and key. The peak rate is 0.0003.'
    if preview:
        note='Provisional. Refresh for current checkpoints. '+note
    with patch.object(story_view,'PAGE',template):
        story_view.page(out,preview or out/'comparison.html',bool(preview),
                        f'F{n} · Normalized training at {size} bytes',note)


if __name__=='__main__':
    n,cmd,out=int(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    args=sys.argv[4:]
    with enable(n):
        if cmd=='setup':
            setup(n,out,*map(Path,args))
        elif cmd=='train':
            train(n,out,Path(args[0]),args[1:])
        elif cmd=='verify':
            verify(n,out,*map(Path,args))
        elif cmd=='sample':
            qualified(n,out)
            story_pair.sample(out)
        elif cmd=='page':
            page(n,out,*map(Path,args))
        elif cmd=='attention':
            assert n==156
            qualified(n,out)
            story_attention.check(out,Path(args[0]))
            story_layers.check(out,Path(args[0]))
        else:
            raise ValueError(cmd)
