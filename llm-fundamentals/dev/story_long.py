"""F153. Use the unchanged F146 graph update and F154 schedule at native 8192."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import story_depth as base
import story_rate as rate
import story_small_rate as smaller
import story_sample
from story_attention import inspect
from story_corpus import fingerprint
from crossed_graph import digest,write

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00141-story-long.json'
T,B=8192,2
ROWS={'validation':64,'report':1024,'train':200000}
ORDER=('Dense-1461','Cross-1461','Cross-1462','Dense-1462')
CUTS=(127,128,1025,4096,8191)


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def prefix(model,x):
    assert x.shape==(B,T)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        z=model(x)
        errors=[]
        for cut in CUTS:
            edit=x.clone()
            edit[:,cut:]=(edit[:,cut:]+51)%256
            y=model(edit)
            assert not torch.equal(y[:,cut:],z[:,cut:])
            errors.append(float((y[:,:cut]-z[:,:cut]).abs().max()))
    return errors


@contextmanager
def native():
    with patch.multiple(base,B=B,T=T,SPEC=SPEC,rates=lambda:smaller.schedule().cuda(),
                        prefix_test=prefix):
        yield


def identities():
    return dict(files={name:digest(HERE/(name+'.py')) for name in
                       ('story_long','story_rate','story_small_rate','rate_check','story_attention')},
                schedule=fingerprint(smaller.schedule().numpy()),spec_sha256=digest(SPEC))


def count_errors(cache):
    # Compare against every native row the trainer actually reads on the device.
    held=set()
    errors=0
    for part,n in ROWS.items():
        raw=np.memmap(cache/(part+'.bin'),mode='r',dtype='u1')
        x=raw[:-1].reshape(n,T)
        y=raw[1:].reshape(n,T)
        seq=base.rows(cache,part)
        assert seq.shape==(n,T+1)
        for i in range(0,n,1024):
            batch=seq[i:i+1024].cpu().numpy()
            errors+=int(np.count_nonzero(batch[:,:-1]!=x[i:i+1024]))
            errors+=int(np.count_nonzero(batch[:,1:]!=y[i:i+1024]))
        hashes={fingerprint(row) for row in y}
        errors+=len(held & hashes)
        if part!='train':
            held.update(hashes)
    return errors


def schedule_errors(earlier,rates):
    assert earlier['rate_sha']==fingerprint(rate.lower().numpy())
    return smaller.check_schedule()+rate.prerequisite(rates)


def setup(out,cache,f149,f148):
    assert '3090' in torch.cuda.get_device_name()
    earlier=read(f149/'setup.json')
    assert all(earlier[k]==v for k,v in rate.identities().items())
    assert earlier['prior148']==digest(f148/'verified.json')
    assert earlier['source']==base.sources()
    assert all(x['value']==0 for x in earlier['observations'][-3:])
    with native():
        base.setup(out,cache)
        errors=count_errors(cache)
    info=read(out/'setup.json')
    inputs=torch.from_numpy(np.fromfile(cache/'validation.bin',dtype='u1',count=T)).long()[None]
    native_checks={}
    for arm in ('Dense','Cross'):
        torch.manual_seed(1461)
        model=base.Reader(arm).double()
        native_checks[arm]=inspect(model,inputs,model.kind)
    mismatch=sum(info['corpus'][key]!=earlier['corpus'][key] for key in ROWS)
    mismatch+=sum(info['fits'][a]['initial']!=earlier['fits'][a]['initial'] for a in native_checks)
    for seed in (1461,1462):
        seq=torch.randperm(200000,generator=torch.Generator().manual_seed(seed))
        assert fingerprint(seq.numpy())==info['draws'][str(seed)]
        assert bool((seq.bincount()==1).all())
    # F146's first checks also cover the original 2048-byte sub-rows.
    # Count the additional future edits under the current shape.
    for obs in info['observations']:
        if obs['metric']=='future edit':
            obs['count']=sum(len(v['future']) for v in info['fits'].values())
    obs=info['observations']
    obs.extend([dict(metric='mismatch',group='streams and model shapes',count=5,value=mismatch),
                dict(metric='row errors',group='native contexts',count=sum(ROWS.values()),value=errors),
                dict(metric='mismatch',group='rates',count=100000,value=schedule_errors(earlier,f148)),
                dict(metric='error',group='direct attention',count=sum(r['n'] for r in native_checks.values()),
                     value=max(r['max_error'] for r in native_checks.values()))])
    info.update(**identities(),prior149=digest(f149/'setup.json'),prior148=digest(f148/'verified.json'),
                attention=native_checks,shape=[B,T])
    write(out/'setup.json',info)
    print(obs)


def qualified(out):
    data=read(out/'setup.json')
    assert all(data[k]==v for k,v in identities().items()) and data['shape']==[B,T]
    obs={(o['group'],o['metric']):o for o in data['observations']}
    limits=read(SPEC)
    assert limits['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for section in ('input','control','measurement'):
        for rule in limits[section]:
            o=obs[rule['group'],rule['metric']]
            assert o['count']>=rule['min_count']
            a,b=o['value'],rule['limit']
            assert {'<':a<b,'==':a==b,'<=':a<=b}[rule['op']],o
    return data


def train(out,cache,names):
    qualified(out)
    with native():
        for name in names or ORDER[:2]:
            assert name in ORDER
            for old in ORDER[:ORDER.index(name)]:
                assert (out/(old+'.json')).exists()
            if name in ORDER[2:]:
                assert all(rate.stable(read(out/(key+'.json'))) for key in ORDER[:2])
            base.train(out,cache,[name])


def sample(out):
    torch.set_num_threads(2)
    result=dict(temperature=story_sample.TEMP,max_bytes=story_sample.N,capacity=T,fits={})
    with patch.object(story_sample,'T',T):
        for name in ORDER:
            path=out/f'{name}-final.pt'
            if not path.is_file():
                continue
            model=base.Reader(name.split('-')[0]).eval()
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            rows=story_sample.generate(model.double())
            result['fits'][name]=dict(sha=digest(path),rows=rows)
            print(name,'ended',sum(r['stopped'] for r in rows),'max error',max(r['max_error'] for r in rows))
    write(out/'samples.json',result)


def page(out,preview=None):
    import story_view as view
    template=view.PAGE.replace('A 2,048-byte context','An 8,192-byte context')
    if not preview and not (out/'Dense-1462.json').is_file():
        template=template.replace('<option>1462</option>','')
    with patch.object(view,'PAGE',template):
        view.page(out,preview or out/'comparison.html',bool(preview),'F153 · 8,192 bytes on the 3090',
                  ('Provisional. Refresh to follow training. ' if preview else '')+
                  'Each update uses two sequences. The same total bytes as F149 appear in a new order.')


if __name__=='__main__':
    command=sys.argv[1]
    out=Path(sys.argv[2])
    if command=='setup':
        setup(out,*map(Path,sys.argv[3:]))
    elif command=='train':
        train(out,Path(sys.argv[3]),sys.argv[4:])
    elif command=='sample':
        sample(out)
    elif command=='page':
        page(out,*map(Path,sys.argv[3:]))
    else:
        raise ValueError(command)
