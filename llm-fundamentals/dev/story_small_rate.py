"""F154. Decrease only the amplitude after the F149 collapse at 70k."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import story_depth as base
import story_rate as previous
import check_story_depth as audit
from crossed_graph import digest,write
from story_corpus import fingerprint

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00142-story-small-rate.json'
ORDER=base.FITS[:4]+tuple(f'{a}-{s}' for a in ('Exact','Tree','Local','Small') for s in (1461,1462))


def read(path):
    return json.loads(path.read_text())


def schedule():
    n=torch.arange(1,100001,dtype=torch.float64)
    decay=.000012+.000054*(1+torch.cos(math.pi*(n-70000)/30000))
    return torch.where(n<=70000,.00012*(n/1000).clamp(max=1),decay).float()


def check_schedule():
    rates=np.array([.00012*min(1,i/1000) if i<=70000 else
                    .00012*(.55+.45*math.cos((i-70000)*math.pi/30000))
                    for i in range(1,100001)],dtype=np.float32)
    values=schedule()
    assert values.shape==(100000,) and values.dtype==torch.float32
    torch.testing.assert_close(values,previous.lower()*.4,atol=0,rtol=2e-7)
    return int(np.count_nonzero(values.numpy()!=rates))


@contextmanager
def amplitude():
    with patch.multiple(base,rates=lambda:schedule().cuda(),SPEC=SPEC):
        yield


def prior_checks(out,old):
    original=read(old/'setup.json')
    data=read(out/'setup.json')
    assert original['source']==data['source']==base.sources()
    assert all(original[k]==v for k,v in previous.identities().items())
    differences=sum(original['corpus'][k]!=data['corpus'][k] for k in ('validation','train','report'))
    differences+=sum(original['draws'][k]!=data['draws'][k] for k in ('1461','1462'))
    differences+=sum(original['fits'][k]['initial']!=data['fits'][k]['initial'] for k in base.ARMS)
    dense=read(old/'Dense-1461.json')
    assert dense['draw_sha']==data['draws']['1461'] and dense['source']==base.sources()
    val={r['step']:r['bpb'] for r in dense['validation']}
    prior_fail=(val[50000]<=1.5 and val[70000]-val[50000]>=.50 and not previous.stable(dense))
    return [dict(metric='mismatch',group='prior streams',value=differences,count=11),
            dict(metric='rate error',group='schedule',value=check_schedule(),count=100000),
            dict(metric='missing',group='prior collapse',value=int(not prior_fail),count=1)]


def identities():
    return dict(spec_sha256=digest(SPEC),rate_sha=fingerprint(schedule().numpy()),
                rate_source=digest(Path(__file__)),previous_rate_source=digest(HERE/'story_rate.py'))


def setup(out,cache,old):
    assert check_schedule()==0 and '4090' in torch.cuda.get_device_name()
    with amplitude():
        base.setup(out,cache)
    info=read(out/'setup.json')
    info.update(**identities(),prior_setup=digest(old/'setup.json'),prior_dense=digest(old/'Dense-1461.json'))
    info['observations'].extend(prior_checks(out,old))
    print('Prior controls',info['observations'][-3:])
    write(out/'setup.json',info)


def qualified(out):
    info=read(out/'setup.json')
    assert all(info[k]==v for k,v in identities().items())
    spec=read(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    checks=spec['input']+spec['control']+spec['measurement']
    obs={(o['group'],o['metric']):o for o in info['observations']}
    assert len(info['observations'])==len(obs)==len(checks)
    for rule in checks:
        item=obs[rule['group'],rule['metric']]
        assert item['count']>=rule['min_count']
        v,limit=item['value'],rule['limit']
        assert {'<':v<limit,'==':v==limit,'<=':v<=limit}[rule['op']],item
    return info


def train(out,cache,names):
    qualified(out)
    for name in names or ORDER[:2]:
        i=ORDER.index(name)
        assert all((out/(k+'.json')).is_file() for k in ORDER[:i])
        if i>=2:
            prev=ORDER[:4] if i>=4 else ORDER[:2]
            if not all(previous.stable(read(out/(k+'.json'))) for k in prev):
                raise RuntimeError('unstable primary pair, stop')
        with amplitude():
            base.train(out,cache,[name])


def verify(out,cache,old):
    info=qualified(out)
    assert info['prior_setup']==digest(old/'setup.json') and info['prior_dense']==digest(old/'Dense-1461.json')
    assert info['observations'][-3:]==prior_checks(out,old)
    with patch.object(audit,'SPEC',SPEC),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result=audit.audit(out,cache,partial=True)
    keys=list(result['fits'])
    assert set(keys)==set(ORDER[:len(keys)]) and len(keys)>=2
    result['stable']={k:previous.stable(read(out/(k+'.json'))) for k in keys}
    result['qualified']=all(result['stable'].get(k,False) for k in ORDER[:4])
    result.update(identities())
    print('Stable',result['stable'],'Qualified',result['qualified'],'Close',result['close'])
    (out/'verified.json').write_text(json.dumps(result,allow_nan=False,default=np.ndarray.tolist)+'\n')


if __name__=='__main__':
    cmd=sys.argv[1]
    out,cache=map(Path,sys.argv[2:4])
    if cmd=='train':
        train(out,cache,sys.argv[4:])
    else:
        {'setup':setup,'verify':verify}[cmd](out,cache,Path(sys.argv[4]))
