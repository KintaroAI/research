"""F149. Use the unmodified F146 trainer and verifier with a lower schedule.

Scope the schedule and registered-plan substitution to this entry point.
The F146 reader/trainer source hashes stay comparable, and the rate
module and the complete rate vector are pinned separately.
"""
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import story_depth as base
import check_story_depth as audit
from story_corpus import fingerprint
from crossed_graph import digest, write
from rate_check import schedule

SPEC = Path(__file__).resolve().parents[1]/'tasks/00137-story-rate.json'


def lower():
    n=torch.arange(1,100001,dtype=torch.float64)
    anneal=.00003+.000135*(1+torch.cos(math.pi*(n-70000)/30000))
    return torch.where(n<=70000,.0003*(n/1000).clamp(max=1),anneal).float()


def check_schedule():
    expected=np.array([.0003*min(1,i/1000) if i<=70000 else
                       .00003+.000135*(1+math.cos(math.pi*(i-70000)/30000))
                       for i in range(1,100001)],dtype=np.float32)
    values=lower()
    assert torch.equal(values[:20000],schedule('low'))
    return int((values.numpy()!=expected).sum())


def prerequisite(f148):
    signed=json.loads((f148/'verified.json').read_text())
    assert signed['setup']==digest(f148/'setup.json')
    scores=[]
    failures=0
    for name in ('eager-low','graph-low'):
        path=f148/(name+'.json')
        record=json.loads(path.read_text())
        fit=signed['fits'][name]
        assert digest(path)==fit['record_sha']
        best=math.inf
        worst=0.
        for score in record['validation']:
            if score['step']>=6000:
                worst=max(worst,score['bpb']-best)
            best=min(best,score['bpb'])
        final=record['validation'][-1]
        report=record['report']['bpb']
        scores.append(report)
        usable=(final['step']==20000 and final['bpb']<=1.5 and report<=1.5
                and worst<=.10+1e-12 and 'stop' not in record)
        assert usable==fit['usable']
        failures+=int(not usable)
    if abs(scores[1]-scores[0])>.05+1e-12:
        failures=2
    assert (not failures)==signed['trial']
    return failures


def prior_checks(out,f146,f148):
    previous=json.loads((f146/'setup.json').read_text())
    current=json.loads((out/'setup.json').read_text())
    assert previous['source']==current['source']==base.sources()
    different=sum(previous['corpus'][key]!=current['corpus'][key]
                  for key in ('validation','train','report'))
    different+=sum(previous['draws'][key]!=current['draws'][key] for key in ('1461','1462'))
    return [dict(metric='mismatch',group='prior streams',value=different,count=5),
            dict(metric='rate error',group='schedule',value=check_schedule(),count=100000),
            dict(metric='failed',group='lower rate arms',value=prerequisite(f148),count=2)]


def identities():
    return dict(rate_source=digest(Path(__file__)),rate_sha=fingerprint(lower().numpy()),
                spec_sha256=digest(SPEC),rate_check=digest(Path(__file__).with_name('rate_check.py')))


def stable(record):
    best=math.inf
    for item in record['validation']:
        if best<=1.5 and item['bpb']>=best+.50:
            return False
        best=min(best,item['bpb'])
    return record['final']['bpb']<=1.5 and record['validation'][-1]['bpb']<=1.5


def setup(out,cache,f146,f148):
    assert prerequisite(f148)==0 and check_schedule()==0
    base.setup(out,cache)
    result=json.loads((out/'setup.json').read_text())
    result.update(**identities(),prior146=digest(f146/'setup.json'),prior148=digest(f148/'verified.json'))
    result['observations'].extend(prior_checks(out,f146,f148))
    print('Prior controls',result['observations'][-3:])
    write(out/'setup.json',result)


def qualified(out):
    info=json.loads((out/'setup.json').read_text())
    assert all(info[k]==v for k,v in identities().items())
    assert len(info['observations'])==12
    assert all(item['value']==0 for item in info['observations'][-3:])
    assert torch.equal(base.rates().cpu(),lower())
    return info


def train(out,cache,names):
    qualified(out)
    order=list(base.FITS[:4])+[f'{a}-{s}' for a in ('Exact','Tree','Local','Small') for s in (1461,1462)]
    for name in names or order:
        if name not in order[:2]:
            if not all(stable(json.loads((out/(n+'.json')).read_text())) for n in order[:2]):
                raise RuntimeError('first pair unstable, stop')
        if name not in order[:4]:
            if not all(stable(json.loads((out/(n+'.json')).read_text())) for n in order[:4]):
                raise RuntimeError('unstable primary pair, omit controls')
        base.train(out,cache,[name])


def verify(out,cache,f146,f148):
    info=qualified(out)
    assert info['prior146']==digest(f146/'setup.json') and info['prior148']==digest(f148/'verified.json')
    assert info['observations'][-3:]==prior_checks(out,f146,f148)
    with patch.object(audit,'SPEC',SPEC),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result=audit.audit(out,cache,partial=True)
    result['stable']={key:stable(json.loads((out/(key+'.json')).read_text()))
                      for key in result['fits']}
    result['qualified']=all(result['stable'].get(key,False) for key in base.FITS[:4])
    result.update(identities())
    print('Stable',result['stable'],'Qualified',result['qualified'],'Close',result['close'])
    (out/'verified.json').write_text(json.dumps(result,allow_nan=False,default=np.ndarray.tolist)+'\n')


if __name__=='__main__':
    cmd=sys.argv[1]
    out,cache=map(Path,sys.argv[2:4])
    args=sys.argv[4:]
    with patch.object(base,'rates',lambda:lower().cuda()),patch.object(base,'SPEC',SPEC):
        if cmd=='train':
            train(out,cache,args)
        else:
            {'setup':setup,'verify':verify}[cmd](out,cache,*map(Path,args))
