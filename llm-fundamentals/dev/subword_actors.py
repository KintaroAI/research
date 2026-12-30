"""F375. Match synthetic pairs from F372 after independently checking preserved roles."""
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

import subword_binding as old
import actor_checks as checks
from subword_binding import head,probe,panel,stamp,state
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store

SPEC=HERE.parent/'tasks/00363-subword-actors.json'
MODULES=sorted(set(old.MODULES+['subword_actors','actor_checks','test_subword_actors','audit375']))
PIN='dd0bdee3863c0ad2c7d4fc7db86a3c56ab940af1f1495f609b4a98406f456c60'


def inputs(root):
    f=root/'exp_00372/001_binding'
    assert digest(f/'setup.json')==PIN
    earlier,p,source,panels,data=old.inputs(root)
    s=load(f/'setup.json')
    failed=s.pop('blocked')
    assert failed['sha']==digest(f/'blocked.npz') and failed['rows']==[2216,2221]
    before=s.pop('checks')
    assert s.pop('observations') and s==earlier
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f372=PIN,source=failed,checks=before,counts=s['counts'])
    m=old.previous.prior.old.reopen(p,'Paired')
    assert state(m)==before['state']
    v=old.inference(m,panels,preflight_only=True)
    assert stamp(v)==before['stamp'] and state(m)==before['state']
    with np.load(f/'blocked.npz') as z:
        for k,x in v.items():
            np.testing.assert_array_equal(x,z[k],strict=True)
        truth=np.vstack([panels[k] for k in panel.PANELS]).reshape(-1,8)
        np.testing.assert_array_equal(truth,z['expected'],strict=True)
    assert old.reference(source,panels['Original'],v)==before['local']
    subsets=checks.subsets(panels['Fresh'],v['read'])
    cfg['subsets']=stamp(subsets)
    return cfg,p,panels,data,m,v,subsets


def preflight(out,cfg,p,panels,data,m,v,subsets):
    probe.controls()
    checks.controls()
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    counts=checks.readings(tok,panels,v['read'])
    print('Verified F372 reads',counts,'F368',cfg['checks']['local']['rate'])
    counts.update({k:(0,n) for k,n in dict(texts=2304,choices=4608,pairs=32768,prior=512,
                                          replica=4608,mechanism=4,decision=13,partition=2048).items()})
    cfg['observations']=observations(SPEC,counts)
    write(out/'setup.json',cfg)


def run(out,replay,cfg,p,panels,data,m,v,subsets):
    ready=load(out/'setup.json')
    gates={(r['group'],r['metric']):r['value'] for r in ready.pop('observations')}
    assert ready==cfg
    for (k,metric),value in gates.items():
        assert value>=.99 if metric=='rate' else value==0
    raw={}
    def save(name,z):
        raw[name]=store(out,name,z,replay)[0]
    packets={k:old.encode(m,data[k]) for k in ('train','pilot')}
    assert state(m)==cfg['checks']['state']
    save('panels',panels)
    save('data',data)
    save('children',packets)
    save('evaluation',v)
    save('subsets',subsets)
    a=head.messages(packets['train'],packets['pilot'],v['packet'],data['pairs'])
    save('heads',a)
    pilot={k:probe.pilot(a[k+'-pilot'],data['probe']) for k in head.ARMS}
    pilot['Raw']=probe.pilot(packets['pilot'],data['probe'])
    views={}
    start=0
    for name in panel.PANELS:
        n=len(panels[name])
        i=slice(2*start,2*(start+n))
        addresses={k:a[k][i].reshape(n,2,-1) for k in head.ARMS}
        addresses['Raw']=v['packet'][i].reshape(n,2,-1)
        roles=panels[name][:,:,int(name=='Shift')]
        first=v['read'][i,0].reshape(n,2)
        shuffle=panels['shuffle'][start:start+n]
        views[name],trace=probe.panel(v['key'][i].reshape(n,2,-1),addresses,first,roles,shuffle)
        print(name,{k:(h['actor'],h['rate']) for k,h in views[name].items()},flush=True)
        save(name,trace)
        if name=='Fresh':
            split=checks.strata(trace,subsets,views[name])
        start+=n
    assert start==2304 and state(m)==cfg['checks']['state']
    result=checks.conclude(views,split)
    return dict(setup=digest(out/'setup.json'),raw=raw,pilot=pilot,views=views,strata=split,
                result=result,decision=result['decision'])


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    args=inputs(root)
    if mode=='preflight':
        return preflight(out,*args)
    replay=mode=='verify'
    s=run(out,replay,*args)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['result'],s['pilot'],'peak reserved',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
