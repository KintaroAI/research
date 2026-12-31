"""F563. Ignore remote views when the long local context has proved itself."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from subword_common import load,digest,write,observations,HERE,fingerprint
from recsa_mining import save
from recsa_neighborhood import sources
from recsa_reconnect_read import pilot,logits
from recsa_lookback_policy import policy,local,issue,score,TAGS

SPEC=HERE.parent/'tasks/00551-recsa-lookback.json'
CODE=('recsa_lookback recsa_lookback_policy audit563 test_recsa_lookback recsa_neighborhood '
      'recsa_reconnect_data recsa_reconnect_read recsa_nested_mix recsa_eval recsa_mining '
      'subword_common subword_model audit257').split()


def visible(lm,x,n,check=False):
    rows=x[:,-128-n:-128].copy()
    result=[]
    for t in torch.as_tensor(rows,device='cuda',dtype=torch.long).split(32):
        z=logits(lm,t)
        if check:
            y=torch.as_tensor(x[:32,-128:-96],device='cuda',dtype=torch.long)
            def together(future):
                seq=torch.cat([t,future],1)
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                    return lm(seq[:,:-1],(slice(None),slice(-64,None)))
            both=together(y)
            alt=together((y+112)%10000)
            assert torch.equal(both[:,:32],alt[:,:32])
            err=(both[:,:32].float()-z.float()).abs()
            print('First local',n,'joint pass mean/max',float(err.mean()),float(err.max()))
            assert err.mean()<.03 and err.max()<.5
        target=z.gather(2,t[:,-32:,None])[:,:,0].double()
        norm=z.double().logsumexp(2)
        result.append(torch.stack([target,norm],2))
    values=torch.cat(result).cpu().numpy()
    return values,np.array(fingerprint(rows))


def costs(pair):
    return (pair[:,:,1]-pair[:,:,0])/np.log(2.)


def apply(lm,panel,views):
    raw={}
    head=[]
    past=[]
    for tag in TAGS:
        r=raw[tag]={}
        for n in ('96','512'):
            r[n],r[n+'_input']=visible(lm,panel[tag][128:],int(n))
        head.append((costs(r['96'])-costs(r['512'])).sum(1))
        f=views[tag]
        past.append((f['Local96']-f['Local512']).reshape(-1,4,32).sum(2))
    decisions=policy(np.stack(head),np.stack(past))
    for j,tag in enumerate(TAGS):
        f=views[tag]
        r=raw[tag]
        r.update(Local512=f['Local512'],Local=local(f))
        for k,use in decisions.items():
            r[k+'_calls']=use[j]
            r[k]=issue(r['Local'],f['Local96'],f['Tree'],use[j])
    return raw


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.19)
    out.mkdir(parents=True,exist_ok=True)
    lm,panel,views,cfg=sources(root)
    cfg.update(code={k:digest(HERE/(k+'.py')) for k in CODE},spec_sha256=digest(SPEC))
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup=out/'setup.json'
    if mode=='preflight':
        from test_recsa_lookback import tests
        from recsa_reconnect_read import evaluate
        from recsa_reconnect_data import inputs,plan
        tests()
        cfg['pilot']=pilot(lm,panel)
        for tag in TAGS:
            for n in (96,512):
                visible(lm,panel[tag][:32],n,True)
                f=views[tag]
                name='Local'+str(n)
                check={}
                evaluate(lm,inputs(panel[tag][128:160],plan(f['address'][:32])[name]),check,name)
                np.testing.assert_array_equal(check[name],f[name][:32])
        cfg['observations']=observations(SPEC,dict(archives=(0,3),capability=(0,128),timing=(0,32),
                                                  skip=(0,16),thresholds=(0,14)))
        write(setup,cfg)
        print('F563 verified pilot, timing and local prices')
        return
    verify=mode=='verify'
    old=load(setup)
    assert all(old[k]==v for k,v in cfg.items()) and all(o['value']==0 for o in old['observations'])
    raw=apply(lm,panel,views)
    report=score(raw)
    report.update(setup=digest(setup),files={tag:save(out/(tag+'.npz'),f,verify) for tag,f in raw.items()})
    print(report['cases'])
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
