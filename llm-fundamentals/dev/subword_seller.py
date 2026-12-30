"""F378. Fit a direction readout on frozen messages and test without lexical overlap in actors."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from tokenizers import Tokenizer

import seller_data as data
import seller_head as head
import seller_probe as probe
import subword_handoff377 as prior
import audit377
from subword_binding import encode,state,stamp
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store

SPEC=HERE.parent/'tasks/00366-subword-seller.json'
PIN='654d287352e9e18e9e0ba9df20395c787e632d9e34a66721818455fc17384925'
MODULES=sorted(set(prior.MODULES+[
    'subword_seller','seller_data','seller_head','seller_probe','audit378','test_subword_seller']))
eq=np.testing.assert_array_equal


def inputs(root):
    f=root/'exp_00377/001_handoff'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['setup']==digest(f/'setup.json')
    earlier,_,m,a,panels,_=prior.inputs(root)
    cfg=load(f/'setup.json')
    assert cfg.pop('observations') and cfg.pop('checks') and cfg.pop('opportunity') and cfg.pop('pilot')
    assert earlier==cfg
    g=root/'exp_00257/001_corpus'
    setup=bind(g,SPEC,MODULES)
    tok=Tokenizer.from_file(str(g/'tokenizer.json'))
    panels['Charge']=data.charge(tok,panels['Two'])
    meanings=data.meanings(tok,panels['Two'])
    fit,pilot,meta=data.synthetic(tok,panels)
    inputs=dict(fit=fit,pilot=pilot,meta=meta,meaning=meanings,**panels)
    setup.update(f377=PIN,inputs={k:stamp(v) for k,v in inputs.items()})
    return setup,f,m,a,inputs


@torch.no_grad()
def packets(m,x):
    msg=encode(m,x)
    v=torch.as_tensor(msg.astype('f4'),device='cuda').view(-1,2,256)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        out=torch.cat([m.tree.read(row).argmax(-1) for row in v.split(64)])
    return dict(packet=msg,read=out.cpu().numpy().astype('<u2'))


def prepare(f,m,a,inputs):
    before=state(m)
    panels={k:inputs[k] for k in ('One','Two','Charge')}
    z,b=prior.evaluate(m,a,panels)
    old=load(f/'verified.json')
    for k in ('One','Two'):
        for suffix,fields in (('texts',panels[k]),('packets',z[k])):
            key=k+'-'+suffix
            path=f/(key+'.npz')
            assert digest(path)==old['raw'][key]
            with np.load(path) as table:
                for field,x in fields.items():
                    eq(x,table[field],strict=True)
        assert b[k].all()
    for k in ('fit','pilot'):
        z[k]=packets(m,inputs[k]['ids'])
    assert state(m)==before
    return z,b,panels


def quality(inputs,z,b):
    values=dict(examples=(0,69632),prior=(0,3328),charge=(float(b['Charge'].mean()),32),
                swaps=(0,16384),mechanism=(0,4),meaning=(0,3072),decision=(0,11))
    for k in ('fit','pilot'):
        x=inputs[k]['ids'].reshape(-1,8)
        ok=x==z[k]['read']
        actor=np.isin(x,inputs['meta']['vocabulary'])
        assert (actor.sum(1)==2).all()
        values[k+'-actor']=(float(ok[actor].mean()),2*len(x))
        values[k+'-complete']=(float(ok.all(1).mean()),len(x))
    return values


def preflight(out,root,cfg,f,m,a,inputs):
    audit377.audit(f,root)
    z,b,panels=prepare(f,m,a,inputs)
    probe.controls(panels,z,b)
    q=quality(inputs,z,b)
    cfg.update(checks={k:stamp(v) for k,v in z.items()},observations=observations(SPEC,q))
    write(out/'setup.json',cfg)
    print('Exact readback and actor checks',q)


def features(k,h,z):
    return {**{arm:h[arm+'-'+k] for arm in head.ARMS},
            'F375':z[k]['Matched'],'Raw':z[k]['packet'],'Content':z[k]['key']}


def evaluate(h,z,b,panels,meaning,save):
    views={}
    for k,d in panels.items():
        matrices=probe.rules(d,z[k]['read'])
        matrices.update({arm:probe.score(x,d) for arm,x in features(k,h,z).items()})
        views[k]={}
        trace=dict(keep=b[k])
        for arm,s in matrices.items():
            hit=probe.vote(s,d['y'])
            stats=probe.rates(k,d,hit,b[k])
            views[k][arm]=dict(eligible=stats,full=probe.rates(k,d,hit,np.ones_like(b[k])))
            trace[arm+'-scores']=s
            trace[arm+'-hit']=hit
            print(k,arm,stats['rate'],stats.get('direction'),flush=True)
        save(k+'-scores',trace)
    lexical={}
    hits={}
    for arm,x in features('Two',h,z).items():
        lexical[arm],hits[arm]=probe.meanings(meaning,x)
    save('lexical',hits)
    return views,lexical


def run(out,replay,cfg,f,m,a,inputs):
    prev=load(out/'setup.json')
    checks=prev.pop('checks')
    obs=prev.pop('observations')
    assert cfg==prev
    z,b,panels=prepare(f,m,a,inputs)
    assert checks=={k:stamp(v) for k,v in z.items()}
    q=quality(inputs,z,b)
    assert observations(SPEC,q)==obs
    for gate in load(SPEC)['input']:
        if gate['metric']=='rate':
            assert q[gate['group']][0]>=gate['limit']
    raw={}
    def save(k,fields):
        raw[k]=store(out,k,fields,replay)[0]
    for k,d in inputs.items():
        save(k,d)
    for k,v in z.items():
        save(k+'-frozen',v)
    h=head.train(z['fit']['packet'],inputs['fit'],{k:v['packet'] for k,v in z.items() if k!='fit'})
    save('heads',h)
    pilots={arm:probe.pilot(h[arm+'-pilot'],inputs['pilot']['match']) for arm in head.ARMS}
    pilots['Raw']=probe.pilot(z['pilot']['packet'],inputs['pilot']['match'])
    rate=pilots['Directed']['rate']
    print('Pilot',pilots,flush=True)
    if rate>=.85:
        views,lexical=evaluate(h,z,b,panels,inputs['meaning'],save)
        compare={k:[views[k][arm]['eligible'] for arm in ('Directed','Displaced')] for k in probe.REL}
        result=probe.decide(views['One']['Directed']['eligible']['rate'],rate,compare)
    else:
        views,lexical={},{}
        result=dict(pilot=False,decision='inconclusive')
    return dict(setup=digest(out/'setup.json'),raw=raw,pilots=pilots,views=views,meaning=lexical,
                result=result,decision=result['decision'])


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    args=inputs(root)
    if mode=='preflight':
        return preflight(out,root,*args)
    replay=mode=='verify'
    s=run(out,replay,*args)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['result'],'peak reserved',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
