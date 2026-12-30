"""F394. Train identical Joint readers on the three distance-trained writers."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store
import subword_transferread as ref
from subword_transferread import base,former,switch
import gaptransfer_probe as task

SPEC=HERE.parent/'tasks/00382-subword-gaptransfer.json'
MODULES=ref.MODULES+['gaptransfer_probe','subword_gaptransfer','test_subword_gaptransfer','audit394']
eq=np.testing.assert_array_equal


def inputs(root):
    c,p,_,parts,training=ref.inputs(root)
    cfg=bind(p[257],SPEC,MODULES)
    for k,name in [(366,'distance'),(386,'confirm'),(388,'transferread')]:
        d=p[k]=root/f'exp_{k:05d}'/('001_'+name)
        r=load(d/'verified.json')
        assert r==load(d/'scores.json') and r['setup']==digest(d/'setup.json')
        z=load(d/'setup.json')
        assert z['f257']==cfg['f257']
        cfg['f'+str(k)]=digest(d/'verified.json')
        if k==366:
            assert z['initial']==base.state(ref.get(p,'Split'))
            for key in task.ARMS:
                x=r['training'][key]
                assert x['steps']==8192 and digest(d/(key+'.pt'))==x['weights']
                assert digest(d/(key+'-updates.npy'))==x['log']
        if k==386:
            assert digest(d/'source.json')==z['source']
            assert digest(d/'panel.npz')==load(d/'source.json')['panel']
            with np.load(d/'panel.npz') as a:windows=a['active'][256:,:224]
        if k==388:
            for j,v in c.items():assert z[j]==v
            assert digest(d/'SplitJoint.pt')==r['training']['SplitJoint']['weights']
            cfg['training']=c['training']
            cfg['initial']=r['training']['SplitJoint']['initial']
            for label in ['Contiguous','Gap','OldContiguous','OldGap']:
                assert digest(d/(label+'.npz'))==r['raw'][label]
    vocab=[bytes.fromhex(x) for x in load(p[257]/'pieces.json')]
    new=dict(task.old.order.panels(windows,vocab))
    panels={j+k:(new[k] if j=='New' else parts[j+k]) for j in task.GROUPS for k in task.PAIR}
    cfg['test']={k:fingerprint(v['ids']) for k,v in panels.items()}
    return cfg,p,panels,training


def writer(p,name):
    model=ref.get(p,'Split')
    if name!='Split':
        model.load_state_dict(torch.load(p[366]/(name+'.pt'),map_location='cpu',weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(m,head,part):
    x=former.encode(m,part['ids'])
    y=[v.cpu().numpy() for v in head.outputs(base.gpu(x).float())]
    return ref.task.combine(y)[0],fingerprint(x)


def qualify(cfg,p,train,parts):
    task.test()
    _,bad,_,rows,gap=train
    labels,actual,ix=[base.gpu(x) for x in (bad[:256],gap[:256],np.arange(256))]
    for name in task.ARMS:
        m=writer(p,name)
        initial=base.state(m)
        x=base.gpu(former.encode(m,rows[:256]))
        model=ref.task.make('cuda','Joint')
        assert base.state(model)==cfg['initial']
        step=ref.task.update(model,x,labels,actual,ix,'Joint')
        assert base.state(model)==cfg['initial']
        y=step(ix,base.gpu(.0001))
        assert torch.isfinite(y).all() and base.state(model)!=cfg['initial']
        assert model.ff[-1].weight.grad.norm()>0 and model.second.weight.grad.norm()>0
        assert base.state(m)==initial and all(v.grad is None for v in m.parameters())
        del model,m,step
    cfg['observations']=observations(SPEC,{k:(0,n) for k,n in dict(
        archives=3,training=len(rows),copy=8,original=4,frozen=3,mix=2,rules=5).items()})


def baseline(cfg,p,parts):
    head=ref.task.make('cuda','Joint')
    head.load_state_dict(torch.load(p[388]/'SplitJoint.pt',map_location='cpu',weights_only=True))
    m=writer(p,'Split')
    for k,d in parts.items():
        if k.startswith('New'):continue
        y,code=predict(m,head.eval(),d)
        with np.load(p[388]/(k+'.npz')) as z:
            eq(y,z['SplitJoint'])
            eq(d['perm'],z['perm'])
        assert code==load(p[388]/'verified.json')['wires']['Split'+k]
    cfg['checks']={}
    for k in ('Split',*task.ARMS):
        model=writer(p,k)
        cfg['checks'][k]=switch.readback(model,{j:parts['New'+j] for j in task.PAIR})
        print('Exact',k,[v['exact'] for v in cfg['checks'][k].values()],flush=True)
    return head.eval()


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,parts,train=inputs(root)
    setup=out/'setup.json'
    head=baseline(cfg,p,parts)
    if mode=='preflight':
        qualify(cfg,p,train,parts)
        return write(setup,cfg)
    a=load(setup)
    assert a.pop('observations') and a==cfg
    verify=mode=='verify'
    starts,bad,steps,rows,gaps=train
    device=[base.gpu(v) for v in (bad,steps,gaps)]
    scores={k:dict(perm=d['perm']) for k,d in parts.items()}
    weights,raw,wires={},{},{}
    for k in ('Split',*task.ARMS):
        m=writer(p,k)
        before=base.state(m)
        if k!='Split':
            table=None
            if not verify:
                table=torch.empty((len(rows),4,512),device='cuda',dtype=torch.float16)
                for i in range(0,len(rows),8192):
                    table[i:i+8192].copy_(base.gpu(former.encode(m,rows[i:i+8192])))
                    if i%65536==0:print(k,i,flush=True)
            head,weights[k]=ref.fit(out,k,'Joint',table,device,verify)
            assert weights[k]['initial']==cfg['initial']
            del table
        for name,d in parts.items():
            scores[name][k],wires[k+name]=predict(m,head,d)
        assert base.state(m)==before
        del m,head
    for name,x in scores.items():raw[name]=store(out,name,x,verify)[0]
    result={}
    for group in task.GROUPS:
        record=task.analyze(*(scores[group+k] for k in task.PAIR))
        result[group or 'Main']=record
        print(group or 'Main',record['combined'],flush=True)
    summary=dict(setup=digest(setup),training=weights,raw=raw,wires=wires,results=result,
                 decision=result['New']['changes']['Blend']['decision'])
    if verify:assert summary==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),summary)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
