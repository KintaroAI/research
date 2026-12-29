"""F190. Memory compression on frozen layer-two states, with boundary-only downstream scoring."""
import hashlib
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

from crossed_graph import digest, write
import latent_codec as codec
import search_routes as audit
import search_reader as reader

SPEC=audit.HERE.parent/'tasks/00178-latent-message.json'
TRAIN='0a77eb848de7ac0de002ac9b827c657e289239a6b3b0f4a76e339fc122f06812'
SEED=1461
STEPS=4000
T=8192
KINDS=('Mean','Set','Ordered')


def bind(cache,archive):
    assert audit.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision()=='highest'
    with (cache/'train.bin').open('rb') as raw:
        assert hashlib.file_digest(raw,'sha256').hexdigest()==TRAIN==audit.load(cache/'manifest.json')['train']['sha']
    train=np.fromfile(cache/'train.bin',np.uint8,count=T*128).reshape(128,T)
    valid=audit.inputs(cache,archive)[:T+1]
    test=audit.inputs(cache,archive,'report')[320*T:336*T+1]
    report=test[:-1].reshape(16,T)
    labels=test[8::8].reshape(16,-1)
    assert np.array_equal(labels,test[1:].reshape(16,T)[:,7::8])
    assert len(set(map(bytes,[*train,valid[:T],*report])))==145
    meta=dict(spec_sha256=digest(SPEC),training=TRAIN,stream=audit.STREAM,
              source=audit.WEIGHTS[SEED],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
              code=audit.sources('latent_message','latent_codec','search_routes','search_reader',
                                 'story_normalized','crossed','check_story_depth'))
    return meta,[torch.as_tensor(x,device='cuda') for x in (train,valid,report,labels)]


def rate(step):
    t=max(0,(step-100)/(STEPS-100))
    return .0008*min(1.,step/100)*(.55+.45*math.cos(math.pi*t))


def optimizer(m):
    return torch.optim.AdamW(m.parameters(),lr=rate(1),weight_decay=.01,betas=(.9,.95),fused=True)


def update(m,opt,x,step):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]['lr']=rate(step)
    with torch.autocast('cuda',torch.bfloat16):
        y=m(x)
    loss=F.mse_loss(y.float(),x)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    return torch.stack([loss.detach(),norm.detach()])


@torch.no_grad()
def normalization(h):
    mean=h.mean((0,1))
    scale=(h-mean).square().mean().sqrt()
    return mean,scale


def preflight(src,valid):
    x=valid[:T].reshape(1,T)
    target=valid[8::8].long()
    native=src(x.long())[:,7::8]
    raw=codec.lower(src,x)
    z=codec.upper(src,raw)
    split=float(abs(native-z).max())
    loss_error=reader.check_score(z[0],target)
    bpb=float(reader.score(z[0],target)[:,0].mean())
    boundary=4096
    edited=x.clone()
    edited[:,boundary:]=255-edited[:,boundary:]
    alt=codec.lower(src,edited)
    mu,s=normalization(raw)
    groups=((raw-mu)/s).view(-1,8,256)
    other=((alt-mu)/s).view(-1,8,256)
    movement,effects,unchanged,isolation=[],[],[],[]
    params={}
    for kind in KINDS:
        m=codec.init(kind).cuda()
        for key,value in m.state_dict().items():
            if key in params:
                assert torch.equal(params[key],value)
            params[key]=value.clone()
        with torch.no_grad():
            msg=m.encode(groups)
            assert msg.shape==(1024,256)
            ref=m(groups)
            held=m.decoder(msg.clone().roll(1,0)).roll(-1,0)
            isolation.append(float(abs(ref-held).max()))
            reconstruction=codec.upper(src,s*ref.view_as(raw)+mu)
            after=codec.upper(src,s*m(other).view_as(alt)+mu)
            delta=abs(reconstruction-after)
            effects.append(float(delta[:,512:].max()))
            unchanged.append(float(delta[:,:512].max()))
            if kind=='Set':
                symmetry=float(abs(m.encode(groups.flip(1))-msg).max())
        opt=optimizer(m)
        old=m.decoder.output.weight.detach().clone()
        result=update(m,opt,groups[:128],80)
        assert result.isfinite().all() and result[1]>0
        assert all(int(opt.state[p]['step'])==1 and p.grad.isfinite().all() for p in m.parameters())
        movement.append(float(abs(old-m.decoder.output.weight.detach()).max()))
    print('source loss, split, loss error, sensitivity, update, future, isolation, set',
          bpb,split,loss_error,min(effects),min(movement),max(unchanged),max(isolation),symmetry)
    assert max(split,loss_error,max(unchanged),max(isolation),symmetry)<=.0001
    assert bpb<1.2 and min(effects)>.0001 and min(movement)>.00001
    obs=[(0,3),(0,16384),(0,3),(bpb,1024),(min(effects),3),(min(movement),3),
         (split,1),(max(unchanged),3),(max(isolation),3),(symmetry,1),(loss_error,1)]
    spec=audit.load(SPEC)
    return [dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
        for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'],obs,strict=True)]


@torch.no_grad()
def states(src,x):
    return torch.cat([codec.lower(src,y) for y in x.split(4)])


@torch.no_grad()
def error(m,x):
    return float(F.mse_loss(m(x),x))


def fit(kind,train,valid,index,path,stats):
    m=codec.init(kind).cuda()
    opt=optimizer(m)
    start=time.monotonic()
    trace={'0':error(m,valid)}
    history=torch.empty((STEPS,2),device='cuda')
    for step in range(1,STEPS+1):
        batch=train.index_select(0,index[step-1])
        history[step-1]=update(m,opt,batch,step)
        if step in (500,1000,2000,4000):
            assert history[:step].isfinite().all() and torch.isfinite(history[:step,1]).all()
            assert all(int(opt.state[p]['step'])==step for p in m.parameters())
            trace[str(step)]=error(m,valid)
            print(kind,step,'validation',round(trace[str(step)],6),
                  'time',round(time.monotonic()-start,2),flush=True)
    torch.save(dict(kind=kind,weights=m.state_dict(),trace=trace,mu=stats[0],scale=stats[1],
                    history=history),path)
    return m.eval()


def load(path):
    ckpt=torch.load(path,map_location='cuda',weights_only=True)
    m=codec.init(ckpt['kind']).cuda()
    m.load_state_dict(ckpt['weights'])
    return m.eval(),ckpt


def reduce_rows(arr):
    assert arr.shape==(16,1024,13) and np.isfinite(arr).all()
    a=arr.astype(float)
    means=a.mean((0,1))
    return dict(relative=float(means[0]/means[1]),mse=float(means[0]),bpb=float(means[2]),
        byte_error=float(means[3]),agreement=float(means[4]),slots=means[5:].tolist(),
        rows=a[:,:,:5].mean(1).tolist())


@torch.no_grad()
def evaluate(src,hidden,labels,stats,out,m,kind,verify):
    mu,scale=stats
    groups=((hidden-mu)/scale).reshape(-1,8,256)
    def compress(x):
        return x.mean(1) if m is None else m.encode(x)
    def expand(x):
        return x[:,None].expand(-1,8,-1) if m is None else m.decoder(x)
    if kind=='Native':
        decoded=groups
        diagnostics={}
    else:
        message=compress(groups)
        # Reassign completed messages cyclically; only the reconstruction test uses these.
        decoded=expand(message)
        diagnostics=dict(reverse=float(F.mse_loss(expand(compress(groups.flip(1))),groups)),
              erased=float(F.mse_loss(expand(torch.zeros_like(message)),groups)),
              reassigned=float(F.mse_loss(expand(message.roll(1,0)),groups)))
    loss=(groups-decoded).square().mean(-1)
    truth=groups.square().mean((1,2))
    target=labels.long().reshape(-1)
    recon=decoded.reshape_as(hidden)*scale+mu if kind!='Native' else hidden
    logits=torch.cat([codec.upper(src,z) for z in recon.split(2)]).reshape(-1,256)
    ref=torch.cat([codec.upper(src,z) for z in hidden.split(2)]).reshape(-1,256)
    assert reader.check_score(logits,target)<1e-4
    raw=torch.cat([loss.mean(1,keepdim=True),truth[:,None],reader.score(logits,target),
                   (ref.argmax(-1)==logits.argmax(-1))[:,None],loss],dim=1)
    arr=raw.reshape(16,1024,13).cpu().numpy()
    path=out/(kind+'.npy')
    if verify:
        np.testing.assert_array_equal(np.load(path),arr)
    else:
        np.save(path,arr)
    rec=dict(reduce_rows(arr),sha=digest(path),**diagnostics)
    print(kind,'error, bpb, agreement',*[round(rec[k],6) for k in ('relative','bpb','agreement')],flush=True)
    return rec


def decision(results):
    m,s,o=(results[k] for k in KINDS)
    checks=[o['mse']<=.80*m['mse'],o['mse']<=.90*s['mse'],o['reverse']>=1.10*o['mse'],
            o['bpb']<m['bpb']]
    status='success' if all(checks) else ('inconclusive' if all(checks[:3]) else 'negative')
    return dict(checks=checks,decision=status)


def main(mode,out,cache,archive):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    start=time.monotonic()
    torch.use_deterministic_algorithms(True)
    info,(train,valid,test,labels)=bind(cache,archive)
    src=audit.frozen(archive,SEED)
    out.mkdir(exist_ok=True,parents=True)
    f=out/'setup.json'
    if mode=='preflight':
        write(f,dict(info,observations=preflight(src,valid)))
        return
    verify=mode=='verify'
    assert mode in ('run','verify') and all(audit.load(f)[k]==v for k,v in info.items())
    h=states(src,train)
    stats=normalization(h)
    mu,scale=stats
    train=((h-mu)/scale).view(-1,8,256)
    del h
    val=((states(src,valid[None,:T])-mu)/scale).view(-1,8,256)
    hidden=states(src,test)
    index=torch.randint(len(train),(STEPS,128),device='cuda',
                        generator=torch.Generator(device='cuda').manual_seed(190))
    results={}
    for kind in ('Native','Direct',*KINDS):
        rec={}
        model=None
        if kind in KINDS:
            path=out/(kind+'.pt')
            if not verify:
                fit(kind,train,val,index,path,stats)
            model,ckpt=load(path)
            assert torch.equal(mu,ckpt['mu']) and torch.equal(scale,ckpt['scale'])
            assert ckpt['history'].shape==(STEPS,2) and ckpt['history'].isfinite().all()
            assert ckpt['trace']['4000']==error(model,val)
            rec.update(weights=digest(path),trace=ckpt['trace'],parameters=sum(p.numel() for p in model.parameters()),
                       decoder=sum(p.numel() for p in model.decoder.parameters()))
        results[kind]=dict(rec,**evaluate(src,hidden,labels,stats,out,model,kind,verify))
    obj=dict(setup=digest(f),results=results,**decision(results))
    if verify:
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,obj['decision'],round(time.monotonic()-start,2),'seconds')


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
