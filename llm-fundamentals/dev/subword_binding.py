"""F372. A learned matching address on immutable 8-ID child messages."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from tokenizers import Tokenizer

import binding_head as head
import binding_panel as panel
import binding_probe as probe
import subword_attachments as previous
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store

SPEC=HERE.parent/'tasks/00360-subword-binding.json'
PIN='6a54593a491a4fb7f6ab44f17856fc957cb368c80a01435b50704ded6c29778c'
MODULES=sorted(set(previous.MODULES+[
    'binding_head','binding_panel','binding_probe','subword_binding','test_subword_binding','audit372']))
eq=np.testing.assert_array_equal
state=previous.prior.old.base.state
stamp=previous.stamp


def inputs(root):
    f=root/'exp_00368/001_attachments'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['setup']==digest(f/'setup.json')
    earlier,p,_,_,a,_,_=previous.inputs(root)
    cfg=load(f/'setup.json')
    assert cfg.pop('observations') and cfg.pop('checks') and cfg.pop('training') and cfg==earlier
    setup=bind(p[257],SPEC,MODULES)
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    panels=panel.texts(tok,a)
    data=panel.samples(panels)
    counts=panel.qualify(panels,data)
    setup.update(f368=PIN,panels=stamp(panels),data=stamp(data),counts=counts)
    return setup,p,f,panels,data


@torch.no_grad()
def encode(m,ids):
    # F368 encoded 32 two-child packets per group. Save the actual FP16 child.
    x=torch.as_tensor(ids.reshape(-1,8).astype('i8'),device='cuda')
    assert len(x)%64==0
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        children=torch.cat([m.tree.encode(row) for row in x.split(64)])
    assert torch.equal(children,children.half().float()) and torch.isfinite(children).all()
    return children.half().cpu().numpy().reshape(-1,512)


@torch.no_grad()
def contents(m,packet):
    # A copy of the opaque message supplies both sides of the frozen merge.
    x=torch.as_tensor(packet.astype('f4'),device='cuda').view(-1,2,256)
    assert len(x)%64==0
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        reads=torch.cat([m.tree.read(v).argmax(-1) for v in x.split(64)])
        raw=torch.cat([m.tree.merge(v.repeat_interleave(2,0),1) for v in x.split(32)])
    buf=torch.zeros((52224,512),device='cuda')
    buf[:len(x)]=raw.reshape(-1,512)
    # Match the shape of the F368 projection. Padding rows are discarded.
    key=m.key(buf)[:len(x)].half().cpu().numpy()
    merged=raw.half().cpu().numpy().reshape(-1,512)
    assert np.isfinite(merged).all() and np.isfinite(key).all()
    return dict(packet=packet,read=reads.cpu().numpy().astype('<u2'),raw=merged,key=key)


def reference(f,x,v):
    s=load(f/'verified.json')
    path=f/'Paired.npz'
    assert digest(path)==s['raw']['Paired']
    with np.load(path) as z:
        # Match IDs across files without depending on the F368 name sort order.
        k={bytes(a):i for i,a in enumerate(x.reshape(-1,8))}
        row=[k[bytes(y[:8])] for y in z['ids'][512:]]
        assert len(row)==512
        keys=v['key'][row]
        eq(v['raw'][row],z['raw'][512:],strict=True)
        eq(keys,z['keys'][512:],strict=True)
    score,_=previous.probe.score(keys.reshape(256,-1))
    assert score==s['views']['LocalKey'] and score['rate']==.8125
    return score


def inference(m,panels,preflight_only=False):
    x=np.vstack([panels[k] for k in panel.PANELS]).reshape(-1,8)
    a=contents(m,encode(m,x))
    if preflight_only:
        # Preserve the observed failure and replicate in a different batch order.
        ix=np.random.default_rng(3725).permutation(len(x))
        repeated=contents(m,encode(m,x[ix]))
        for k,row in repeated.items():
            eq(a[k],row[np.argsort(ix)],strict=True)
    else:
        eq(a['read'],x,strict=True)
    return a


def preflight(out,cfg,p,f,panels,data):
    probe.controls()
    m=previous.prior.old.reopen(p,'Paired')
    initial=state(m)
    v=inference(m,panels,preflight_only=True)
    source=reference(f,panels['Original'],v)
    cfg['checks']=dict(state=initial,local=source,stamp=stamp(v))
    assert state(m)==initial
    n=len(v['read'])
    assert n==4608
    truth=np.vstack([panels[k] for k in panel.PANELS]).reshape(-1,8)
    failed=np.flatnonzero((truth!=v['read']).any(1))
    if len(failed):
        cfg['blocked']=dict(rows=failed.tolist(),
                            sha=store(out,'blocked',dict(v,expected=truth),False)[0])
    cfg['observations']=observations(SPEC,{k:(len(failed) if k=='exact' else 0,v) for k,v in dict(
        texts=n//2,choices=n,pairs=32768,prior=512,exact=n,mechanism=4,decision=10).items()})
    write(out/'setup.json',cfg)
    print('F368 LocalKey',source['rate'],'exact child reads',n-len(failed),'of',n,cfg['counts'])
    if len(failed):
        print('Blocked before training. Incorrect child rows',failed)


def run(out,p,panels,data,checks,replay):
    raw={}
    def save(name,z):
        raw[name]=store(out,name,z,replay)[0]
    m=previous.prior.old.reopen(p,'Paired')
    assert state(m)==checks['state']
    v=inference(m,panels)
    assert stamp(v)==checks['stamp']
    children={k:encode(m,data[k]) for k in ('train','pilot')}
    assert state(m)==checks['state']
    save('panels',panels)
    save('data',data)
    save('children',children)
    save('evaluation',v)
    del m
    a=head.messages(children['train'],children['pilot'],v['packet'],data['pairs'])
    save('heads',a)
    pilot={k:probe.pilot(a[k+'-pilot'],data['probe']) for k in head.ARMS}
    pilot['Raw']=probe.pilot(children['pilot'],data['probe'])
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
        start+=n
    assert start==2304
    result=probe.decision(views)
    return dict(setup=digest(out/'setup.json'),raw=raw,pilot=pilot,views=views,
                result=result,decision=result['decision'])


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    args=inputs(root)
    if mode=='preflight':
        return preflight(out,*args)
    cfg,p,_,panels,data=args
    earlier=load(out/'setup.json')
    assert 'blocked' not in earlier,'F372 stopped at preflight'
    checks=earlier.pop('checks')
    assert earlier.pop('observations') and earlier==cfg
    replay=mode=='verify'
    s=run(out,p,panels,data,checks,replay)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['result'],s['pilot'],'peak reserved',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
