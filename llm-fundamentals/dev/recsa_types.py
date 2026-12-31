"""F459. Two full next-word distributions, with restricted and unrestricted mixing."""
import numpy as np
import torch
from recsa_transfer import dist,locator,corpus,gate

WINDOWS = 120
COUNT = 128
STOP = np.arange(16384-COUNT,16384)
ARMS = ('Recent','Copy','Relative','Typed','Selective')


def fixed(model,array,side):
    # A last partial batch must not change earlier scores by selecting
    # a different BF16 kernel when later records are added.
    if not len(array):
        return np.empty((0,128),'f')
    block = 128 if side else 512
    pad = (-len(array))%block
    augmented = np.pad(array,((0,pad),(0,0)))
    return locator.embed(model,augmented,side)[0][:len(array)].cpu().numpy()


def retrieve(x,lex,model,check=False):
    """Offline batching. A key becomes visible once its center is 56 tokens old."""
    idx = np.arange(24,STOP[-1]-55)
    slots = idx[(lex['labels'][x[idx]]>0)&lex['complete'][x[idx+1]]]
    v = corpus.mask(x[slots[:,None]+corpus.OFFSETS],lex)
    q = corpus.mask(x[STOP[:,None]+1+corpus.QUERY],lex)
    keys = fixed(model,v,0)
    queries = fixed(model,q,1)
    remote = slots.searchsorted(STOP-512,side='right')
    stop = slots.searchsorted(STOP-56,side='right')
    best = []
    for i,(a,b) in enumerate(zip(remote,stop)):
        scores = (keys[:b]*queries[i]).sum(1)
        r = np.argmax(scores[:a]) if a else -1
        near = np.argmax(scores[a:])+a if b>a else -1
        best.append([slots[r] if a else -1,scores[r] if a else -2.,
                     slots[near] if b>a else -1,scores[near] if b>a else -2.])
        if check and i in (0,57,COUNT-1):
            p = STOP[i]
            c,k,u = corpus.one(x,p,lex)
            h,g = gate.near(x,p,lex)
            np.testing.assert_array_equal(np.r_[c,h],slots[:b])
            np.testing.assert_array_equal(np.vstack((k,g)),v[:b])
            np.testing.assert_array_equal(u,q[i])
            both = fixed(model,np.vstack((k,g)),0)
            probe = fixed(model,u[None],1)
            np.testing.assert_array_equal((both*probe).sum(-1),scores)
    pos,r,local,l = np.array(best).T
    w = np.where(remote==0,0.,np.where(stop==remote,1.,1/(1+np.exp((l-r)/.07))))
    return dict(slots=slots,keys=keys,queries=queries,remote=remote,near=stop-remote,
                pos=pos.astype(int),local=local.astype(int),r=r,l=l,w=w)


def splice(x,r):
    a = x[STOP[:,None]+np.arange(-1023,1)]
    b = a.copy()
    ok = r['pos']>=0
    b[ok,-81:-32] = x[r['pos'][ok,None]+np.arange(-24,25)]
    return a,b


@torch.no_grad()
def read(reader,views):
    model,pools = reader
    model.rot = dist.prompt.bench.rotations(1024,'cuda')
    output = []
    for piece in torch.as_tensor(views,dtype=torch.long,device='cuda').split(4):
        pos = torch.full((len(piece),),1023,device='cuda')
        logits,_ = dist.prompt.batch_read(model,piece,pos,pools)
        assert logits.dtype==torch.bfloat16
        output.append(logits)
    return torch.cat(output)


def mix(a,b,subset,w):
    """Conditional redistribution preserves mass exactly outside the subset."""
    m = a[:,subset].sum(1,keepdims=True)
    raw = (1-w)*a+w*b
    typed = a.clone()
    typed[:,subset] = (1-w)*a[:,subset]+w*m*b[:,subset]/b[:,subset].sum(1,keepdims=True)
    return (a,b,raw,typed,torch.where(m>=.10,typed,a)),m


def ordinary(reader,x,r,subset):
    a,b = splice(x,r)
    z,t = [read(reader,item) for item in (a,b)]
    w = torch.tensor(r['w'][:,None],device='cuda')
    ids = torch.as_tensor(x[STOP+1].astype('i8'),device='cuda')
    variants,m = mix(z.double().softmax(1),t.double().softmax(1),subset,w)
    probs = torch.stack(variants,1)
    assert float((probs.sum(2)-1).abs().max())<1e-10 and (probs>0).all()
    loss = -probs.gather(2,ids[:,None,None].expand(-1,len(ARMS),1)).squeeze(2).log2()
    return dict(r,target=ids.cpu().numpy(),mass=m[:,0].cpu().numpy(),
                loss=loss.cpu().numpy(),top=probs.argmax(2).cpu().numpy(),
                raw=torch.stack([z,t]).view(torch.int16).cpu().numpy())


def paired(reader,old,name,subset,limit):
    y = old['tgt'][:limit]
    assert subset[y].all()
    targets = torch.as_tensor(y.repeat(2,axis=0),device='cuda')
    w = torch.tensor(old[name+'_Relative_weight'][:limit].repeat(2)[:,None],device='cuda')
    z,t = [read(reader,old[name+'_'+arm+'_ids'][:limit].reshape(-1,1024))
           for arm in ('Recent','Copy')]
    variants,m = mix(z.double().softmax(1),t.double().softmax(1),subset,w)
    result = {}
    for arm,p in zip(ARMS,variants,strict=True):
        s = p.gather(1,targets).log2().cpu().numpy().reshape(limit,2,2)
        if arm in ARMS[:3]:
            np.testing.assert_allclose(s,old[name+'_'+arm][:limit],rtol=0,atol=1.e-11)
        result[arm] = s
    for arm,v in zip(ARMS,(z,t)):
        # F452 normalizes in batches of four, including the FP64 reduction.
        base = torch.cat([item.double().log_softmax(-1).gather(-1,ans)/np.log(2)
                          for item,ans in zip(v.split(4),targets.split(4),strict=True)])
        np.testing.assert_array_equal(base.cpu().numpy().reshape(limit,2,2),old[name+'_'+arm][:limit])
    result['mass'] = m.cpu().numpy().reshape(limit,2)
    result['other'] = t.double().softmax(1)[:,subset].sum(1).cpu().numpy().reshape(limit,2)
    return result


def collect(rows):
    result = {'offsets':np.cumsum([0]+[len(x['slots']) for x in rows])}
    for k in rows[0]:
        result[k] = (np.concatenate if k in ('keys','slots') else np.stack)([x[k] for x in rows])
    return result
