"""F431. Construct matched long prompts and score the fixed pair of endings."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from recsa_kernel import bench,kernel
from subword_common import load,stream

LENGTHS = (4096,16384,65536)
ARMS = ('Dense','Learned')


def pick():
    rng = np.random.default_rng(4311)
    return np.concatenate([np.sort(rng.choice(np.arange(a,b),(b-a)//4,replace=False))
                           for a,b in ((0,128),(128,256),(256,512))])


def placement(x,cue,q,pieces):
    assert cue+1<q
    end = [i for i in range(cue+1,q) if bytes.fromhex(pieces[x[i]]).rstrip().endswith((b'.',b'!',b'?'))]
    mid = (cue+q)//2
    if end:
        return min(end,key=lambda i:abs(i-mid))+1,True
    return mid+1,False


def make(panel,f257):
    _,x,q,tgt,cue,_ = panel
    ids = x.cpu().numpy().reshape(512,2,1024)
    cue = cue[::2].cpu().numpy()
    q = q[::2].cpu().numpy()
    assert q.min()>cue.min() and np.all(cue+1<q)
    pieces = load(f257/'pieces.json')
    chosen = pick()
    where = [placement(ids[i,0],cue[i],q[i],pieces) for i in chosen]
    size = max(LENGTHS)-1024
    text = stream(f257,'train')[:len(chosen)*size].reshape(len(chosen),size)
    return dict(ids=ids[chosen],cue=cue[chosen],q=q[chosen],tgt=tgt[::2].cpu().numpy()[chosen],
                insert=np.array([x[0] for x in where]),sentence=np.array([x[1] for x in where]),
                text=text,chosen=chosen)


def extend(data,n,gap):
    count = len(data['ids'])
    x = np.empty((count,2,n),dtype=np.int64)
    extra = n-1024
    for i,ids in enumerate(data['ids']):
        k = data['insert'][i] if gap else 0
        x[i,:,:k] = ids[:,:k]
        x[i,:,k:k+extra] = data['text'][i,:extra]
        x[i,:,k+extra:] = ids[:,k:]
    return x,data['q']+extra,data['cue']+(0 if gap else extra)


def controls(data):
    ids = data['ids']
    seen = set()
    for n in LENGTHS:
        for gap in (True,False):
            x,q,cue = extend(data,n,gap)
            assert np.array_equal(q,data['q']+n-1024)
            assert np.all((x[:,0]!=x[:,1]).sum(-1)==1)
            assert np.array_equal((x[:,0]!=x[:,1]).argmax(-1),cue)
            assert (cue<q).all() and (q+1<n).all()
            for i,(pos,k) in enumerate(zip(q,data['insert'])):
                if not gap:
                    k = 0
                h = x[i,:,k:k+n-1024]
                assert (h==data['text'][i,:n-1024]).all()
                assert np.array_equal(x[i,:,pos+1],ids[i,:,data['q'][i]+1])
            if gap:
                assert np.array_equal(x[:,0,-1024:],x[:,1,-1024:])
                assert np.all(cue<n-1024)
            else:
                assert np.array_equal(x[:,:,-1024:],ids)
            seen.add((n,gap))
    assert len(seen)==6
    return int((data['q']==1022).sum())


def hidden(model,x,positions,pools):
    records = []
    state = model.table(x)
    idx = torch.arange(len(x),device=x.device)
    for layer,pool in zip(model.layers,pools,strict=True):
        q,k,v = bench.core.qkv(layer,state)
        y,rec = kernel.fused(q,k,v,model.rot,pool,True)
        records.append(rec[idx,:,positions,-1,:])
        state = bench.core.update(layer,state,y)
    return model.norm(state),torch.stack(records,1)


@torch.no_grad()
def batch_read(model,ids,positions,pools,check=False):
    sel = (torch.arange(len(ids),device='cuda'),positions)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        if pools is None:
            return model(ids,sel),None
        h,opened = hidden(model,ids,positions,pools)
        if check:
            assert torch.equal(h,kernel.hidden(model,ids,pools))
        return model.read(h[sel]),opened


@torch.no_grad()
def evaluate(model,x,q,cue,tgt,pools):
    b,n = x.shape[0],x.shape[-1]
    model.rot = bench.rotations(n,'cuda')
    ids = torch.as_tensor(x.reshape(2*b,n),device='cuda')
    positions = torch.as_tensor(q.repeat(2),device='cuda')
    ends = torch.as_tensor(tgt.repeat(2,axis=0),device='cuda')
    slots,raw = [],[]
    idx = 0
    for seq in ids.split(min(4,65536//n)):
        z,opened = batch_read(model,seq,positions[idx:idx+len(seq)],pools)
        raw.append(z.double().log_softmax(-1).gather(-1,ends[idx:idx+len(seq)])/np.log(2))
        if opened is not None:
            slots.append(opened)
        idx += len(seq)
    scores = torch.cat(raw).reshape(b,2,2).cpu().numpy()
    assert np.isfinite(scores).all()
    out = dict(scores=scores,cue=cue,q=q)
    if slots:
        # Only measure the cue after the forward pass finishes.
        slots = torch.cat(slots).reshape(b,2,4,4,8).cpu().numpy()
        out.update(slots=slots,hit=(slots==cue[:,None,None,None,None]//8).any(-1))
    return out
