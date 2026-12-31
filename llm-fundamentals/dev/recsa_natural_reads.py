"""F535. Use the F521 ordinary temporary intervention and reprice one F444 hit."""
import numpy as np
import torch

from recsa_eval import load_reader
from recsa_decoy_metrics import permission
from recsa_types import STOP, corpus, fixed, retrieve
from recsa_temporary import places, rolling
import recsa_index as index
import recsa_caller as caller
import recsa_partition as tree
from subword_common import vector

eq = np.testing.assert_array_equal


class Models:
    def __init__(self,paths):
        self.reader = load_reader(paths[435]/'DenseLong-16384.pt')
        weights = torch.load(paths[525]/'caller-4096.pt',map_location='cpu',weights_only=True)
        self.caller = caller.fresh(weights['table'])
        self.caller.load_state_dict(weights)
        self.caller.eval()
        with torch.cuda.device(1):
            self.locator = index.embed(paths[441])
        self.params = [vector(m) for m in (self.reader,self.locator,self.caller)]

    def frozen(self):
        for x,m in zip(self.params,(self.reader,self.locator,self.caller)):
            assert torch.equal(vector(m),x)

    def predict(self,x):
        # Match F525's padded 512-row caller batches, even for a single test window.
        assert x.ndim==2
        pad = (-len(x))%4
        source = x[:,STOP[:,None]+np.arange(-31,1)]
        ids = np.pad(source,((0,pad),(0,0),(0,0)))
        return caller.predict(self.caller,ids)[:len(x)]


def pools(x,lex):
    idx = np.arange(24,STOP[-1]-55)
    slots = idx[(lex['labels'][x[idx]]>0)&lex['complete'][x[idx+1]]]
    remote = slots.searchsorted(STOP-512,side='right')
    near = slots.searchsorted(STOP-56,side='right')-remote
    assert remote.min()>=8
    return dict(slots=slots,remote=remote,near=near)


def labels(x,lex,pool):
    """Post-forecast scoring labels only."""
    y = lex['labels'][x]
    target = y[STOP+1]
    old = y[pool['slots']]
    missing = np.array([t>0 and t not in old[:n] for t,n in zip(target,pool['remote'],strict=True)])
    recent = (target[:,None]==y[STOP[:,None]+np.arange(-511,1)]).any(1)
    return dict(target=x[STOP+1],name=target>0,absent=missing,distant=(target>0)&~missing&~recent)


def lookup(row):
    rank = np.empty((128,8),int)
    work = np.empty(128,int)
    last = 0
    for i,n in enumerate(row['remote']):
        if last!=n:
            last = n
            idx = tree.levels(row['keys'][:n],'Group',0)
        rank[i],work[i] = tree.search(idx,row['queries'][i])
    pos = row['slots'][rank[:,0]]
    return dict(rank=rank,work=work,pos=pos,active=places(pos)[:,2]>=0)


def compare(row):
    # F530 computes the dot products of permitted candidates on the locator GPU.
    keys,questions = (torch.as_tensor(row[k],device='cuda') for k in ('keys','queries'))
    chosen = keys[torch.as_tensor(row['rank'][:,0],device='cuda')]
    remote = (chosen*questions).sum(1).cpu().numpy()
    ends = np.r_[0,row['near'].cumsum()]
    ids = np.repeat(np.arange(128),row['near'])
    begin = row['remote'][ids]+np.arange(len(ids))-ends[ids]
    local = (keys[torch.as_tensor(begin,device='cuda')]*
             questions[torch.as_tensor(ids,device='cuda')]).sum(1).cpu().numpy()
    best = np.array([max(local[i:j],default=-2.) for i,j in zip(ends[:-1],ends[1:])])
    return dict(reprice=remote,best=best,allow=permission(remote,local,ends),
                tie=abs(remote.astype(float)-best)<=1e-5)


def rank(x,lex,locator,check=False):
    row = pools(x,lex)
    v = corpus.mask(x[row['slots'][:,None]+corpus.OFFSETS],lex)
    q = corpus.mask(x[STOP[:,None]+1+corpus.QUERY],lex)
    with torch.cuda.device(1):
        row.update(keys=fixed(locator,v,0),queries=fixed(locator,q,1))
        row.update(lookup(row))
        row.update(compare(row))
        if check:
            prior = retrieve(x,lex,locator,True)
            for k in ['slots','keys','queries','remote','near']:
                eq(row[k],prior[k])
            np.testing.assert_allclose(row['best'],prior['l'],rtol=0,atol=1.e-5)
    return row


def extract(z,target):
    ids = torch.as_tensor(target.astype('i8'),device='cuda')
    p = z.double().softmax(-1)
    assert torch.isfinite(p).all()
    log = p.gather(2,ids[:,None,None].expand(-1,2,1)).log2()
    assert torch.isfinite(log).all()
    return dict(log=log[:,:,0].cpu().numpy(),first=p.argmax(2).cpu().numpy())


def one(models,x,lex,check=False):
    row = rank(x,lex,models.locator,check)
    z = rolling(models.reader,x,row['pos'])
    assert z.dtype==torch.bfloat16 and z.shape==(128,2,10000)
    row.update(labels(x,lex,row))
    row.update(extract(z,row['target']))
    return row,z.view(torch.int16).cpu().numpy()


def changed_suffix(models,x,lex):
    ref,logits = one(models,x,lex,True)
    changed = x.copy()
    changed[STOP[57]+1:] = (changed[STOP[57]+1:]+129)%10000
    alt,z = one(models,changed,lex)
    n = ref['remote'][57]+ref['near'][57]
    for k in ('slots','keys'):
        eq(alt[k][:n],ref[k][:n])
    for k in ('queries','remote','near','rank','pos','reprice','best','allow','active'):
        eq(alt[k][:58],ref[k][:58])
    eq(logits[:58],z[:58])
    pair = models.predict(np.stack([x,changed]))
    eq(pair[0,:58],pair[1,:58])
    assert (x[STOP[57]+1:]!=changed[STOP[57]+1:]).all()


def collect(models,x,lex,out,verify):
    path = out/'logits.npy'
    assert verify==path.exists()
    disk = np.lib.format.open_memmap(path,mode='r' if verify else 'w+',
                                   dtype='<i2',shape=(512,128,2,10000))
    logit = models.predict(x)
    rows = []
    for i,text in enumerate(x):
        r,z = one(models,text,lex)
        if verify:
            eq(z,disk[i],strict=True)
        else:
            disk[i] = z
        rows.append(r)
        if (i+1)%32==0:
            print('replay' if verify else 'run',i+1,flush=True)
    disk.flush()
    a = {k:(np.concatenate if k in ('slots','keys') else np.stack)([r[k] for r in rows])
         for k in rows[0]}
    a.update(logit=logit,offsets=np.r_[0,np.cumsum([len(r['slots']) for r in rows])])
    return a
