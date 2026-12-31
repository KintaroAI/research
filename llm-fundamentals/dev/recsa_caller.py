"""F525. Detect the prefix of a later mention before asking for any memory."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from recsa_locator import Layer
from subword_common import cosine,stream

N = 131072
VALID = 4096
SEED = 5251
CAL = 348_000_000
ORD = 330_000_000
CHECKS = (512,2048,4096)


class Caller(nn.Module):
    def __init__(self,table):
        super().__init__()
        self.register_buffer('table',table.detach().clone())
        self.project = nn.Linear(256,128,bias=False)
        self.position = nn.Parameter(torch.randn(32,128)*.1)
        self.trunk = nn.Sequential(Layer(),Layer(),nn.LayerNorm(128))
        self.head = nn.Linear(128,1)

    def forward(self,ids):
        assert ids.shape[1]==32
        x = F.layer_norm(self.table[ids],(256,))
        h = self.trunk(self.project(x)+self.position)
        return self.head(h[:,-1]).flatten().float()


def fresh(table):
    torch.manual_seed(SEED)
    return Caller(table).cuda()


def before(ids,ends):
    return ids[np.asarray(ends)[:,None]+np.arange(-32,0)]


def inputs(f257,pairs,lex):
    x = stream(f257,'train')
    pos = pairs[:,1]
    assert len(pos)==N+VALID and np.all(pos-pairs[:,0]>=58)
    assert pos.max()<ORD and np.all(np.diff(pos)>0)
    assert (lex[x[pos]]>0).all() and (lex[x[pos]]==lex[x[pairs[:,0]]]).all()
    rng = np.random.default_rng(SEED)
    random = rng.integers(ORD+32,CAL,size=7*N+VALID)
    order = np.c_[rng.permutation(N).reshape(-1,32),
                  N+rng.permutation(7*N).reshape(-1,224)].astype('i4')
    rows = np.r_[pos[:N],random[:7*N],pos[N:],random[7*N:]]
    assert rows.max()<CAL and rows.min()>=32
    return before(x,rows),rows,order


@torch.no_grad()
def predict(model,ids):
    x = torch.as_tensor(ids,dtype=torch.long,device='cuda').reshape(-1,32)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p = torch.cat([model(t) for t in x.split(512)])
    assert torch.isfinite(p).all()
    return p.cpu().numpy().reshape(tuple(ids.shape[:-1]))


def update(model,opt,x,i,lr):
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]['lr']=float(lr)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=model(x[i])
        loss=F.binary_cross_entropy_with_logits(y,(i<N).float())
    loss.backward()
    norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack([loss.detach(),norm])


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01,fused=True)


def fit(table,tokens,order,out,verify):
    model=fresh(table)
    w=model.table.clone()
    opt=optimizer(model)
    data=torch.as_tensor(tokens.astype('i4'),device='cuda')
    rates=cosine(4096,128,.0003)
    checks=[]
    log=[]
    for step,idx in enumerate(torch.as_tensor(order,device='cuda'),1):
        if not verify:
            log.append(update(model,opt,data,idx,rates[step-1]))
        if step in CHECKS:
            fp=out/f'caller-{step}.pt'
            if verify:
                model.load_state_dict(torch.load(fp,weights_only=True,map_location='cuda'))
            else:
                torch.save(model.state_dict(),fp)
            assert torch.equal(w,model.table)
            z=predict(model,data[-2*VALID:]).reshape(2,VALID)
            checks.append(z)
            rate=(z[0]>z[1]).mean()
            print('validated',step,rate,flush=True)
            if step==2048:
                assert rate>=.60
    if verify:
        log=np.load(out/'training.npy')
    else:
        log=torch.stack(log).cpu().numpy()
        np.save(out/'training.npy',log)
    assert log.shape==(4096,2) and np.isfinite(log).all()
    return model.eval(),np.stack(checks)
