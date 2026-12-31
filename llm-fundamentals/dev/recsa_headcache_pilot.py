"""F568. Direct selection from uncompressed reader states, one question per history."""
import numpy as np
import torch
import recsa_bands as age
import recsa_contpilot as old
import recsa_gridread as grid
import recsa_protect as guard
import recsa_headcache_read as read
from recsa_contstory import N,Q,COUNT,GROUPS,EQ
from recsa_transferage import intervention


def direct(k,v,q,rot,pos,at,name,l):
    b = len(k)
    device = k.device
    times = old.gpu(pos)
    row = torch.arange(b,device=device)
    source,virtual,slot = old.gpu(intervention(pos,at,'Scan')).unbind(1)
    _,index,clock,_,prior,mask = age.plan(N,device,4)
    original = age.rotate(k,*rot)
    means = age.rotate(age.roll(original,index[-1:]),*clock[:,-1:]).squeeze(2)
    averaged = age.roll(v,index[-1:]).squeeze(2)
    selected = []
    for i,t in enumerate(at):
        x = int(t)//32*32
        parent_size = age.layout(N,4)[-1,int(slot[i]),1]
        if parent_size<32:
            where = (source[i]+torch.arange(8,device=device)).expand(4,-1)
        else:
            if name in ('Spread','Layer'):
                code = [(1+l+(h if name=='Spread' else 0))%4 for h in range(4)]
                offset = old.gpu(code)[:,None]
            else:
                norms = v[i,:,x:x+32].double().square().sum(-1).reshape(4,8,4)
                offset = norms.argmax(-1)
                if name=='Shift':
                    offset = offset[:,[1,0,3,2,5,4,7,6]]
                else:
                    assert name=='Value'
            where = torch.arange(x,x+32,4,device=device)+offset
        selected.append(where)
    cols = torch.stack(selected)
    destinations = virtual[:,None,None]+cols-source[:,None,None]
    indices = row[:,None,None],torch.arange(4,device=device)[None,:,None],cols
    extra = age.rotate(k[indices],*rot[:,destinations])
    key = torch.cat((original[:,:,-640:],means,extra),2)
    value = torch.cat((v[:,:,-640:],averaged,v[indices]),2)
    weight = prior[-1].expand(b,-1).clone()
    weight[row,slot] = -torch.inf
    bias = torch.cat((mask[-1,times%128],weight,weight.new_zeros(b,8)),-1)
    query = age.rotate(q[row,:,times],*rot[:,times,None,:])
    logits = (query[:,:,None]*key).sum(-1)/8+bias[:,None]
    return (logits.softmax(-1).unsqueeze(-1)*value).sum(-2)


def literal(reader,x,pos,at,name):
    rows = []
    for i in range(0,len(at),4):
        s = slice(i,i+4)
        y = old.gpu(x[s,:N])
        rot = age.rotations(N,y.device)
        state = reader.table(y)
        idx = torch.arange(len(y),device=y.device)
        t = old.gpu(pos[s])
        for l,layer in enumerate(reader.layers):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                q,k,v = age.qkv(layer,state)
            original = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
            original[idx,:,t] = direct(k,v.float(),q,rot,pos[s],at[s],name,l)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state = age.update(layer,state,original.to(v.dtype))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rows.append(old.cpu(reader.read(reader.norm(state)[idx,t])))
    return np.concatenate(rows)


def verify_floor(z):
    scored,projected = grid.forecast(z)
    a = guard.probability(old.cpu(z[0,0]))
    for j in range(4):
        r = guard.probability(old.cpu(z[0,1+j]))
        c = guard.factors(a,r,[.05])[.05]['Floor']
        p = guard.apply(a,r,'Floor',.05,c)
        np.testing.assert_allclose(projected[0,j].cpu().numpy(),p,rtol=0,atol=guard.TOL)
        EQ(scored['top'][0,5+j].cpu().numpy(),p.argmax(1))


@torch.no_grad()
def qualify(reader,panel,lex,baseline):
    oracle,fields = old.oracle(reader,panel,lex)
    drift = {}
    for group in GROUPS:
        x = panel[group][:4]
        at = baseline[group+'_at'][:,2].astype('i8')
        z,value,example = read.forecasts(reader,old.gpu(x[:,:N]),old.gpu(at),check=True,sample=True)
        fields[group+'_offsets'] = value.cpu().numpy()
        fields[group+'_example'] = example.view(torch.uint16).cpu().numpy()
        limits = (0,31,63,96)
        later = x.copy()
        for i,j in enumerate(limits):
            later[i,Q[j]+1:] = (later[i,Q[j]+1:]+5829)%10000
        altered,after,_ = read.forecasts(reader,old.gpu(later[:,:N]),old.gpu(at))
        assert torch.equal(value,after)
        for i,j in enumerate(limits):
            assert torch.equal(z[i,:,:j+1],altered[i,:,:j+1])
        verify_floor(z)
        fields[group+'_scores'] = z[0].view(torch.uint16).cpu().numpy()
        rows = drift[group] = {}
        history = np.repeat(x[:1],COUNT,axis=0)
        y = x[0,Q+1]
        for j,arm in enumerate(('Age4',*read.ARMS)):
            ref = (old.literal(reader,history,Q,old.address(Q,None)) if j==0
                   else literal(reader,history,Q,at[0],arm))
            rows[arm] = old.compare(old.cpu(z[0,j]),ref,y)
        print(group,'literal checks',rows,flush=True)
    return oracle,drift,fields
