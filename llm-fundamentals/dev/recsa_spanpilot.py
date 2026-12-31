"""F559. Single-question reference and positive controls independent of the batched reads."""
import math
import numpy as np
import torch
import recsa_bands as age
import recsa_contpilot as old
import recsa_gridpilot as grid
import recsa_spanread as read
from recsa_contstory import N,Q,COUNT,GROUPS,EQ
from recsa_transferage import intervention
from recsa_deliver import attend


def one(k,v,q,rot,pos,at,name):
    """Explicit per-row slice inside the current parent, before replacing the state."""
    a = intervention(pos,at,'Scan')
    qpos = old.gpu(pos)
    device = q.device
    result,_ = attend(q,k,v,rot,qpos,old.gpu(a))
    _,index,clock,_,prior,mask = age.plan(N,device,4)
    original = age.rotate(k,*rot)
    means = age.rotate(age.roll(original,index[-1:]),*clock[:,-1:]).squeeze(2)
    averaged = age.roll(v,index[-1:]).squeeze(2)
    for i,(src,dst,parent) in enumerate(a):
        start,width,_ = age.layout(N,4)[-1,parent]
        if width<32:
            continue
        left = src-src%32
        assert start<=left and left+32<=start+width
        times = slice(dst+left-src,dst+left-src+32)
        keys = age.rotate(k[i,:,left:left+32],*rot[:,times])
        values = v[i,:,left:left+32]
        if name=='Mean':
            keys,values = [torch.stack([x[:,j:j+4].mean(1) for j in range(0,32,4)],1)
                            for x in (keys,values)]
        elif name=='Stride':
            keys,values = keys[:,1::4],values[:,1::4]
        else:
            assert name=='Full'
        allkeys = torch.cat((original[i,:,-640:],means[i],keys),1)
        allvalues = torch.cat((v[i,:,-640:],averaged[i],values),1)
        bias = prior[-1].clone()
        bias[parent] = -torch.inf
        mass = bias.new_full((keys.size(1),),math.log(8/keys.size(1)))
        weights = torch.cat((mask[-1,pos[i]%128],bias,mass))
        query = age.rotate(q[i,:,pos[i]],*rot[:,pos[i]])
        logits = (query[:,None]*allkeys).sum(2)/8 + weights
        result[i] = (logits.softmax(1)[:,:,None]*allvalues).sum(1)
    return result


def literal(reader,x,pos,at,name):
    rows = []
    for i in range(0,len(at),4):
        s = slice(i,i+4)
        y = old.gpu(x[s,:N])
        rot = age.rotations(N,y.device)
        state = reader.table(y)
        idx = torch.arange(len(y),device=y.device)
        t = old.gpu(pos[s])
        for layer in reader.layers:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                q,k,v = age.qkv(layer,state)
            original = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
            original[idx,:,t] = one(k,v.float(),q,rot,pos[s],at[s],name)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state = age.update(layer,state,original.to(v.dtype))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rows.append(old.cpu(reader.read(reader.norm(state)[idx,t])))
    return np.concatenate(rows)


@torch.no_grad()
def qualify(reader,panel,lex,baseline):
    oracle,fields = old.oracle(reader,panel,lex)
    drift = {}
    for group in GROUPS:
        x = panel[group][:4]
        at = baseline[group+'_at'][:,2].astype('i8')
        z = read.forecasts(reader,old.gpu(x[:,:N]),old.gpu(at))
        # A small parent keeps the earlier eight-slot intervention. Check
        # agreement with F552 before using that fallback throughout the panel.
        original = grid.read.forecasts(reader,old.gpu(x[:,:N]),old.gpu(baseline[group+'_at']))
        assert torch.equal(original[:,0],z[:,0])
        short = old.gpu(at)>=15360
        for j in range(1,4):
            assert torch.equal(z[:,j][short],original[:,3][short])
        limits = (0,31,63,96)
        later = x.copy()
        for i,j in enumerate(limits):
            later[i,Q[j]+1:] = (later[i,Q[j]+1:]+2389)%10000
        altered = read.forecasts(reader,old.gpu(later[:,:N]),old.gpu(at))
        for i,j in enumerate(limits):
            assert torch.equal(z[i,:,:j+1],altered[i,:,:j+1])
        scores,projected = grid.read.forecast(z)
        grid.verify_floor(z,scores,projected)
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
