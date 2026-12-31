"""F577. Check both prior devices, forecast timing, cache choices and normalization."""
import torch
import numpy as np
import recsa_contpilot as one
import recsa_spanpilot as full
import recsa_headcache_pilot as compact
import recsa_gridpilot as grid
import recsa_damped_read as read
import recsa_damped_search as search
import recsa_damped_score as score
from recsa_contstory import EQ,GROUPS,N,Q,COUNT


@torch.no_grad()
def qualify(reader,locator,panel,lex,refs):
    benefit,fields = one.oracle(reader,panel,lex)
    detail = {}
    for group in GROUPS:
        x = panel[group][:32]
        later = x.copy()
        limits = (0,31,63,96)
        for i,j in enumerate(limits):
            later[i,Q[j]+1:] = (later[i,Q[j]+1:]+465)%10000
        with torch.cuda.device(1):
            address,_,_ = search.batch(locator,x,True)
            changed,_,_ = search.batch(locator,later)
            known,_,_ = search.batch(locator,panel[group][128:160])
            search.reference(refs[group],known,slice(0,32))
        EQ(address['key_hash'],changed['key_hash'])
        at = address['at'][:4].astype('i8')
        z,codes,values = read.forecasts(reader,one.gpu(x[:4,:N]),one.gpu(at),check=True,sample=True)
        alt,selector,_ = read.forecasts(reader,one.gpu(later[:4,:N]),one.gpu(changed['at'][:4]))
        for i,j in enumerate(limits):
            # Future choices can change after a changed suffix. Only past
            # offsets and scores must agree for the corresponding prefix.
            assert torch.equal(codes[i,:,:,:j+1],selector[i,:,:,:j+1])
            EQ(at[i,:j+1],changed['at'][i,:j+1])
            assert torch.equal(z[i,:,:j+1],alt[i,:,:j+1])
        info,floor,mix = score.distributions(z)
        grid.verify_floor(z,info,floor)
        base = torch.softmax(z[:,:1].double(),-1)
        torch.testing.assert_close((base+2*floor)/3,mix,atol=2.e-11,rtol=0.)
        fields[group+'_address'] = at
        fields[group+'_sample'] = values.view(torch.uint16).cpu().numpy()
        fields[group+'_scores'] = z[0].view(torch.uint16).cpu().numpy()
        rows = detail[group] = {}
        history = np.repeat(x[:1],COUNT,axis=0)
        for j,name in enumerate(('Age4',*read.ARMS)):
            if name=='Age4':
                ref = one.literal(reader,history,Q,one.address(Q,None))
            elif name=='Full':
                ref = full.literal(reader,history,Q,at[0],name)
            else:
                ref = compact.literal(reader,history,Q,at[0],name)
            rows[name] = one.compare(one.cpu(z[0,j]),ref,history[0,Q+1])
        print(group,'literal checks',rows,flush=True)
    return benefit,detail,fields
