"""F564. Price consecutive blocks, including prompts whose queries cross a return."""
import numpy as np
import torch
from recsa_protected_index import search
from recsa_locator import embed
from recsa_reconnect_read import logits,evaluate
from recsa_phase_data import windows,visible,prompt,methods,times
from subword_common import fingerprint


def retrieve(locator,x,end,check):
    sample=[]
    records=[]
    for i in range(0,len(x),32):
        k,q=windows(x[i:i+32],end[i:i+32])
        key=embed(locator,k.reshape(-1,48),0)[0].cpu().numpy().reshape(len(k),1024,-1)
        def encode(a):
            return embed(locator,a.reshape(-1,32),1)[0].cpu().numpy().reshape(len(k),4,-1)
        questions=np.concatenate([encode(a) for a in np.split(q,4,axis=1)],1)
        for j,(bank,query) in enumerate(zip(key,questions,strict=True)):
            hits,cost=search(bank,query,check and j==0)
            records.append((hits[:,0],cost,fingerprint(bank),fingerprint(query)))
        if i%256==0:
            sample.append((key[0],questions[0]))
        if (i+32)%512==0:
            print('Indexed',i+32,flush=True)
    key,query=map(np.stack,zip(*sample))
    at,work,kh,qh=map(np.stack,zip(*records))
    return dict(key=key,query=query,address=at,work=work,key_hash=kh,query_hash=qh)


def read(lm,locator,x,end,check=False):
    r=retrieve(locator,x,end,check)
    r['target']=x[np.arange(len(x))[:,None],times(end)[:,0,None]+np.arange(512)]
    for n in (96,512):
        seen=visible(x,end,n)
        buf=[]
        for batch in torch.as_tensor(seen,device='cuda',dtype=torch.long).split(32):
            z=logits(lm,batch)
            values=z.gather(2,batch[:,-32:,None])[:,:,0].double()
            buf.append(torch.stack([values,z.double().logsumexp(2)],2))
        mat=torch.cat(buf).cpu().numpy()
        k=f'V{n}'
        r[k+'_target']=mat[:,:,0].astype('f2')
        r[k+'_norm']=mat[:,:,1]
        r[k+'_hash']=np.array(fingerprint(seen))
        r[k]=(mat[:,:,1]-mat[:,:,0])/np.log(2.)
    for n in (32,96,512,0):
        name=f'Local{n}' if n else 'Tree'
        inputs=prompt(x,end,n) if n else prompt(x,end,32,r['address'])
        evaluate(lm,inputs,r,name)
        if len(x)>32:
            print(name,float(r[name].mean()),flush=True)
    r.update(methods(r))
    return r
