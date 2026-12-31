"""F547. Reuse only exact (query, record) views. Forecast from both candidates."""
import numpy as np
import torch

from recsa_utility_data import reader,cost,transfer
from recsa_utility_model import start,predict,features,issued
from timefold_index import unit
from lexbank_panel import material
from recsa_unitkey_search import KINDS

eq=np.testing.assert_array_equal


def load_policy(path):
    net=start()
    net.load_state_dict(torch.load(path/'Utility.pt',map_location='cpu',weights_only=True))
    with np.load(path/'training.npz') as f:
        return net.eval().requires_grad_(False),f['mean'],f['scale']


def use(policy,x):
    net,mean,scale=policy
    fm=features(x['price'],x['reference'],x['cos'])
    x['prior']=predict(net,torch.tensor(np.clip((fm-mean)/scale,-8,8)))
    x['cost']=issued(x['prior'],x['views'])


def read(lm,past,prompt,truth):
    n=len(past)
    ids=np.arange((n+31)//32*32)%n
    context=np.column_stack((past[:,-64:],prompt))
    obs=np.column_stack([cost(lm,context[ids,:i],context[ids,i:i+32]) for i in (64,96,128)])
    prediction=cost(lm,np.column_stack((past,prompt))[ids],truth[ids])
    return obs[:n],prediction[:n]


def controls(files,seq):
    policy=load_policy(files[524])
    lm=reader(files[258])
    f=np.load(files[524]/'478-reads.npz')
    prior=np.load(files[524]/'478-prior.npz')
    for b,h in enumerate(transfer(files[478])):
        q=h['query']
        target=h['target']
        eq(q,seq['active'][h['ask'],224:320])
        eq(cost(lm,q,target),h['suffix'])
        sl=slice(3072*b,3072*b+64)
        q=q[:64]
        target=target[:64]
        rec=h['records'][:64]
        prompt=[read(lm,rec[:,k],q,target) for k in (0,1)]
        price,future=map(lambda x:np.stack(x,1),zip(*prompt))
        eq(price,h['observed'][:64])
        ref=np.hstack([cost(lm,q[:,:i],q[:,i:i+32]) for i in (32,64)])
        eq(ref,h['reference'][:64])
        views=np.concatenate((h['suffix'][:64,None],future),axis=1)
        eq(f['read'][sl],views)
        info=dict(price=price,reference=ref,cos=h['cosine'][:64],views=views)
        use(policy,info)
        np.testing.assert_allclose(info['prior'],prior['Utility'][sl],rtol=0,atol=1e-12)
        np.testing.assert_allclose(info['cost'],views[:,0]-f['Utility'][sl],atol=1e-12)
        changed=target.copy()
        changed[:,1:]=(changed[:,1:]+347)%10000
        obs,alt=read(lm,rec[:,0],q,changed)
        eq(obs,price[:,0])
        eq(alt[:,0],future[:,0,0])
        assert (alt[:,1:]!=future[:,0,1:]).any()
        test=views.copy()
        test[:,:,1:]+=1.
        eq(issued(info['prior'],test)[:,0],info['cost'][:,0])


def deploy(files,source,banks,raw):
    policy=load_policy(files[524])
    lm=reader(files[258])
    rare=np.load(files[524]/'478-reads.npz')
    for b,((z,y,ids),r,h) in enumerate(zip(banks,raw,transfer(files[478]),strict=True)):
        eq(h['ask'],ids)
        index=np.hstack([r[k][:,:2] for k in KINDS])
        q=h['query']
        y=h['target']
        txt=material(source,b)
        encoded=np.arange(len(ids))[:,None]*49152+index
        unique,lookup=np.unique(encoded,return_inverse=True)
        row,j=np.divmod(unique,49152)
        obs,forecast=read(lm,txt[j],q[row],y[row])
        r.update(recent=h['suffix'],reference=h['reference'],located=h['located'],
                 reference_gain=rare['Utility'][b*3072:(b+1)*3072],
                 unique=np.array([len(unique)],int))
        for i,k in enumerate(KINDS):
            selected=lookup.reshape(index.shape)[:,2*i:2*i+2]
            visits=index[:,2*i:2*i+2]
            cosine=np.einsum('ij,ikj->ik',unit(z['v']),unit(z['key'][visits]))
            result=dict(price=obs[selected],reference=h['reference'],cos=cosine,
                        views=np.concatenate((h['suffix'][:,None],forecast[selected]),axis=1))
            check=visits==r['truth'][:,None]
            hit,which=np.where(check)
            eq(result['views'][hit,1+which],h['located'][hit])
            use(policy,result)
            r.update({k+'_'+name:x for name,x in result.items() if name!='reference'})
        print('Verified matches for shared views',b,len(unique),flush=True)
