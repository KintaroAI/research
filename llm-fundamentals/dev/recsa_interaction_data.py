"""F545. Slate construction and exact, bounded word interactions."""
import numpy as np
import torch

from subword_common import stream,digest,load
from timefold_index import unit,combine
from recsa_canopy_data import encode
from offset_model import fresh
from beam_index import dot
from lexbank_panel import material
from lexbank_index import decide

eq=np.testing.assert_array_equal
SHIFT=100_000_001


def pairs(x):
    return x[:,:-1]*10000+x[:,1:]


def table(x,prior,letters):
    flag=letters[x]
    weight=prior[x]
    yield x,flag,weight
    yield pairs(x),flag[:,:-1]|flag[:,1:],(weight[:,:-1]+weight[:,1:])/2


def interactions(q,record,prior,letters):
    """One sorted row per comparison, with disjoint ranges across rows."""
    keys=record.long()
    offset=torch.arange(len(q),device=q.device)[:,None]*SHIFT
    out=[]
    for (x,f,w),y in zip(table(q.long(),prior,letters),(keys,pairs(keys)),strict=True):
        values,idx=x.sort(dim=1)
        w=w.gather(1,idx)
        f=f.gather(1,idx)
        bank=(y+offset).sort(dim=1).values.flatten()
        k=values+offset
        n=torch.searchsorted(bank,k,right=True)-torch.searchsorted(bank,k)
        before=torch.nn.functional.pad(values[:,1:]==values[:,:-1],(1,0))
        after=torch.nn.functional.pad(values[:,1:]==values[:,:-1],(0,1))
        good=(n>0)&f
        u=w*good
        unique=good&~before
        out.extend((good.sum(1),u.sum(1),u.square().sum(1),u.amax(1),
                    (u*(n>1)).sum(1),(u*(before|after)).sum(1),unique.sum(1),
                    (unique*w.square()).sum(1)))
    return torch.stack(out,1).float()


@torch.no_grad()
def features(records,query,keys,questions,prior,letters,ids,wrong=False):
    ids=torch.as_tensor(ids,dtype=torch.long,device='cuda')
    tx,txt=[torch.as_tensor(a,device='cuda',dtype=torch.long) for a in (records,query)]
    k,a,b,v=[torch.as_tensor(unit(x),device='cuda',dtype=torch.float32) for x in (*keys,questions)]
    result=[]
    row=torch.arange(len(ids),device='cuda')
    for g in row.split(256):
        index=ids[g].ravel()
        ask=g.repeat_interleave(16)
        first,second=a[index],b[index]
        vec=v[ask]
        scores=torch.stack([(vec*k[index]).sum(1),(vec*first).sum(1),(vec*second).sum(1),
                            (first*second).sum(1)],dim=1)
        if wrong:
            ask=(ask+len(ids)//2)%len(ids)
        matched=interactions(txt[ask],tx[index],prior,letters)
        result.append(torch.cat((scores,matched),1).view(-1,16,20))
    return torch.cat(result).cpu().numpy()


def hard(keys,v,generator):
    k,q=[torch.as_tensor(x,device='cuda',dtype=torch.float32) for x in (keys,unit(v))]
    blocks=[]
    for ids in torch.arange(len(k),device='cuda').split(256):
        z=q[ids]@k.T
        z.scatter_(1,ids[:,None],-torch.inf)
        other=z.topk(15,1).indices
        blocks.append(torch.cat((ids[:,None],other),1))
    slate=torch.cat(blocks).cpu().numpy()
    generator.permuted(slate,axis=1,out=slate)
    assert (np.diff(np.sort(slate,1),axis=1)>0).all()
    return slate.astype('i4')


def encoder(files):
    params=torch.load(files[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    net=fresh(params)
    net.load_state_dict(params)
    return net.eval().cuda().requires_grad_(False)


def check_split(fit,records,active):
    for x,old in [(fit[:,:128],records),(fit[:,224:],active[:,224:320])]:
        known=set(map(bytes,x))
        assert len(known)==55296 and known.isdisjoint(map(bytes,old))


def training(files,net,source):
    f=np.load(files[540]/'fit.npz')
    x=stream(files[257],'train')[f['offsets'][:,None]+np.arange(320)]
    check_split(x,np.vstack([source['fill'],source['active'][:,:128]]),source['active'])
    k,v=f['keys'],f['v']
    a,b=encode(net,x[:,:64]),encode(net,x[:,64:128])
    eq(k,combine(b,a))
    eq(v,encode(net,x[:,224:]))
    results={}
    gen=np.random.default_rng(5451)
    for name,s in [('Train',slice(0,49152)),('Val',slice(49152,None))]:
        ids=hard(k[s],v[s],gen)
        y=(ids==np.arange(len(ids))[:,None])
        assert (y.sum(1)==1).all()
        results[name+'_ids']=ids
        results[name+'_y']=y.argmax(1).astype('i4')
        results[name+'_x']=features(x[s,:128],x[s,224:],(k[s],a[s],b[s]),v[s],net.prior,net.letters,ids)
        print(name,len(ids),'matched competitors ready',flush=True)
    return results


def archive(files,bank,item):
    prefix=f'b{bank}-'+item
    file=files[478]/(prefix+'.npz')
    assert digest(file)==load(files[478]/'verified.json')['raw'][prefix]
    return np.load(file)


def deployment(files,net,source,banks):
    f=np.load(files[540]/'outputs.npz')
    out={}
    for b,(z,truth,q) in enumerate(banks):
        k,v=z['key'],z['v']
        visits=f[str(b)+'_MeanNormal_leaves']
        assert visits.shape==(3072,192)
        scores=dot(unit(v),k,visits)
        order=np.lexsort((visits,-scores),axis=1)
        fold=np.take_along_axis(visits,order[:,:16],axis=1)
        eq(fold[:,:8],f[str(b)+'_MeanNormal_top'])
        rare=archive(files,b,'search')['pool'][:,:16]
        old=decide('RareKeys',source['active'][q,224:320],None,None,rare,k,v)
        eq(old,archive(files,b,'RareKeys')['final'])
        txt=material(source,b)
        y=source['active'][q,224:320]
        for label,ids in [('Fold',fold),('Rare',rare)]:
            assert ids.min()>=0 and ids.max()<49152
            assert np.all(np.diff(np.sort(ids,1),axis=1)>0)
            prefix=label+'_'+str(b)+'_'
            base=fold if label=='Fold' else np.concatenate((old,
                    rare[(rare!=old[:,0,None])&(rare!=old[:,1,None])].reshape(-1,14)),1)
            eq(np.sort(base,1),np.sort(ids,1))
            x,w=[features(txt,y,(k,z['earlier'],z['anchor']),v,net.prior,net.letters,ids,i)
                 for i in (False,True)]
            eq(x[:,:,:4],w[:,:,:4])
            for name,t in dict(x=x,wrong=w,ids=ids,Reference=base,truth=truth,ask=q).items():
                out[prefix+name]=t
    return out
