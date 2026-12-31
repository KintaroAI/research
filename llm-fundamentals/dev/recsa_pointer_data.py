"""F544. Build fit-only dense competitors and consume previously selected open pairs."""
import numpy as np
import torch
from subword_common import stream
from recsa_mentions import separators
from timefold_index import combine,unit
from offset_model import fresh
from recsa_canopy_data import encode
from recsa_utility_data import transfer
from lexbank_panel import material

eq=np.testing.assert_array_equal
N=32768
V=4096


def windows(files):
    with np.load(files[478]/'sources.npz') as f:
        x=f['active']
        seen=set(map(bytes,np.vstack([x[:,:128],f['fill']])))
        queries=set(map(bytes,x[:,224:320]))
        used=set(map(bytes,x[:,320:]))
    with np.load(files[441]/'pairs.npz') as f:
        lex={k:f[k] for k in ('start','end','both')}
    seq=stream(files[257],'train')
    rng=np.random.default_rng(5441)
    ids=[]
    for lo,hi,count in [(0,300000000,N),(300000000,len(seq),V)]:
        n=0
        for a in range(lo,hi,10000000):
            borders=separators(seq[a:min(a+10000000,hi)],lex)+a
            d=np.diff(borders)
            ok=d>=356
            draws=borders[:-1][ok]+rng.integers(2,d[ok]-353)
            for p in draws:
                first=bytes(seq[p:p+128])
                q=bytes(seq[p+224:p+320])
                if first in seen or q in queries or bytes(seq[p+320:p+352]) in used:
                    continue
                ids.append(p)
                seen.add(first)
                queries.add(q)
                n+=1
                if n==count:
                    break
            if n==count:
                break
        assert n==count,(lo,n)
    idx=np.array(ids)
    return idx,seq[idx[:,None]+np.arange(352)]


def rotate(n):
    assert n%2==0
    return np.roll(np.arange(n),n//2)


def reprice(q,k,idx):
    return np.einsum('ij,ikj->ik',unit(q),unit(k[idx]))


@torch.no_grad()
def competing(k,q):
    """Compute exact top three in blocks. The second view removes only its own row."""
    a,b=[torch.as_tensor(unit(v),device='cuda',dtype=torch.float32) for v in (k,q)]
    bids=[]
    for x in b.split(256):
        z=x@a.T
        picked=[]
        for _ in range(3):
            j=z.argmax(1,keepdim=True)
            picked.append(j)
            z.scatter_(1,j,-torch.inf)
        bids.append(torch.cat(picked,1))
    best=torch.cat(bids).cpu().numpy()
    omit=np.arange(len(k))[:,None]==best
    ix=np.argsort(omit,axis=1,kind='stable')
    second=np.take_along_axis(best,ix[:,:2],axis=1)
    assert not (second==np.arange(len(k))[:,None]).any()
    return np.stack([best[:,:2],second])


def fit_records(files):
    pos,seq=windows(files)
    state=torch.load(files[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    model=fresh(state)
    model.load_state_dict(state)
    model.cuda().eval().requires_grad_(False)
    k=combine(encode(model,seq[:,:64]),encode(model,seq[:,64:128]))
    q=encode(model,seq[:,224:320])
    results=dict(offsets=pos,key=k,v=q)
    parts={}
    for tag,rows in [('Train',slice(0,N)),('Val',slice(N,N+V))]:
        keys,questions=k[rows],q[rows]
        n=len(keys)
        ids=results[tag+'_ids']=competing(keys,questions)
        cosine=results[tag+'_cos']=np.vstack([reprice(questions,keys,i) for i in ids])
        parts[tag]=dict(records=seq[rows,:128][ids.reshape(-1,2)],cos=cosine,
                        text=seq[rows,224:],index=np.tile(np.arange(n),2))
        hit=np.any(ids[0]==np.arange(n)[:,None],1).mean()
        print(tag,'true among two',hit,flush=True)
        if tag=='Val':
            assert hit>=.30
    return results,parts


def deployment(files):
    """Question IDs and source presence stay in metadata. The model consumes text and cosines."""
    panel=files[478]
    with np.load(panel/'sources.npz') as f:
        source=dict(f)
    with np.load(files[538]/'outputs.npz') as f:
        fold=[f[str(i)+'_Fold_top'][:,:2] for i in [0,1]]
    banks=list(transfer(panel))
    data={}
    a={k:np.concatenate([pool[k] for pool in banks]) for k in banks[0]}
    meta={k:a[k] for k in ['ask','present','suffix','located','shard']}
    with np.load(files[524]/'478-reads.npz') as f:
        eq(f['read'][:,0],a['suffix'])
        eq(f['Recent'],0.)
        meta['utility']=a['suffix']-f['Utility']
    assert (a['suffix']-a['located']).mean()>=.02
    texts=np.column_stack([a['query'],a['target']])
    for label in ['Rare','Fold']:
        rows=[]
        for i,bank in enumerate(banks):
            with np.load(panel/f'b{i}-keys.npz') as f:
                k,v=f['key'],f['v']
            with np.load(panel/f'b{i}-RareKeys.npz') as f:
                ids=f['final'] if label=='Rare' else fold[i]
            records=material(source,i)
            wrong=ids[rotate(len(v))]
            rows.append(dict(records=records[ids],cos=reprice(v,k,ids),wrong=records[wrong],
                             broken=reprice(v,k,wrong),indices=ids))
        mix={name:np.concatenate([g[name] for g in rows]) for name in rows[0]}
        if label=='Rare':
            eq(mix['records'],a['records'])
            np.testing.assert_allclose(mix['cos'],a['cosine'],rtol=0,atol=1e-12)
        data[label]=dict(mix,text=texts,index=np.arange(len(texts)))
    return meta,data
