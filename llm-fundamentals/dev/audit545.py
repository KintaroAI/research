"""F545. Reconstruct held-out interactions, hypotheses, costs and paired changes on CPU."""
from pathlib import Path
import sys
import numpy as np
import torch
from audit257 import digest,load

eq=np.testing.assert_array_equal


def terms(q,r,prior,letters):
    number=np.arange(len(q))[:,None]*10**9
    left=letters[q]
    value=prior[q]
    out=[]
    for n in (1,2):
        if n==1:
            a,b,keep,w=q,r,left,value
        else:
            a=10000*q[:,:-1]+q[:,1:]
            b=10000*r[:,:-1]+r[:,1:]
            keep=left[:,:-1]|left[:,1:]
            w=(value[:,:-1]+value[:,1:])/2
        a=a+number
        keys=np.sort((b+number).ravel())
        sorted_q=np.sort(a.ravel())
        count=np.searchsorted(keys,a,'right')-np.searchsorted(keys,a)
        repeat=np.searchsorted(sorted_q,a,'right')-np.searchsorted(sorted_q,a)
        m=keep&(count>0)
        u=m*w
        out.extend((m.sum(1),u.sum(1),(u*u).sum(1),u.max(1),
                    (u*(count>1)).sum(1),(u*(repeat>1)).sum(1),
                    (m/repeat).sum(1),(u*u/repeat).sum(1)))
    return np.stack(out,1)


def unit(x):
    y=x.astype(float)
    return y/np.linalg.norm(y,axis=-1,keepdims=True)


def features(x,words,query,ids,emb,prior,letters,bad=False):
    k,a,b,v=map(unit,emb)
    for s in range(0,len(ids),96):
        g=np.arange(s,min(s+96,len(ids)))
        h=(g+len(ids)//2)%len(ids) if bad else g
        match=terms(np.repeat(query[h].astype('i8'),16,axis=0),
                    words[ids[g].ravel()].astype('i8'),prior,letters)
        np.testing.assert_allclose(x[g,:,4:].reshape(-1,16),match,atol=2e-5,rtol=1e-6)
        z=ids[g]
        sim=np.stack([np.sum(v[g,None]*mat[z],2) for mat in (k,a,b)]
                    +[(a[z]*b[z]).sum(2)],2)
        np.testing.assert_allclose(x[g,:,:4],sim,atol=5e-7,rtol=1e-6)


def logits(x,params):
    a=x@params['0.weight'].T+params['0.bias']
    h=torch.nn.functional.gelu(torch.from_numpy(a)).numpy()
    return (h@params['2.weight'].T+params['2.bias'])[:,:,0]


def verify_metrics(results,by_id,base):
    rng=np.random.default_rng(5454)
    draw=rng.integers(0,1536,(5000,3072),dtype='i4')+np.repeat([0,1536],1536)
    for label,arms in by_id.items():
        r=results[label]
        def hit(name,n):
            return arms[name][:,:n].any(1)
        for name,values in r['totals'].items():
            assert values==[int(hit(name,d).sum()) for d in (1,2,8,16)]
        ok=bound=True
        for j,(name,width) in enumerate((('Reference',1),('Reference',2),('Signal',1),
                                           ('Overlap',1),('Exchange',1))):
            delta=hit('Combine',width).astype(int)-hit(name,width).astype(int)
            diff=delta.sum()
            lb,ub=np.percentile(delta[draw].sum(1),[2.5,97.5])
            np.testing.assert_allclose([diff,lb,ub,(delta>0).sum(),(delta<0).sum()],r['gains'][j])
            if label=='Fold' or j==1:
                ok &= diff>=(45 if label=='Rare' else 90 if j<=1 else 30)
                bound &= lb>0
        assert r['decision']==('negative' if not ok else 'success' if bound else 'inconclusive')
    assert base==results['Fold']['decision']


def main(out,root):
    torch.set_num_threads(1)
    r=load(out/'verified.json')
    assert r==load(out/'scores.json')
    for tag,p in [('setup','setup.json'),('fit','fit.npz'),('raw','outputs.npz')]:
        assert r[tag]==digest(out/p)
    panel=root/'exp_00478/001_lexbank'
    source=np.load(panel/'sources.npz')
    original=np.load(root/'exp_00540/001_canopy/outputs.npz')
    weights=torch.load(root/'exp_00370/001_offset/Random-4096.pt',map_location='cpu',weights_only=True)
    prior=weights['prior'].numpy().astype(float)
    letters=weights['letters'].numpy()
    data=dict(np.load(out/'fit.npz'))
    for s,n in [('Train',49152),('Val',6144)]:
        ids=data[s+'_ids']
        eq(ids[np.arange(n),data[s+'_y']],np.arange(n))
        assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    eq(np.sort(data['batch'].reshape(16,-1),axis=1),np.tile(np.arange(49152),(16,1)))
    mean=data['Train_x'].astype(float).mean((0,1))
    sd=data['Train_x'].astype(float).std((0,1))
    eq(mean,data['mean'])
    eq(sd,data['sd'])
    learned={}
    parts=dict(Combine=slice(None),Signal=slice(4),Words=slice(4,None))
    for name,section in parts.items():
        info=r['training'][name]
        assert digest(out/f'{name}.npy')==info['trace']
        for j,hashval in info['hashes'].items():
            assert digest(out/f'{name}-{j}.pt')==hashval
        assert info['best']==[192,768,1536,3072][np.argmin(info['val'][1:])]
        state=torch.load(out/f"{name}-{info['best']}.pt",map_location='cpu',weights_only=True)
        learned[name]={k:v.numpy().astype(float) for k,v in state.items()}
    records=np.vstack((source['active'][:,:128],source['fill']))
    raw=dict(np.load(out/'outputs.npz'))
    result={}
    for label in ('Fold','Rare'):
        names=['Reference','Cosine','Overlap','Combine','Signal','Words','Exchange']
        result[label]={k:np.zeros((3072,16),bool) for k in names}
        seen=np.zeros(3072,int)
        for b in (0,1):
            p=f'{label}_{b}_'
            asks=source['ask'][b]
            bank=source['bank'][b]
            words=records[bank]
            queries=source['active'][asks,224:320]
            z=np.load(panel/f'b{b}-keys.npz')
            ids=raw[p+'ids']
            if label=='Fold':
                a=original[str(b)+'_MeanNormal_leaves']
                assert a.shape[1]==192
                eq(raw[p+'Reference'][:,:8],original[str(b)+'_MeanNormal_top'])
                q=unit(z['v'])
                k=z['key'].astype(float)
                for g in np.arange(3072).reshape(-1,64):
                    val=(q[g,None]*k[a[g]]).sum(2)
                    eq(ids[g],np.take_along_axis(a[g],np.lexsort((a[g],-val),axis=1)[:,:16],axis=1))
            else:
                eq(ids,np.load(panel/f'b{b}-search.npz')['pool'][:,:16])
                eq(raw[p+'Reference'][:,:2],np.load(panel/f'b{b}-RareKeys.npz')['final'])
            emb=[z[k] for k in ('key','earlier','anchor','v')]
            for damage in (False,True):
                features(raw[p+('wrong' if damage else 'x')],words,queries,ids,emb,prior,letters,damage)
            available=np.isin(asks,bank)
            seen[asks[available]]+=1
            for name in names:
                addresses=raw[p+name]
                eq(np.sort(ids,axis=1),np.sort(addresses,axis=1))
                if name!='Reference':
                    x=raw[p+('wrong' if name=='Exchange' else 'x')]
                    if name=='Cosine':
                        score=x[:,:,0]
                    elif name=='Overlap':
                        score=x[:,:,11]+x[:,:,19]
                    else:
                        arm='Combine' if name=='Exchange' else name
                        score=logits(((x-mean)/sd)[:,:,parts[arm]],learned[arm])
                    np.testing.assert_allclose(score,raw[p+name+'_logit'],atol=1e-11)
                    eq(addresses,np.take_along_axis(ids,np.argsort(-score,kind='stable'),1))
                good=bank[addresses]==asks[:,None]
                result[label][name][asks[available]]=good[available]
            print('CPU verified all held-out features and address orders',label,b,flush=True)
        eq(seen,1)
    verify_metrics(r['metrics'],result,r['decision'])
    print('F545 CPU reconstruction of both proposal sets, 16 records per slate and paired outcomes passed.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
