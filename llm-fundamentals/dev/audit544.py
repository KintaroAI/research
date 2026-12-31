"""F544. Independent CPU audit with compact exact top-one certificates."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import gelu
from audit257 import load,digest

eq=np.testing.assert_array_equal


def records(root):
    path=root/'exp_00478/001_lexbank'
    f=np.load(path/'sources.npz')
    fold=np.load(root/'exp_00538/001_chain/outputs.npz')
    x=f['active']
    archive=np.vstack([x[:,:128],f['fill']])
    for b,bank in enumerate(f['bank']):
        q=f['ask'][b]
        data=np.load(path/f'b{b}-keys.npz')
        keys,v=data['key'].astype(float),data['v'].astype(float)
        keys/=np.linalg.norm(keys,axis=1)[:,None]
        v/=np.linalg.norm(v,axis=1)[:,None]
        rare=np.load(path/f'b{b}-RareKeys.npz')['final']
        for label,ids in (('Rare',rare),('Fold',fold[str(b)+'_Fold_top'][:,:2])):
            for arm in ('Count','Pointer','Wrong'):
                index=ids if arm!='Wrong' else ids[(np.arange(3072)+1536)%3072]
                scores=np.sum(v[:,None]*keys[index],axis=2)
                yield b,label,arm,q,x[q,224:],archive[bank[index]],scores


def head(state,embed,h,entropy,last,words,cos):
    def dot(x,k):
        z=x@state[k+'.weight'].T
        return z+state.get(k+'.bias',0.)
    n=len(h)
    fields=np.concatenate((h,entropy[:,:,None],np.broadcast_to(np.sort(cos)[:,None],(n,32,2))),2)
    g=dot(gelu(torch.from_numpy(dot(fields,'gate.0'))).numpy(),'gate.2')
    g=1/(1+np.exp(-g[:,:,0]))
    if 'bonus' not in state:
        return g,np.full((n,32,256),1/256)
    words=words.reshape(n,256).astype(int)
    prev=np.roll(words,1,axis=1)
    prev[:,::128]=-1
    k=dot(np.concatenate((embed[words],embed[prev]),2),'k')
    z=dot(h,'q')@k.transpose(0,2,1)*.125
    w,t=state['bonus']
    z+=w*np.repeat(cos,128,axis=1)[:,None]+t*(last[:,:,None]==prev[:,None])
    z=np.exp(z-z.max(2,keepdims=True))
    return g,z/z.sum(2,keepdims=True)


def audit_rows(r,sl,key,truth,gate,mass,words,base):
    np.testing.assert_allclose(gate,r[key+'_gate'][sl],atol=5e-6,rtol=2e-5)
    ids=words.reshape(len(words),256)
    match=truth[:,:,None]==ids[:,None]
    eq(match.any(2),r[key+'_copy'][sl])
    recent=np.exp2(-r['Recent'][sl])
    cost=-np.log2((1-gate)*recent+gate*np.sum(mass*match,axis=2))
    np.testing.assert_allclose(cost,r[key][sl],atol=6e-5,rtol=0.)
    # Outside memory every probability is scaled by the same positive
    # factor, so only the unmodified winner and memory IDs can win.
    highest=r['Recent_top'][sl].astype(int)
    members=np.concatenate((highest[:,:,None],np.broadcast_to(ids[:,None],mass.shape)),axis=2)
    logits=np.concatenate((r['maximum'][sl,:,None],base[sl]),axis=2).astype(float)
    scores=np.exp(logits-r['logz'][sl,:,None])*(1-gate[:,:,None])
    index=np.zeros((len(words),10000),dtype=int)
    slots=np.broadcast_to(np.arange(256),(len(words),256))
    index[np.arange(len(words))[:,None],ids]=slots
    pooled=np.zeros_like(mass)
    target=index[np.arange(len(words))[:,None],ids]
    np.add.at(pooled,(np.arange(len(words))[:,None,None],np.arange(32)[None,:,None],
                      target[:,None,:]),mass)
    scores[:,:,1:]+=gate[:,:,None]*pooled
    winner=np.where(scores==scores.max(2,keepdims=True),members,10001).min(2)
    eq(winner,r[key+'_top'][sl])


def measure(r,report):
    avail=np.empty((2,3072),int)
    avail[1-r['present'].astype(int),r['ask']]=np.arange(6144)
    eq(np.sort(avail.ravel()),np.arange(6144))
    group=r['shard'][avail[0]]
    eq(group,r['shard'][avail[1]])
    for label in ('Rare','Fold'):
        view=report['results'][label]
        for name,items in view['rows'].items():
            key={'Recent':'Recent','Utility':'utility'}.get(name,label+'_'+name)
            for idx,s in zip(avail,items):
                price=r[key][idx]
                changes=r['Recent'][idx]-price
                np.testing.assert_allclose([price.mean(),changes.mean()],[s['cost'],s['saved']],atol=1e-13)
                assert int((price.mean(1)>r['Recent'][idx].mean(1)).sum())==s['harmed']
                if key!='utility':
                    assert np.count_nonzero(r[key+'_top'][idx]==r['truth'][idx])==s['first']
                if key.startswith(label):
                    used=r[key+'_copy'][idx]
                    assert int(used.sum())==s['repeated']
                    np.testing.assert_allclose([changes[used].mean(),changes[~used].mean(),r[key+'_gate'][idx].mean()],
                                               [s['repeated_gain'],s['other_gain'],s['gate']],atol=1e-13)
        price=r[label+'_Pointer'][avail]
        gain=(r['Recent'][avail]-price).sum(-1)/32
        estimates=[gain[0],gain[1],gain.mean(0)]
        for arm in ('Count','Wrong'):
            estimates.append((r[label+'_'+arm][avail]-price).mean((0,2)))
        mat=np.array(estimates)
        boot=np.zeros((5000,5))
        rng=np.random.default_rng(5443)
        for sub in (0,1):
            pick=np.flatnonzero(group==sub)
            for block in range(0,5000,100):
                ids=rng.choice(pick,(100,len(pick)))
                boot[block:block+100]+=mat[:,ids].sum(2).T
        ci=np.vstack((mat.mean(1),np.percentile(boot/3072,[2.5,97.5],axis=0)))
        names=('present','missing','balanced','Count','Wrong')
        np.testing.assert_allclose(ci.T,[view['ci'][k] for k in names],atol=1e-12,rtol=0)
        p,m,b,c,w=ci[0]
        ok=p>=.01 and m>=-.003 and c>=.003 and w>=.003
        if label=='Rare':
            ratio=b/(r['Recent']-r['utility']).mean()
            np.testing.assert_allclose(ratio,view['ratio'])
            ok &= ratio>=.60
        bounds=ci[1,1]>=-.003 and min(ci[1,2:])>0
        assert view['decision']==('negative' if not ok else 'success' if bounds else 'inconclusive')
    assert report['decision']==report['results']['Rare']['decision']


def main(out,root):
    torch.set_num_threads(1)
    report=load(out/'scores.json')
    assert report==load(out/'verified.json')
    for file,field in [('setup.json','setup'),('pred.npz','raw'),('fit.npz','fit')]:
        assert digest(out/file)==report[field]
    r=dict(np.load(out/'pred.npz'))
    original=np.load(root/'exp_00524/001_utility/478-reads.npz')
    eq(r['Recent'],original['read'][:,0])
    eq(r['utility'],r['Recent']-original['Utility'])
    log=np.load(out/'fit.npz')
    eq(np.sort(log['order'].reshape(16,-1),axis=1),np.tile(np.arange(65536),(16,1)))
    assert len(set(log['offsets']))==36864
    for split,size in [('Train',32768),('Val',4096)]:
        have,missing=log[split+'_ids']
        assert (missing!=np.arange(size)[:,None]).all()
        hit=(have==np.arange(size)[:,None]).any(1)
        eq(have[~hit],missing[~hit])
        assert split=='Train' or hit.mean()>=.3
    states={}
    for arm,info in report['training'].items():
        for j,d in info['weights'].items():
            assert digest(out/f'{arm}-{j}.pt')==d
        assert digest(out/f'{arm}.npy')==info['trace']
        val=log[arm+'_validation'].mean((1,2))
        eq(val,info['validation'])
        assert info['best']==(512,2048,4096,8192)[np.argmin(val[1:])]
        state=torch.load(out/f"{arm}-{info['best']}.pt",map_location='cpu',weights_only=True)
        states[arm]={k:x.numpy().astype(float) for k,x in state.items()}
        assert sum(v.size for v in states[arm].values())==info['parameters']
    lm=torch.load(root/'exp_00258/001_dense/terminal.pt',map_location='cpu',weights_only=True)
    emb=lm['table.weight'][:10000].numpy().astype(float)
    emb=np.vstack((emb/np.linalg.norm(emb,axis=1)[:,None],np.zeros(256)))
    for b,label,arm,q,text,words,similarity in records(root):
        tag=label+'_'+arm
        state=states['Pointer' if arm=='Wrong' else arm]
        base=r[label+('_Wrong_z' if arm=='Wrong' else '_Pointer_z')]
        eq(q,r['ask'][3072*b:3072*(b+1)])
        for i in range(0,3072,64):
            s=slice(i,i+64)
            rows=slice(b*3072+i,b*3072+i+64)
            x=text[s]
            eq(x[:,96:],r['truth'][rows])
            g,a=head(state,emb,r['hidden'][rows],r['entropy'][rows],x[:,95:-1],words[s],similarity[s])
            audit_rows(r,rows,tag,x[:,96:],g,a,words[s],base)
        print('CPU predictions agree',b,tag,flush=True)
    assert r['hidden'].shape==(6144,32,256)
    measure(r,report)
    print('F544 full replay and CPU copy distributions, top choices, paired intervals and outcomes passed.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
