"""Independent F540 membership, parent construction, query and outcome reconstruction."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from subword_common import HERE,digest,load,stream
from indexbatch_tree import build

eq=np.testing.assert_array_equal


def fit(out,base,stats):
    with np.load(out/'fit.npz') as f:
        rows=dict(f)
    seq=stream(base/'exp_00257/001_corpus','train')
    pos=rows['offsets']
    assert len(pos)==55296 and np.all(np.diff(pos)>=320)
    assert pos[49151]+320<=300_000_000<=pos[49152]
    a=set(map(bytes,seq[pos[:,None]+np.arange(128)]))
    b=set(map(bytes,seq[pos[:,None]+np.arange(224,320)]))
    assert len(a)==len(b)==len(pos)
    with np.load(base/'exp_00478/001_lexbank/sources.npz') as f:
        assert not a.intersection(map(bytes,np.vstack([f['active'][:,:128],f['fill']])))
        assert not b.intersection(map(bytes,f['active'][:,224:320]))
    rng=np.random.default_rng(5402)
    shuffles=[rng.permutation(49152) for _ in range(4)]+[rng.permutation(6144)+49152]
    eq(rows['shuffle'],np.concatenate(shuffles).reshape(-1,3072))
    eq(np.sort(rows['timeline'].reshape(128,-1),1),np.tile(np.arange(64),(128,1)))
    queries=rows['queries']
    assert queries.shape==(8192,128) and np.all(np.diff(np.sort(queries,1),1)>0)
    assert queries.min()>=0 and queries.max()<3072
    for row,ordered in zip(rows['shuffle'],rows['groups'],strict=True):
        eq(ordered,row[build(rows['keys'][row],'cpu',5)[0].ravel()])
    states={}
    for arm,info in stats['training'].items():
        dest=out/f'{arm}.npz'
        assert digest(dest)==info['log']
        with np.load(dest) as f:
            assert f['trace'].shape==(8192,2) and np.isfinite(f['trace']).all()
            assert f['seconds']>0
        v=rows[arm+'_val']
        np.testing.assert_allclose(v[0],rows['Mean_val'],atol=1e-5,rtol=0)
        assert np.isfinite(v).all() and v[1:-1].mean(1).max()<=1.25*v[0].mean()
        for steps,h in zip((512,2048,4096,8192),info['weights'],strict=True):
            file=out/f'{arm}-{steps}.pt'
            assert digest(file)==h
            states[arm]=torch.load(file,map_location='cpu',weights_only=True)
    print('Verified window separation, bank memberships, schedules and saved learners.',flush=True)
    return states


def unit(x):
    a=x.astype('d')
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


def rebuild(x,old,s,local):
    v=torch.tensor(x,dtype=torch.float32).reshape(-1,3,128).mean(1)
    out=old.copy()
    scale=[]
    while len(v)>2:
        l,r=v.reshape(-1,2,128).unbind(1)
        distance=F.normalize(l)-F.normalize(r)
        alpha=F.linear(distance,s['weight.weight']).sigmoid()
        mean=l*alpha+r*(1-alpha)
        feat=torch.hstack([11*F.normalize(mean),8*distance.abs()])
        h=F.gelu(F.linear(feat,s['output.0.weight'],s['output.0.bias']))
        z=F.linear(h,s['output.2.weight'],s['output.2.bias'])
        corr=mean+.1*mean.norm(dim=1,keepdim=True)*z
        n=len(corr)
        lengths=corr.norm(dim=-1)
        scale.append([n,lengths.min(),lengths.mean(),lengths.max()])
        out[n-2:2*n-2]=F.normalize(corr).half().numpy()
        v=.5*(l+r) if local else corr
    return out,np.array(scale)


def beam(x,order,summary,q,widths):
    def inner(mat,ids):
        return np.vstack([np.einsum('ij,ikj->ik',q[a:a+48],mat[ids[a:a+48]])
                          for a in range(0,len(q),48)])
    kept=np.zeros((len(q),1),int)
    work=0
    for d,k in enumerate(widths,1):
        ids=(kept[:,:,None]*2+np.array([0,1])).reshape(len(q),-1)
        z=inner(summary,ids+2**d-2)
        work+=ids.shape[1]
        kept=np.take_along_axis(ids,np.argsort(-z,axis=1,kind='stable')[:,:k],1)
    ix=order[kept].reshape(len(q),-1)
    s=inner(x,ix)
    return ix,np.take_along_axis(ix,np.lexsort((ix,-s),axis=1)[:,:8],1),work+ix.shape[1]


def audit_bank(base,b,out,models,summary,table):
    with np.load(out/'outputs.npz') as f:
        r={k[2:]:f[k] for k in f if k.startswith(str(b)+'_')}
    orig=base/'exp_00478/001_lexbank'
    with np.load(orig/'sources.npz') as f:
        indices=f['ask'][b]
        y=np.full(50688,-1)
        y[f['bank'][b]]=np.arange(49152)
        source=y[indices]
        eq(r['source'],source)
        eq(r['ids'],indices)
    with np.load(orig/f'b{b}-keys.npz') as f:
        x,q=f['key'],unit(f['v'])
    with np.load(base/'exp_00538/001_chain/outputs.npz') as f:
        nodes=f[f'{b}_Fold_nodes']
        order=f[f'{b}_Fold_layout']
        eq(f[f'{b}_Fold_top'],r['MeanWide_top'])
    eq(np.sort(order.ravel()),np.arange(len(x)))
    full=np.concatenate([(a@x.astype('d').T).argmax(1) for a in np.array_split(q,12)])
    eq(full,r['scan'])
    ok=source>=0
    target=source[ok,None]
    ids=indices[ok]
    table['scan'][ids]=full[ok]==source[ok]
    variants={'Mean':nodes}
    for arm,s in models.items():
        corrected,measure=rebuild(unit(x)[order.ravel()],nodes,s,arm=='Local')
        eq(corrected,r[arm+'_nodes'])
        eq(measure,r[arm+'_norm'])
        variants[arm]=corrected
    ix=np.arange(len(nodes))
    ix[:16382]^=1
    variants['Damaged']=variants['Recursive'][ix]
    for mode,grid in variants.items():
        for label,beam_size in zip(('Small','Medium','Normal','Wide'),(16,32,64,145)):
            if mode=='Damaged' and label!='Normal':
                continue
            name=mode+label
            widths=[beam_size]*14 if beam_size<145 else [145]*12+[146,144]
            reached,top,cost=beam(x,order,grid,q,widths)
            assert cost==summary['costs'][label]
            eq(reached,r[name+'_leaves'])
            eq(top,r[name+'_top'])
            table[name][ids]=np.stack([np.any(reached[ok]==target,1),np.any(top[ok]==target,1),
                                       top[ok,0]==target[:,0],np.any(reached[ok]==full[ok,None],1)],axis=1)
        print('All searches agree',b,mode,flush=True)


def main(out,base):
    torch.set_num_threads(1)
    cfg=load(out/'setup.json')
    stats=load(out/'verified.json')
    assert stats==load(out/'scores.json')
    for file,key in [('outputs.npz','raw'),('fit.npz','fit'),('setup.json','setup')]:
        assert digest(out/file)==stats[key]
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    spec=HERE.parent/'tasks/00528-recsa-canopy.json'
    assert digest(spec)==cfg['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    models=fit(out,base,stats)
    t={name:np.zeros((3072,4),bool) for name in stats['results']}
    t['scan']=np.zeros(3072,bool)
    for b in [0,1]:
        audit_bank(base,b,out,models,stats,t)
    assert t['scan'].sum()==stats['scan']
    for name,expected in stats['results'].items():
        eq(t[name].sum(0),expected)
    sample=np.random.default_rng(5382).integers(1536,size=(5000,2,1536),dtype=np.int32)
    draw=np.column_stack([sample[:,0],1536+sample[:,1]])
    def cmp(a,b,j):
        diff=t[a][:,j].astype(int)-t[b][:,j]
        return [diff.sum(),*np.quantile(diff[draw].sum(1),(.025,.975)),(diff>0).sum(),(diff<0).sum()]
    for name,fields in stats['checks'].items():
        gain=cmp(name,'MeanNormal',0)
        win=cmp(name,'MeanNormal',2)
        narrow=cmp(name,'MeanWide',2)
        eq(gain,fields['reach'])
        eq(win,fields['first'])
        eq(narrow,fields['half'])
        status='success' if min(gain[1],win[1])>0 else 'inconclusive'
        if gain[0]<60 or win[0]<30:
            status='negative'
        assert fields['decision']==status
        answer='success' if narrow[1]>=-30 else 'inconclusive'
        assert fields['noninferior']==('negative' if narrow[0]<-30 else answer)
    eq(cmp('RecursiveNormal','LocalNormal',2),stats['relative'])
    assert stats['prefer']==(stats['relative'][1]>0)
    assert stats['decision']==stats['checks']['RecursiveNormal']['decision']
    print('F540 CPU reconstruction of learned messages, every beam, paired outcomes and costs passed.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
