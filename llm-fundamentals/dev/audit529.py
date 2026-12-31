"""Independently reconstruct F529 pool messages and paired decisions on CPU."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from recsa_partition import levels
from subword_common import HERE,digest,load

eq=np.testing.assert_array_equal


def pool(path,state):
    x=torch.tensor(path[-1][1],dtype=torch.float)
    sizes=torch.ones(len(x),1)
    out=[path[-1][1]]
    for links,_ in path[:0:-1]:
        left,right=links.T
        j=np.maximum(right,0)
        u=F.normalize(x[left])
        v=F.normalize(x[j])
        ratio=torch.log(sizes[left]/sizes[j])
        frac=torch.sigmoid(F.linear(u-v,state['weight.weight'])+ratio)
        y=frac*x[left]+(1-frac)*x[j]
        if 'output.0.bias' in state:
            features=torch.hstack((11*F.normalize(y),8*torch.abs(u-v)))
            def linear(i,z):
                base=f'output.{i}.'
                return F.linear(z,state[base+'weight'],state[base+'bias'])
            change=linear(2,F.gelu(linear(0,features)))
            y=y+.1*torch.linalg.vector_norm(y,dim=1,keepdim=True)*change
        singleton=right<0
        y[singleton]=x[left[singleton]]
        sizes=sizes[left]+sizes[j]*torch.from_numpy(~singleton)[:,None]
        x=y
        unit=F.normalize(x)
        unit[sizes[:,0]==1]=x[sizes[:,0]==1]
        out.append(unit.double().numpy())
    return out[::-1]


def traverse(path,order,parts,query,exchange):
    active=[0]
    evaluations=0
    for h,((edges,_),vectors) in enumerate(zip(path,parts,strict=True)):
        choices=[]
        for i in active:
            a,b=edges[i]
            if b<0:
                choices.append((-float(vectors[a]@query),a))
            else:
                swap=exchange and h+1<len(path)
                choices.extend([(-float(vectors[b if swap else a]@query),a),
                                (-float(vectors[a if swap else b]@query),b)])
        active=[j for _,j in sorted(choices)[:8]]
        evaluations+=len(choices)
    return order[active],evaluations


def training(r,out):
    ix=r['order']
    assert ix.shape==(1056,512)
    eq(np.sort(ix,1),np.sort(r['draw'],1))
    assert (np.diff(np.sort(ix,1),axis=1)>0).all()
    truth=np.take_along_axis(ix,r['target'],1)
    eq(np.sort(truth[:1024].ravel()),np.arange(131072))
    eq(np.sort(truth[1024:].ravel()),np.arange(131072,135168))
    assert np.all((ix<135168).sum(1)==128)
    assert ix[:1024].max()<ix[1024:][ix[1024:]>=135168].min()
    eq(np.sort(r['steps'].reshape(16,1024),1),np.tile(np.arange(1024),(16,1)))
    states={}
    for name in ['Residual','Weight']:
        logs=np.load(out/(name+'.npy'))
        assert logs.shape==(4096,2) and np.isfinite(logs).all() and np.all(logs>=0)
        values=r[name+'_val']
        assert values.shape==(4,8) and np.isfinite(values).all()
        assert values[1:3].mean(1).max()<=values[0].mean()*1.25
        states[name]=torch.load(out/(name+'-4096.pt'),map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for v in states[name].values())
    return states


@torch.no_grad()
def main(out,data):
    torch.set_num_threads(1)
    setup=load(out/'setup.json')
    result=load(out/'verified.json')
    assert result==load(out/'scores.json')
    assert digest(out/'setup.json')==result['setup'] and digest(out/'outputs.npz')==result['raw']
    for name,sha in setup['code'].items():
        assert digest(HERE/(name+'.py'))==sha
    for name,sha in result['files'].items():
        assert digest(out/name)==sha
    spec=HERE.parent/'tasks/00517-recsa-branch.json'
    assert digest(spec)==setup['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    source=data/'exp_00520/001_mining'
    assert digest(source/'verified.json')==setup['001_mining']
    assert digest(source/'outputs.npz')==load(source/'verified.json')['raw']
    with np.load(source/'outputs.npz') as f:
        pos,query,keys,cue,edges,oracle,scan=[f[k] for k in ('positions','Hard_queries','Hard_keys','cue',
                                                             'borders','oracle','Hard_Scan')]
    with np.load(out/'outputs.npz') as f:
        r=dict(f)
    states=training(r,out)
    assert len(cue)==384 and edges[-1]==len(pos)==245130
    for i,q in enumerate(query):
        lo,hi=edges[i:i+2]
        path,order=levels(keys[lo:hi],'Group',0)
        parts={'Mean':[v for _,v in path],**{name:pool(path,x) for name,x in states.items()}}
        parts['Damaged']=parts['Residual']
        for name,values in parts.items():
            idx,cost=traverse(path,order,values,q,name=='Damaged')
            eq(idx+lo,r[name+'_idx'][i])
            assert cost==r[name+'_work'][i]
    base=r['Mean_work'].sum()
    rng=np.random.default_rng(5292)
    draws=rng.choice(384,(5000,384))
    def interval(x,y):
        d=x.astype(int)-y
        return [int(d.sum()),*np.quantile(d[draws].sum(1),(.025,.975))]
    for name in parts:
        choices=r[name+'_idx']
        found=(pos[choices]//8==cue[:,None]//8)
        a,b=found.any(1),found[:,0]
        if name=='Mean':
            old,first=a,b
        hits=interval(a,old)
        one=interval(b,first)
        work=r[name+'_work'].sum()
        decision='control'
        if name in states:
            decision='negative'
            if hits[0]>=15 and one[0]>=-5 and work/base<=1.02:
                decision='success' if hits[1]>0 else 'inconclusive'
        fields=dict(hits=b.sum(),eight=a.sum(),exact=(pos[choices[:,0]]==cue).sum(),
                    overlap=(oracle&b).sum(),scan_leaf=np.any(choices==scan[:,:1],1).sum(),
                    work=work,added=(a&~old).sum(),lost=(~a&old).sum(),gain=hits,first=one,
                    relative=work/base,scan=len(pos),decision=decision)
        assert fields==result['scores'][name],(name,fields,result['scores'][name])
    assert result['decision']==result['scores']['Residual']['decision']
    print('F529 CPU recomputation passed. All banks, checkpoints, search results, costs, bounds and verdicts agree.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
