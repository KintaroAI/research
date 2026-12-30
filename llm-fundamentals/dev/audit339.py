"""Independent CPU recount of paths, full rankings, fractional recall and literal proxies."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit327 import interval


def unpack(packet,table):
    chunks=[]
    for i in range(0,len(packet),2048):
        x=packet[i:i+2048]
        words=np.unpackbits(x,axis=1,bitorder='little').reshape(len(x),32,12)@(1<<np.arange(12))
        v=table[np.arange(32),words].astype(float).reshape(len(x),512)
        chunks.append(v/np.sqrt((v**2).sum(1,keepdims=True)))
    return np.vstack(chunks)


def votes(row):
    if row.shape[1]<=10:return np.ones_like(row)
    s=np.sort(row,axis=1)[:,-10,None]
    a=row>s+1e-9
    b=np.abs(row-s)<=1e-9
    return a+(10-a.sum(1,keepdims=True))*b/b.sum(1,keepdims=True)


def audit_paths(q,z,n,bank,b):
    splits=n//3
    leaves=z['layout']
    ids=np.ones((len(q),1),dtype=int)
    path=z['visits'+str(b)]
    consumed=0
    depth=splits.bit_length()-1
    for _ in range(depth):
        branches=np.repeat(ids*2,2,axis=1)
        branches[:,1::2]+=1
        stop=consumed+branches.shape[1]
        np.testing.assert_array_equal(path[:,consumed:stop],branches)
        consumed=stop
        v=np.empty(branches.shape)
        for j in range(0,len(q),32):
            i=slice(j,j+32)
            data=z['summary'][branches[i]-2]
            v[i]=np.sum(data*q[i,None,:],axis=2)
        ids=np.take_along_axis(branches,(-v).argsort(axis=1,kind='stable')[:,:b],axis=1)
    assert consumed==path.shape[1]
    selected=leaves[ids-splits].reshape(len(q),-1)
    np.testing.assert_array_equal(selected,z['leaves'+str(b)])
    assert selected.shape==(768,3*b) and np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
    return selected


def reduce_rows(q,bank,z,words,labels,groups,seen):
    n=len(bank)
    picks={}
    stats={}
    for b in (1,4,8,16,32,64):
        choices=audit_paths(q,z,n,bank,b)
        picks[b]=choices
        stats[b]=np.empty((len(q),3))
    for start in range(0,len(q),32):
        i=slice(start,start+32)
        entire=q[i]@bank.T
        score=votes(entire)
        for b,choice in picks.items():
            ix=np.arange(len(score))[:,None],choice[i]
            raw=entire[ix]
            np.testing.assert_allclose(raw,z['scores'+str(b)][i],atol=1e-11,rtol=0)
            weights=votes(raw)
            ids=words[choice[i]]
            exact=(ids==labels[i,None,None]).any(-1)
            family=(groups[ids]==seen[i,None,None]).any(-1)&~exact
            stats[b][i,0]=np.minimum(score[ix],weights).sum(1)/10
            stats[b][i,1]=(weights*exact).sum(1)/10
            stats[b][i,2]=(weights*family).sum(1)/10
    return stats


def main(out,root):
    result=load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    for k,h in load(out/'setup.json')['code'].items():
        assert digest(Path(__file__).with_name(k+'.py'))==h
    for k,h in result['raw'].items():assert digest(out/(k+'.npz'))==h
    table=np.fromfile(root/'exp_00286/001_keyrate/Synopsis-Fit384-dict.f16','<f2').reshape(32,4096,16)
    words=np.fromfile(root/'exp_00257/001_corpus/report.bin','<u2')[:98304*16].reshape(-1,16)
    info=np.load(root/'exp_00328/001_fresh/panel.npz')
    groups=np.full(10000,-1)
    groups[info['markers']]=np.arange(8)[:,None]
    labels=np.take_along_axis(info['ids'],info['pos'][...,None],axis=3).reshape(-1)
    np.testing.assert_array_equal(groups[labels],np.arange(768)%8)
    q=unpack(np.load(root/'exp_00331/001_neighborhood/messages.npz')['Fit'][:768],table)
    bank=unpack(np.load(out/'messages.npz')['codes'],table)
    assert len(bank)==98304
    primary={}
    for n in (384,1536,6144,24576,98304):
        for k in ('Grouped','Order'):
            z=dict(np.load(out/(k+str(n)+'.npz')))
            prev=z['layout'].ravel()
            np.testing.assert_array_equal(np.sort(prev),np.arange(n))
            if k=='Order':np.testing.assert_array_equal(prev,np.arange(n))
            total=bank[z['layout']].sum(axis=1)
            while len(total)>=2:
                count=len(total)
                unit=total/np.maximum(1e-30,np.linalg.norm(total,axis=1,keepdims=True))
                np.testing.assert_allclose(z['summary'][count-2:2*count-2],unit,atol=.0005)
                total=total[::2]+total[1::2]
            rows=reduce_rows(q,bank[:n],z,words,labels,groups,groups[labels])
            for b,x in rows.items():
                item=result['views'][str(n)][k][str(b)]
                interval(x[:,0].reshape(48,16),item)
                np.testing.assert_allclose(x.mean(0),[item['estimate'],item['literal'],item['related']])
                np.testing.assert_allclose(x[:,0].reshape(96,8).mean(0),item['groups'])
            if n==98304:primary[k]=rows[16][:,0]
        print('Recounted',n,flush=True)
    p=primary['Grouped']
    for k,x in [('half',.5),('ordered',primary['Order']),('sample',430/98304)]:
        interval((p-x).reshape(48,16),result['gaps'][k])
    print('CPU paths and full-reference rankings passed',result['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
