"""F234. Direct FP64 attention and trial-level recount."""
import numpy as np

from audit230 import ranges


def lengths(n,arm):
    if arm=='Window':
        return [0]*(n-n.bit_length())+[1]*n.bit_length()
    return [x if arm=='Recent' or x==1 else 0 for x in ranges(n,'Recent') for _ in range(x)]


def direct_row(z,prior,arm,i):
    n = max(0,i//128-prior)
    tmp = z[:i+1,:,1:].astype('float64')
    for j,span in enumerate(lengths(n,arm)):
        if span>1 and j%span==0:
            a = tmp[128*j:128*(j+span)].reshape(128,span,*tmp.shape[1:])
            a[:] = a.mean(axis=1,keepdims=True)
    keep = np.ones(i+1,bool)
    keep[:128*n] = np.repeat(lengths(n,arm),128)>0
    tmp = tmp[keep]
    q = z[i,:,0].astype(float)
    z = np.einsum('hd,thd->th',q,tmp[:,:,0])/np.sqrt(q.shape[-1])
    mass = np.exp(z-z.max(0))
    return np.einsum('th,thd->hd',mass/mass.sum(0),tmp[:,:,1]).reshape(-1)


def check(data):
    transfer = True
    useful = {'Window':True,'Leaves':True}
    picks = np.random.default_rng(234).integers(0,32,(5000,32))
    for records in data['results'].values():
        costs = {a:np.array(z['text']['windows']) for a,z in records.items()}
        transfer &= costs['Recent'].mean()-costs['Dense'].mean() <= .03
        for other in useful:
            diff = costs[other]-costs['Recent']
            useful[other] &= diff.mean()>=.005 and np.percentile(diff[picks].mean(1),2.5)>0
        for j,g in enumerate(('medium','far')):
            wins = {}
            for name,row in records.items():
                a = np.array(row['scores'])[j*128:(j+1)*128]
                d = a[:,0,0]-a[:,0,1]
                e = a[:,1,1]-a[:,1,0]
                good = wins[name] = (d>0)&(e>0)
                if name=='Recent':
                    transfer &= np.median(d+e)>0
                assert good.sum()==row[g]['both']
                assert abs(row[g]['correct_bits']+np.mean(a[:,0,0]+a[:,1,1])/2)<1e-8
                for cat,sub in data['groups'][g].items():
                    assert good[sub].sum()==row[g]['strata'][cat]['both']
            transfer &= 5*wins['Recent'].sum()>=4*wins['Dense'].sum()
            for name,k in wins.items():
                vs = records['Recent'][g]['vs'][name]
                assert vs['won']==(wins['Recent']&~k).sum()
                assert vs['lost']==(~wins['Recent']&k).sum()
    assert data['decision']==('success' if transfer else 'negative')
    assert data['useful']==useful
