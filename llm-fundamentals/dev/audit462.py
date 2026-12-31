"""F462. Independent NumPy distribution and rank checks. Operate in small batches."""
from pathlib import Path
import sys

import numpy as np
from audit257 import load,digest

LIMIT = [1,4,10,25,50,100,200]
KEYS = ['Recent','Copy','Relative','Typed']+['B'+str(x) for x in LIMIT]


def validate(bits,w,y,subset,stored,paired):
    for j in range(0,len(y),64):
        section = slice(j,j+64)
        true = y[section].astype('i8')
        alt = true.reshape(-1,2)[:,::-1].reshape(-1) if paired else true
        weight = w[section,None]
        idx = np.arange(len(true))
        z = (bits[:,section].view('u2').astype('u4')<<16).view('f4').astype('f8')
        p = np.exp(z-z.max(2,keepdims=True))
        a,b = p/p.sum(2,keepdims=True)
        c = a.copy()
        c[:,subset] = b[:,subset]*(a[:,subset].sum(1)/b[:,subset].sum(1))[:,None]
        for i,name in enumerate(KEYS):
            if i==0:
                forecast = a
            elif i==1:
                forecast = b
            elif i==2:
                forecast = (1-weight)*a+weight*b
            else:
                take = weight if i==3 else np.minimum(weight,1.-2**(-LIMIT[i-4]/100))
                forecast = np.where(subset,(1-take)*a+take*c,a)
                np.testing.assert_array_equal(forecast[:,~subset],a[:,~subset])
                if i>=4:
                    assert np.min(forecast/a)>=2**(-LIMIT[i-4]/100)-1.e-12
            np.testing.assert_allclose(forecast.sum(1),1.,atol=1.e-10)
            actual = forecast[idx,true]
            outrank = (forecast>actual[:,None]).sum(1)
            ties = ((forecast==actual[:,None])&(np.arange(10000)<true[:,None])).sum(1)
            row = stored[i,section]
            np.testing.assert_allclose(-np.log2(actual),row[:,0],atol=1e-10)
            np.testing.assert_array_equal(1+outrank+ties,row[:,1])
            np.testing.assert_array_equal(actual>forecast[idx,alt],row[:,2])


def recount(out,f257,f441,f452,f459):
    info = load(out/'verified.json')
    assert info==load(out/'scores.json')
    assert info['setup']==digest(out/'setup.json') and info['raw']==digest(out/'outputs.npz')
    setup = load(out/'setup.json')
    for n,d in zip([257,441,452,459],[f257,f441,f452,f459],strict=True):
        assert setup['f'+str(n)]==digest(d/'verified.json')
    src = np.load(f452/'outputs.npz')
    old = dict(np.load(f459/'outputs.npz'))
    v = dict(np.load(out/'outputs.npz'))
    flag = np.load(f441/'pairs.npz')['labels']!=0
    names = flag[old['target']]
    data = v['ordinary']
    for i,batch in enumerate(old['raw']):
        validate(batch,old['w'][i],old['target'][i],flag,data[:,i],False)
    picks = np.random.default_rng(4591).integers(120,size=(5000,120))
    for a,k in enumerate(KEYS):
        extra = data[a,:,:,0]-data[0,:,:,0]
        item = info['ordinary'][k]
        for field,keep in [('overall',np.ones_like(names)),('names',names)]:
            samples = (extra*keep).sum(1)[picks].sum(1)/keep.sum(1)[picks].sum(1)
            np.testing.assert_allclose(item[field],[extra[keep].mean(),*np.percentile(samples,[2.5,97.5])])
        assert item['one']==(data[a,:,:,1]==1).sum() and item['maximum']==extra.max()
    panels = info['panels']
    for label,cases in panels.items():
        w = src[label+'_Relative_weight'].repeat(2)
        results = v[label]
        validate(v[label+'_raw'],w,src['tgt'].flatten(),flag,results,True)
        for a,k in enumerate(KEYS):
            summary = cases[k]
            loss,rank,win = results[a].T
            assert summary['strict']==(win[::2]*win[1::2]).sum()
            assert summary['one']==(rank==1).sum() and summary['ten']==(rank<=10).sum()
            np.testing.assert_allclose([summary['bits'],summary['chance']],[loss.mean(),np.exp2(-loss.mean())])
            diff = results[0,:,0]-loss
            assert -diff.min()==summary['worst']
            hit = (rank==1).astype('f8')-(results[0,:,1]==1)
            for name,row in [('gain',(diff[::2]+diff[1::2])/2),('extra',(hit[::2]+hit[1::2])*384)]:
                samples = np.random.default_rng(4621).choice(row,size=(5000,384)).mean(1)
                np.testing.assert_allclose(summary[name],[row.mean(),*np.percentile(samples,[2.5,97.5])],atol=1e-10)
    def decision(point,passed):
        if point:
            return 'success' if passed else 'inconclusive'
        return 'negative'
    for b,k in zip(LIMIT,KEYS[4:],strict=True):
        a = info['ordinary'][k]
        assert a['maximum']<=b/100+1.e-10
        keep = all(c[k]['strict']>=.9*c['Recent' if 'Lead' in name else 'Copy']['strict']
                   for name,c in panels.items())
        x = panels['Gap4096'][k]
        y = panels['Lead4096'][k]
        initial = keep and a['overall'][0]<=.002 and a['names'][0]<=.05
        guard = a['overall'][2]<=.002 and a['names'][2]<=.05
        recall = decision(initial and x['gain'][0]>=.25 and -y['gain'][0]<=.05,
                          guard and x['gain'][1]>0 and -y['gain'][1]<=.05)
        top = decision(x['one']-panels['Gap4096']['Recent']['one']>=20,x['extra'][1]>0)
        assert info['gates'][k]==dict(recall=recall,top=top)
    assert info['decision']==info['gates']['B4']['recall']
    print('Checked probabilities, bounds, ranks, losses and thresholds in every panel.')


if __name__=='__main__':
    recount(*map(Path,sys.argv[1:]))
