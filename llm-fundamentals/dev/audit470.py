"""Rebuild permissions and votes with NumPy from F465's independent inputs."""
from pathlib import Path
import sys
import numpy as np
from audit465 import same,inspect,interval,load,digest


def check_mixture(bits,y,w,mask,normal,permits):
    all_rows = []
    for i in range(0,len(y),64):
        sl = slice(i,i+64)
        t = y[sl].astype('i8')
        a,c,_ = inspect(bits[:,sl],w[sl],mask)
        j = np.arange(len(t))
        low = np.minimum(w[sl],1.-2.**(-.04))
        alpha = ((1-permits[sl])*low+permits[sl]*w[sl])[:,None]
        q = np.where(mask,(1.-alpha)*a+alpha*c,a)
        ans = q[j,t]
        early = np.arange(10000)[None,:]<t[:,None]
        rank = (q>ans[:,None]).sum(1)+((q==ans[:,None])&early).sum(1)+1
        other = ans if normal else q[j,t[j^1]]
        all_rows.append(np.stack((-np.log2(ans),rank,ans>other),1))
    return np.vstack(all_rows)


def audit(out,f441,f452,f459,f462,f465):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    assert report['raw']==digest(out/'outputs.npz')
    labels = np.load(f441/'pairs.npz')['labels']>0
    pairs,hist,base,source = [dict(np.load(d/'outputs.npz')) for d in (f452,f459,f462,f465)]
    new = dict(np.load(out/'outputs.npz'))
    trained = np.load(f465/'training.npz')
    names = labels[hist['target']]
    for arm in ['Strength','Class','Both']:
        m = arm+'_'
        x = trained['x']
        if arm!='Class':
            x = np.c_[x,trained['log'][:,1:3]]
        same(new[m+'mean'],x.mean(0))
        same(new[m+'spread'],np.maximum(1.e-6,x.std(0)))
        item = report[arm]
        for task in ['ordinary','Lead4096','Lead16384','Gap4096','Gap16384']:
            normal = task=='ordinary'
            k = task+'_'
            z = source[k+'features']
            weights = z[:,-1]
            if normal:
                bits = hist['raw'].transpose(1,0,2,3).reshape(2,-1,10000)
                y = hist['target'].ravel()
                extra = np.c_[hist['r'].ravel(),hist['l'].ravel()]
            else:
                bits,y = base[k+'raw'],pairs['tgt'].ravel()
                def maxi(field,borders):
                    v,b = pairs[k+field],pairs[k+borders]
                    return [np.max(v[i:j],initial=-2.) for i,j in zip(b[:-1],b[1:])]
                extra = np.c_[maxi('remote','borders'),maxi('local','ends')].repeat(2,0)
            same(new[k+'scores'],extra)
            if arm!='Class':
                z = np.c_[z,extra]
            z = (z-new[m+'mean'])/new[m+'spread']
            h = np.tanh(z@new[m+'0.weight'].T+new[m+'0.bias'])
            u = 1/(1+np.exp(-(h@new[m+'2.weight'].T+new[m+'2.bias'])))
            for variant,suffix in [('result',''),('shift','Shift')]:
                actual = np.roll(u[:,0],len(u)//2 if suffix else 0)
                same(new[k+'permit'+arm+suffix],actual)
                row = check_mixture(bits,y,weights,labels,normal,actual)
                same(new[k+arm+suffix],row)
                origin = base[task][0].reshape(-1,3)
                metrics = item[variant]
                if normal:
                    gap = (row[:,0]-origin[:,0]).reshape(names.shape)
                    same(metrics['normal']['overall'],interval(gap,np.ones_like(names)))
                    same(metrics['normal']['names'],interval(gap*names,names))
                    assert metrics['harmed']==int((gap>2).sum())
                else:
                    zed = metrics['panel'][task]
                    assert zed['one']==sum(row[:,1]==1) and zed['ten']==sum(row[:,1]<=10)
                    assert zed['strict']==row[:,2].reshape(384,2).all(1).sum()
                    ref = base[task][int(task.startswith('Gap'))]
                    assert zed['reference']==ref[:,2].reshape(384,2).all(1).sum()
                    same(zed['gain'],interval((origin[:,0]-row[:,0]).reshape(-1,2)/2))
                    net = (row[:,1]==1).astype(int)-(origin[:,1]==1)
                    same(zed['extra'],interval(net.reshape(-1,2)*384))
        delta = (new['ordinary_'+arm+'Shift'][:,0]-new['ordinary_'+arm][:,0]).reshape(names.shape)
        adv = interval(delta*names,names)
        same(adv,item['advantage'])
        def decision(point,certainty):
            if not point:
                return 'negative'
            return 'success' if certainty else 'inconclusive'
        panel = item['result']['panel']
        stable = all(v['strict']>=.9*v['reference'] for v in panel.values())
        a,b = [item['result']['normal'][k] for k in ('overall','names')]
        g,l,t = panel['Gap4096']['gain'],panel['Lead4096']['gain'],panel['Gap4096']['extra']
        ok = stable and a[0]<=.002 and b[0]<=.05 and g[0]>=.25 and l[0]>=-.05 and t[0]>=20
        safe = a[2]<=.002 and b[2]<=.05 and g[1]>0 and l[1]>=-.05 and t[1]>0
        assert item['gates']==dict(primary=decision(ok,safe),personal=decision(adv[0]>=.005,adv[1]>0))
    assert report['decision']==report['Strength']['gates']['primary']
    print('Recovered evidence, normalization, permissions, ranks, word and pair tests, intervals and decisions.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
