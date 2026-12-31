"""F475. Reconstruct proposals from held and ordinary histories without Torch."""
from pathlib import Path
import sys
import numpy as np
from audit465 import interval,inspect,same,load,digest


def contexts(task,source,hist,report):
    if task!='ordinary':
        return tuple(source[task+'_'+arm+'_ids'].reshape(-1,1024) for arm in ('Recent','Copy'))
    current,other = [],[]
    for m,block in enumerate(report):
        for i in range(128):
            time = 16384-128+i
            a = block[time-1023:time+1]
            b = a.copy()
            loc = int(hist['pos'][m,i])
            assert 0<=loc<=time-512
            b[943:992] = block[loc-24:loc+25]
            current.append(a)
            other.append(b)
    return np.stack(current),np.stack(other)


def layer(bits,w,labels,recent,guess):
    a,c,f = inspect(bits,w,labels>0)
    extra = []
    ix = np.arange(len(a))
    for p in (a,c):
        total = p[:,labels>0].sum(1)
        extra.append(np.log(p[ix,guess]/total))
        best = np.argmax(np.where(labels>0,p,-1.),1)
        extra.append(best==guess)
    for m in [recent[:,992:],recent[:,512:992],recent[:,:512]]:
        extra.append((labels[m]==guess[:,None]).any(1))
    return a,c,np.column_stack([f,*extra])


def recount(out,f441,f452,f459,f462,f465,f257,f470):
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert s['raw']==digest(out/'outputs.npz')
    rec = dict(np.load(out/'outputs.npz'))
    lex = np.load(f441/'pairs.npz')['labels']
    report = np.memmap(f257/'report.bin',mode='r',dtype='<u2',shape=(120,16385))
    pairs,hist,ref = [dict(np.load(d/'outputs.npz')) for d in (f452,f459,f462)]
    training = np.load(f465/'training.npz')
    train_ids = training['inputs']
    raw = training['raw']
    match = lex[train_ids[:,1,967]]
    np.testing.assert_array_equal(match,rec['choice'])
    for i in range(0,len(match),128):
        sl = slice(i,i+128)
        a,c,f = layer(raw[sl].transpose(1,0,2),training['log'][sl,0],lex,train_ids[sl,0],match[sl])
        same(f,rec['features'][sl])
        ix,t = np.arange(len(f)),training['y'][sl]
        same(rec['cost'][sl],np.c_[a[ix,t],c[ix,t],(t==match[sl])*a[:,lex>0].sum(1)])
    names = lex[hist['target']]>0
    arms = ['Vote','Broad','Single','Whole']
    for task in ['ordinary','Lead4096','Lead16384','Gap4096','Gap16384']:
        k = task+'_'
        normal = task=='ordinary'
        recent,copy = contexts(task,pairs,hist,report)
        nom = lex[copy[:,967]]
        assert min(nom)>0
        np.testing.assert_array_equal(nom,rec[k+'choice'])
        bits = hist['raw'].transpose(1,0,2,3).reshape(2,-1,10000) if normal else ref[k+'raw']
        weights = hist['w'].ravel() if normal else pairs[k+'Relative_weight'].repeat(2)
        y = (hist['target'] if normal else pairs['tgt']).ravel().astype(int)
        assert s['support'][task]==dict(answer=int((nom==y).sum()),eligible=int((lex[y]>0).sum()),available=len(y))
        for arm in arms:
            f = arm+'_'
            index = slice(None,23 if arm in ['Vote','Broad'] else 16)
            x = rec[k+'features'][:,index]
            same(rec['features'][:,index].mean(0),rec[f+'avg'])
            same(np.maximum(1.e-6,rec['features'][:,index].std(0)),rec[f+'sd'])
            norm = (x-rec[f+'avg'])/rec[f+'sd']
            a = np.tanh(norm@rec[f+'0.weight'].T+rec[f+'0.bias'])
            u = .9/(1.+np.exp(-(a@rec[f+'2.weight'].T+rec[f+'2.bias'])))
            same(u[:,0],rec[k+'permit'+arm])
            same(np.roll(u[:,0],len(y)//2),rec[k+'permit'+arm+'Shift'])
        for i in range(0,len(y),128):
            sl = slice(i,i+128)
            a,c,f = layer(bits[:,sl],weights[sl],lex,recent[sl],nom[sl])
            same(f,rec[k+'features'][sl])
            ix,t = np.arange(len(f)),y[sl]
            for arm in arms:
                alternative = c.copy()
                if arm in ['Vote','Single']:
                    alternative[:,lex>0] = 0.
                    alternative[ix,nom[sl]] = a[:,lex>0].sum(1)
                for mode in [arm,arm+'Shift']:
                    u = rec[k+'permit'+mode][sl,None]
                    p = np.where(lex>0,(1.-u)*a+u*alternative,a)
                    same(p.sum(1),np.ones(len(t)))
                    assert np.min(p/a)>=.1-1.e-12
                    target = p[ix,t]
                    better = p>target[:,None]
                    earlier = (p==target[:,None])&(np.arange(p.shape[1])<t[:,None])
                    rank = 1+(better|earlier).sum(1)
                    foil = target if normal else p[ix,t[ix^1]]
                    same(rec[k+mode][sl],np.c_[-np.log2(target),rank,target>foil])
        origin = ref[task][0].reshape(-1,3)
        for arm in arms:
            for variant,suffix in [('result',''),('shift','Shift')]:
                row = rec[k+arm+suffix]
                section = s[arm][variant]
                if normal:
                    delta = (row[:,0]-origin[:,0]).reshape(names.shape)
                    same(interval(delta,np.ones_like(names)),section['normal']['overall'])
                    same(interval(delta*names,names),section['normal']['names'])
                    assert section['harmed']==int((delta>2).sum())
                else:
                    q = section['panel'][task]
                    assert q['one']==(row[:,1]==1).sum() and q['ten']==(row[:,1]<=10).sum()
                    assert q['strict']==row[:,2].reshape(384,2).all(1).sum()
                    compare = ref[task][int(task.startswith('Gap'))]
                    assert q['reference']==compare[:,2].reshape(384,2).all(1).sum()
                    same(q['gain'],interval((origin[:,0]-row[:,0]).reshape(-1,2)/2))
                    gain = (row[:,1]==1).astype(int)-(origin[:,1]==1)
                    same(q['extra'],interval(gain.reshape(-1,2)*384))
    for arm in arms:
        item = s[arm]
        delta = (rec['ordinary_'+arm+'Shift'][:,0]-rec['ordinary_'+arm][:,0]).reshape(names.shape)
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
    assert s['decision']==s['Vote']['gates']['primary']
    print('Recovered evidence, normalization, permissions, ranks, word and pair tests, intervals and decisions.')


if __name__=='__main__':
    recount(*map(Path,sys.argv[1:]))
