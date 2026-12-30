"""F449. Recreate the subsets, pair counts, costs, paired intervals and outcomes on CPU."""
import re
from pathlib import Path
import sys

import numpy as np

from audit418 import arrays, check_intervals, digest, load, same
from audit440 import predictions

eq = np.testing.assert_array_equal
METHODS = ('MeanA','MeanB','Recent','Joint','Predict')
NAMES = ('1','2','4','Swap2','Swap3','Mixed','MixedSwap')


def strata(x,p):
    freq = load(p/'verified.json')['splits']['train']['frequencies']
    valid = {k for k,v in enumerate(load(p/'pieces.json')) if
             re.search(b'[a-zA-Z]',bytes.fromhex(v)) and freq[k]<=400000}
    early,new = np.zeros((2,len(x),8),bool)
    for i,row in enumerate(x):
        donor = x[(i+len(x)//2)%len(x)]
        forbidden = set(donor[:48])
        first = set(row[:32])
        last = set(row[32:64])
        literals = set(row[15:64:16])
        for j,t in enumerate(row[64:72]):
            early[i,j] = t in valid and t in first and t not in last|literals|forbidden
            new[i,j] = t not in first|last|forbidden
            forbidden.add(t)
    return early,new


def state(effects,names,minimum):
    passed = all(effects[k]['mean']>=v for k,v in zip(names,minimum,strict=True))
    certain = min(effects[k]['ci95'][0] for k in names)>0.
    return 'negative' if not passed else 'success' if certain else 'inconclusive'


def verify_report(z,rec,qual,early,new):
    n = len(early)//2
    def pair(cost,select=None):
        if select is None:
            select = np.ones_like(cost,dtype=bool)
        def vec(a):
            sums = a.sum(1)
            return sums[:n]+sums[n:]
        return vec(np.where(select,cost,0)),vec(select)
    price = {k:v[:,:8] for k,v in z.items()}
    for k,r in rec['summary'].items():
        x = price[k]
        same(x.mean(),r['bits'])
        same(x[:,0].mean(),r['first'])
        same(z[k][:,8:].mean(),r['delayed'])
        same(x[early].mean(),r['early'])
        same(x[new].mean(),r['new'])
    raw,methods = {},{}
    for name,baseline in [('broad','Raw16'),('old','Raw32'),('displaced','RawSwap2')]:
        raw['test',name] = pair(price[baseline]-price['Raw64'],None if name=='broad' else early)
    check_intervals({'test':qual['effects']},raw,n,4491)
    assert state(qual['effects'],['broad','old','displaced'],[.02,.2,.2])=='success'
    for k in METHODS:
        x = price[k+'4']
        one = price[k+'1']
        mixed = price[k+'Mixed']
        for name,baseline in [('one',k+'1'),('damaged',k+'Swap3'),('raw8','Raw8'),
                              ('mean','MeanB4'),('recent','Recent4')]:
            methods[k,name] = pair(price[baseline]-x)
        raw_change = price['Raw16']-price['Raw64']
        methods[k,'excess'] = pair(one-x-raw_change/4)
        same((one-x).sum()/raw_change.sum(),rec['summary'][k+'4']['retained'])
        methods[k,'early2'] = pair(price[k+'2']-x,early)
        methods[k,'early_damage'] = pair(price[k+'Swap2']-x,early)
        methods[k,'new'] = pair(one-x,new)
        methods[k,'delayed'] = pair(z[k+'1'][:,8:]-z[k+'4'][:,8:])
        for name,baseline in [('mix16','Raw16'),('mix22','Raw22'),('mix_damage',k+'MixedSwap')]:
            methods[k,name] = pair(price[baseline]-mixed)
        e = rec['effects'][k]
        assert rec['mixed'][k]==state(e,['mix16','mix22','mix_damage'],[.02]*3)
        if k in ('Joint','Predict'):
            gates = ['one','damaged','raw8','mean','recent','excess','early2','early_damage']
            assert rec['primary'][k]==state(e,gates,[.02]*5+[0.,.2,.2])
    check_intervals(rec['effects'],methods,n,4491)


def main(out,root):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    earlier = root/'exp_00440/001_courier'
    assert digest(earlier/'verified.json')==cfg['f440']
    original = arrays(earlier/'inputs.npz')
    for k,v in s['raw'].items():
        assert digest(out/(k+'.npz'))==v
    a = arrays(root/'exp_00348/001_gap/panel.npz')
    b = arrays(root/'exp_00430/001_trust/records.npz')
    for name in ('base','other'):
        src = arrays(out/(name+'Rows.npz'))
        rows = src['rows']
        expected = a['windows'][a['arrival'].flatten()[512:],32:120] if name=='base' else b['text'][:,:88]
        eq(rows,expected)
        eq(rows[:,48:],original[name])
        early,new = strata(rows,root/'exp_00257/001_corpus')
        eq(early,src['early'])
        eq(new,src['new'])
        count = early.sum(),early.any(1).sum(),new.sum()
        assert count==((1711,1463,28254) if name=='base' else (701,621,14590))
        qual = cfg['qualified'][name]
        prices = {}
        for label in ('Raw8','Raw16','Raw22','Raw32','Raw64','RawSwap2','RawSwap3'):
            prices[label] = predictions(arrays(out/(name+label+'.npz')),'direct',rows[:,48:])
        for k in METHODS:
            ref = arrays(earlier/('B'+k+name+'.npz'))
            pred = arrays(out/(name+k+'Read.npz'))['restore']
            eq(pred[:,3],ref['restore'])
            target = np.stack([rows[:,i:i+15] for i in range(0,64,16)],axis=1)
            same((pred==target).mean((0,2)),qual['ordered'][k])
            if k=='Joint':
                assert min(qual['ordered'][k][:3])>.7
            for suffix in NAMES:
                data = arrays(out/(name+k+suffix+'.npz'))
                prices[k+suffix] = predictions(data,'direct',rows[:,48:])
                if suffix=='1':
                    for key,x in data.items():
                        eq(x,ref[key],strict=True)
        verify_report(prices,s['reports'][name],qual,early,new)
        print(name,'readback, eligibility, forecasts and intervals verified')
    order = ['negative','inconclusive','success']
    for category in ('primary','mixed'):
        for k,status in s[category].items():
            assert status==min((a[category][k] for a in s['reports'].values()),key=order.index)
    assert s['primary']['Joint']==s['decision']
    print('Paired outcomes agree',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
