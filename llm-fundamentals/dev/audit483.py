"""F483 independent sequence likelihood calculation and confidence intervals."""
from pathlib import Path
import sys
import numpy as np

from audit257 import load,digest

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose


def bits(pair):
    return (pair[...,0].astype('f8')-pair[...,1])/np.log(2.)


def main(out,report,old):
    setup = load(out/'setup.json')
    stats = load(out/'verified.json')
    assert stats==load(out/'scores.json') and stats['setup']==digest(out/'setup.json')
    assert stats['raw']==digest(out/'records.npz')
    for k,folder in [('f471',old),('f476',report)]:
        assert setup[k]==digest(folder/'verified.json')
    a,z,f = [np.load(p/'records.npz') for p in (old,report,out)]
    cutoff = sorted(map(max,a['BookendsMissingRare8Gap'].T),reverse=True)[15]
    assert cutoff==setup['cut'] and setup['cal']<=15
    n = len(z['loc'])
    every = np.arange(n)
    baseline = bits(z['Recent'])
    eq(f['Recent'],baseline)
    eq(f['Location'],z['loc'])
    for group in ('Present','Missing'):
        eq(f[group+'IDs'],z[group+'Rare8List'])
        seen = f[group+'Seen']
        code = every[:,None]*65536+z['payload'][f[group+'IDs']]
        eq(seen,bits(z['ObservedPrice'][np.searchsorted(z['ObservedCode'],code)]))
        ranking = np.argsort(seen.sum(2),axis=1,kind='stable')
        cost = seen.sum(2)[every,ranking[:,1]]-seen.sum(2)[every,ranking[:,0]]
        eq(cost,z[group+'Rare8Margin'])
        ch = f[group+'Slot']
        eq(ch,z[group+'Rare8Slot'])
        for h,sl in [('first',slice(16)),('last',slice(16,32))]:
            choices = f[group+'IDs'][every,np.argmin(seen[:,:,sl].sum(2),axis=1)]
            eq(f[group+h],choices)
            assert stats['changes'][group][h]==dict(moved=(choices!=ch).sum(),right=(choices==z['loc']).sum())
        labels = every*65536+z['payload'][ch]
        future = bits(z['FuturePrice'][np.searchsorted(z['FutureCode'],labels)])
        eq(f[group+'Future'],future)
        for policy in ('Soft','Silent','Recalibrated','Selective','Hard','Reversed'):
            k = group+policy
            high = cost>(setup['old'] if policy in ('Soft','Silent') else cutoff)
            if policy=='Reversed':
                high = high[every//768*768+(every+384)%768]
            w = np.where(high,1. if policy=='Hard' else .75,.0625 if policy in ('Soft','Recalibrated') else 0.)
            eq(w,f[k+'Prior'])
            eq(high,f[k+'High'])
            ratio = np.exp2(np.pad(np.cumsum(baseline-future,axis=1),((0,0),(1,0))))
            prob = 1-w[:,None]+w[:,None]*ratio
            inc = np.log2(prob)
            close(f[k+'Weight'],(w[:,None]*ratio/prob)[:,:-1],atol=1.e-12)
            close(f[k+'Cost'],baseline-np.diff(inc,axis=1),atol=1.e-12)
            gain = inc[:,-1]/32
            close(f[k+'Gain'],gain,atol=1.e-12)
            table = stats['rows'][k]
            positions = 950-127*(w==0)-63*(w==1)
            eq(f[k+'Positions'],positions)
            assert table['positions']==positions.sum() and table['high']==high.sum()
            assert table['zero']==(w==0).sum()
            for col,sub in [(table,gain),(table['wrong'],gain[high & (ch!=z['loc'])])]:
                assert col['n']==len(sub)
                if len(sub):
                    close([col['gain'],col['worst']],[sub.mean(),-32*sub.min()],atol=1.e-12)
                    assert col['harmed']==(-32*sub>1.e-10).sum()
    gain = f['PresentSelectiveGain']
    lost = f['MissingSelectiveGain']
    tests = dict(saved=gain,retained=gain-.9*f['PresentSoftGain'],assignments=gain-f['PresentReversedGain'],
                 missing=lost,permissions=f['MissingSelectiveHigh'],harmed=(-32*lost>1e-10))
    x = np.random.default_rng(4831).integers(768,size=(5000,n))+768*(every//768)
    v = stats['ci']
    for k,val in tests.items():
        close(v[k],[val.mean(),*np.quantile(val[x].mean(1),[.025,.975])],atol=1.e-12)
    assert min(gain.min(),lost.min())>=-(2+1.e-10)/32
    def status(point,confident):
        return ('success' if confident else 'inconclusive') if point else 'negative'
    keep = v['retained'][0]>=0 and v['permissions'][0]<=.03 and v['harmed'][0]<=.03 and v['missing'][0]>=-.002
    confident = v['retained'][1]>0 and v['permissions'][2]<=.03 and v['missing'][1]>=-.002
    assert stats['decision']==dict(transfer=status(keep,confident),
                              assignment=status(v['assignments'][0]>=.03,v['assignments'][1]>0))
    print('F483 all causal weights, costs, decisions, calibration and transfer checked.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
