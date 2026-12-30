"""F450. Score near candidates in exactly the same space as the saved remote keys."""
import numpy as np
import recsa_trust as trust

ARMS = ('Local','Relative','Shift')


def near(x,pos,lex):
    prefix = x[:pos+1]
    a = np.arange(max(pos-511,24),pos-55)
    keep = (lex['labels'][prefix[a]]!=0)&lex['complete'][prefix[a+1]]
    a = a[keep]
    adjacent = prefix[a[:,None]+np.r_[-24:0,1:25]]
    return a,np.where(lex['labels'][adjacent]!=0,10000,adjacent).astype('i4')


def panel(x,q,lex,check):
    groups,views = [],[]
    for row,stop in zip(x,q,strict=True):
        a,v = near(row[0],stop,lex)
        groups.append(a)
        views.append(v)
        if check:
            changed = row[1].copy()
            changed[stop-31:] = (changed[stop-31:]+17)%10000
            for variant in (row[1],changed):
                other,masked = near(variant,stop,lex)
                np.testing.assert_array_equal(a,other)
                np.testing.assert_array_equal(v,masked)
            assert np.all(stop-a>=56) and np.all(stop-a<=511)
    return np.concatenate(groups),np.concatenate(views),np.cumsum([0]+list(map(len,groups)))


def choose(remote,recent,ends,forecasts):
    best = np.array([recent[a:b].max() if b>a else -2. for a,b in zip(ends[:-1],ends[1:])])
    delta = (remote.astype('f8')-best)/.07
    route = delta>0
    r,c = forecasts['Recent'],forecasts['Copy']
    soft = np.where((np.diff(ends)>0)[:,None,None],trust.mix(r,c,delta[:,None]/np.log(2)),c)
    out = dict(Local=np.where(route[:,None,None],c,r),Relative=soft,
               Shift=np.where(np.roll(route,len(route)//2)[:,None,None],c,r))
    assert all(np.isfinite(v).all() for v in out.values())
    return out,route


def verdict(summary):
    result = {}
    for k in ['Local','Relative']:
        good = True
        for name in ['Lead4096','Gap4096','Lead16384','Gap16384']:
            w = summary[name]['wins']
            good &= 10*w[k]>=9*w['Recent' if name.startswith('Lead') else 'Copy']
        for key,values,limit,ok in [
                ('retention',[summary[v+'4096']['delta'][k] for v in ['Lead','Gap']],10,good),
                ('value',list(summary['combined4096'][k].values()),5,True)]:
            point,lower,_ = np.min(values,0)
            result[k+'_'+key] = ('negative' if not ok or point<limit else
                                 'success' if lower>0 else 'inconclusive')
    return result


def examples():
    obs = dict(Recent=np.full((4,2,2),-3.),Copy=np.full((4,2,2),-1.))
    out,pick = choose(np.array([0.,0.,-1.,1.]),np.array([0.,0.,1.,-1.]),np.array([0,0,1,3,4]),obs)
    np.testing.assert_array_equal(pick,[True,False,False,True])
    assert (out['Relative'][0]==-1).all() and out['Relative'][-1].max()<-.99999
    np.testing.assert_allclose(2**out['Relative'][1],.3125)
    p = dict(wins=dict(Local=72,Relative=71,Recent=80,Copy=80),delta=dict(Local=[10,1,15],Relative=[9,1,15]))
    r = {k:p for k in ['Lead4096','Gap4096','Lead16384','Gap16384']}
    r['combined4096'] = dict(Local=dict(Equal=[5,0,10],Shift=[6,2,10]),
                             Relative=dict(Equal=[8,1,10],Shift=[7,1,10]))
    assert verdict(r)==dict(Local_retention='success',Relative_retention='negative',
                            Local_value='inconclusive',Relative_value='success')
