"""F580. Exact optimum, edge and schedule checks on synthetic forecasts."""
import numpy as np
import recsa_firstprior_model as model
from recsa_firstprior_stats import assess
from recsa_selectread_stats import accounting


def checks():
    eq = np.testing.assert_array_equal
    p = .75/(1+np.exp(-np.repeat([0.,1.],2)))
    np.testing.assert_allclose(model.calibrate(p,0.,0.),.375)
    eq(model.calibrate(np.r_[0.,p,.75],1.,0.),np.r_[0.,p,.75])
    # At target q the derivatives 1/(1+q) and -v/(1-v*q) cancel
    # if v=1/(1+2*q). Two groups give unique (slope, intercept)=(2,-1).
    q = .75/(1+np.exp(-np.array([-1.,1.])))
    ratio = np.column_stack((np.full(2,2.),1-1/(1+2*q))).ravel()
    views = np.ones((4,2,32))
    views[:,1,0] -= np.log2(ratio)
    nll = model.sequential(p,views)
    np.testing.assert_allclose(nll.sum(1),model.total(p,*model.sequence(views)))
    _,fits = model.fit(p,views)
    x = fits['Calibrated']
    assert x['slope']==2. and x['intercept']==-1.
    assert x['bits']<min(fits[k]['bits'] for k in ('Original','Constant','Offset'))
    recent = np.ones((6144,32))
    take = dict(First=np.zeros(6144,bool),Random=np.tile(np.arange(64)<32,96))
    take.update(Visible=take['Random'],Address=take['Random'])
    a = dict(ix=np.arange(6144).reshape(2,-1),view=recent[:,None],both=.9*recent,
             take=take,work={},original={})
    for k,v in take.items():
        n = int(v[:64].sum())
        a['work'][k] = accounting(v,np.tile([n,n,64*382+n*255,64*224+n*128],(96,1)))
        a['original'][k] = np.where(v[:,None],a['both'],recent)
    stats = assess(a,np.full(6144,.25),.95*recent)
    assert stats['status']['Visible']==dict(improved='success',target='negative',decision='negative')
    np.testing.assert_allclose(stats['rows']['Visible']['effects']['gain'],.025)


if __name__=='__main__':
    checks()
    print('Confirmed identity, known interior optimum, sequence prices and schedule decisions.')
