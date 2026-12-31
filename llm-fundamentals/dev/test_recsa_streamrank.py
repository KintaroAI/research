"""F553. Boundary and stream controls, including equal policies and attribution."""
import numpy as np
import recsa_streamrank_stats as stats


def tests():
    delta = dict(present=[.003,.001],balanced=[.0015,.0001],original=[.001,.0001],missing=[-.001,-.0019])
    assert stats.verdict(delta,.02,1)=='success'
    assert stats.verdict(delta,.0201,1)=='negative'
    assert stats.verdict(dict(delta,present=[.002,.001]),.02,1)=='negative'
    assert stats.verdict(dict(delta,present=[.002,.001]),.02,.5)=='success'
    assert stats.verdict(dict(delta,missing=[-.001,-.002]),.01,1)=='inconclusive'
    assert stats.verdict(dict(delta,original=[.001,0]),0,1)=='inconclusive'
    assert stats.address({'a':[30,1],'b':[32,10]})=='success'
    assert stats.address({'a':[30,0],'b':[32,10]})=='inconclusive'
    assert stats.address({'a':[29,1],'b':[32,10]})=='negative'
    n = 3072
    panel = dict(pairs=np.arange(2*n).reshape(2,n),recent=np.full((2*n,32),2.))
    values,views = {},{}
    for method in stats.MODES:
        hit = np.zeros((2*n,2),bool)
        if method=='Found':
            hit[:n:32,0] = True
        views[method] = dict(hit=hit,covered=np.arange(2*n)<n)
        for reader in stats.READ:
            v = panel['recent'].copy()
            v[hit[:,0]] -= .25
            values[reader,method] = v
    outcome = stats.evaluate('Even',panel,views,values)
    assert outcome['Shared']['decision']==outcome['address']['decision']=='success'
    assert outcome['Shared']['partition']['gained']==dict(n=96,within=.25,total=.25/32)


if __name__=='__main__':
    assert __debug__
    tests()
    print('Matched-stream, attribution and decision checks passed')
