"""F547. Check norm suppression, stable ties, scan and decision thresholds."""
import numpy as np
from recsa_unitkey_search import alternatives,choose,scan
from recsa_unitkey_stats import verdict


def tests():
    x=np.eye(8,dtype='f2')
    x[1,:2]=[1.5,.5]
    x[2]=x[0]
    q=x[:1].astype(float)
    ids=np.arange(7,-1,-1)[None]
    k=alternatives(x)
    assert np.array_equal(choose(k['Unit'],q,ids,3),[[0,2,1]])
    assert np.array_equal(choose(k['Sum'],q,ids,3),[[1,0,2]])
    assert np.array_equal(scan(k['Unit'],q),choose(k['Unit'],q,ids,8))
    c=dict(first=[100,1],both=[80,1],disturbed=[80,1],present=[.003,.001],
           balanced=[.0015,.0004],missing=[-.001,-.0019],displaced=[.002,.001])
    assert verdict(c,.99)[1]=='success'
    assert verdict(c,.989)[1]=='negative'
    for k,(target,lower) in c.items():
        assert verdict(dict(c,**{k:[target-1e-7,lower]}),1)[1]=='negative'
        bound=-.002 if k=='missing' else 0.
        assert verdict(dict(c,**{k:[target,bound]}),1)[1]=='inconclusive'


if __name__=='__main__':
    tests()
    print('F547 normalized ordering and 19 synthetic checks passed.')
