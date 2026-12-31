"""F558. Deterministic checks of the causal schedule and interpretation."""
import numpy as np
from recsa_protected_index import check_windows,search
from recsa_protected_score import rules,verdict,TARGETS
from recsa_nested_mix import build,mix


def tests():
    rng=np.random.default_rng(5581)
    check_windows(rng.integers(100,size=(4,16385)))
    search(rng.normal(size=(1024,128)),rng.normal(size=(4,128)),True)
    data={k:rng.random((12,128))*9 for k in ('Tree','Far','Adjacent','Local96','Local32','Local512')}
    a=rules(data)
    b=build(data)
    for k in ('Short','Nested'):
        np.testing.assert_array_equal(a['Old'+k],b[k])
    y,p=mix(data['Local96'],data['Tree'],.3,32)
    np.testing.assert_allclose(p[:,::32],.3)
    other={k:v.copy() for k,v in data.items()}
    for x in other.values():
        x[:,33:]=100
    np.testing.assert_array_equal(a['Protected'][:,:33],rules(other)['Protected'][:,:33])
    for k in ('Local','Local512'):
        baseline=a[k] if k in a else data[k]
        assert ((a['Protected']-baseline).mean(1)<.005).all()
    c={k:[v,v,v] for k,v in TARGETS.items()}
    assert verdict(c)=='success'
    for k,v in TARGETS.items():
        assert verdict(c|{k:[v-.0001]*3})=='negative'
        assert verdict(c|{k:[v,-1,v]})=='inconclusive'
    print('F558 causal windows, search, controls and limits passed')


if __name__=='__main__':
    tests()
