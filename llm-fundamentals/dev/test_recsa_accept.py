"""F448. Unit tests for mixing whole distributions before reading out two IDs."""
import numpy as np
import recsa_trust as trust


def test():
    rng = np.random.default_rng(1)
    views = ['Recent','Copy','Wrong']
    full = {k:np.log2(rng.dirichlet(np.ones(128),(10,2))) for k in views}
    costs = {k:rng.random((10,2,32)) for k in views}
    all_words,_ = trust.merge(costs,full)
    some,_ = trust.merge(costs,{k:v[:,:,[50,60]] for k,v in full.items()})
    for k,lp in all_words.items():
        np.testing.assert_allclose(np.exp2(lp).sum(-1),1.)
        np.testing.assert_array_equal(lp[:,:,[50,60]],some[k])
    trust.examples()
    print('F448 probabilities, projection and threshold tests passed')


if __name__=='__main__':
    test()
