"""F444. CPU controls for beam coverage and ties."""
import numpy as np
import recsa_partition as index


def test():
    assert index.examples()==3
    rng = np.random.default_rng(4441)
    for n in (17,128,1025):
        x = rng.normal(size=(n,12))
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        for arm in index.ARMS:
            tree = index.levels(x,arm,1)
            ans,cost = index.search(tree,x[0])
            assert len(set(ans))==8 and max(ans)<n
            assert cost<=16*(n-1).bit_length()
            assert index.search(tree,x[0],n)[0][0]==0
            if arm=='Time':
                np.testing.assert_array_equal(tree[1],np.arange(n))
    print('F444 balanced tree controls passed')


if __name__=='__main__':
    test()
