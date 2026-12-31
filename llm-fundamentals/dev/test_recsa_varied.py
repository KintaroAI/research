"""Check F454 assignment, content identity and two-replication decisions."""
import numpy as np
import recsa_varied as mix


def test():
    choices = mix.mask()
    np.testing.assert_array_equal(choices,mix.mask())
    np.testing.assert_array_equal(choices[0],~choices[1])
    assert np.all(choices.reshape(-1,128).sum(1)==64)
    n = choices.shape[1]
    row = np.arange(2*n).reshape(2,n)
    actual = row[choices.astype(int),np.arange(n)]
    np.testing.assert_array_equal(np.sort(actual,axis=0),row)
    mix.example()
    print('F454 mix and threshold checks passed.')


if __name__=='__main__':
    test()
