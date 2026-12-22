import numpy as np

from entry_run import sequence,U,PATCH


def test_rotate_and_overlay(tmp_path):
    x = np.arange(U.LENGTH)
    np.save(tmp_path/"loss.npy",x)
    np.savez(tmp_path/"stream.npz",labels=x)
    np.savez(tmp_path/"pulse.npz",labels=x[:PATCH]+1,loss=x[:PATCH]+1)
    for name in ("labels","loss"):
        for k,first in enumerate([0,3000,2500,1]):
            a = sequence(tmp_path,k,name)
            assert a[0]==first
            if k==3:
                assert a[PATCH-1]==a[PATCH] and a[-1]==x[-1]
            else:
                assert a[-1]==(first-1)%len(x)
            assert len(a[6:U.LENGTH-31])==47963
