"""F529. Validate pooling, ragged geometry and exact query budgets."""
import torch
import numpy as np
import recsa_merger as m


@torch.no_grad()
def tests():
    rng=np.random.default_rng(5293)
    torch.manual_seed(5293)
    for n in (512,637):
        x=rng.normal(size=(n,128)).astype('f')
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        path,rows=m.levels(x,'Group',0)
        for arm in m.ARMS[1:]:
            f=m.Merge(arm)
            reps=m.messages(f,path)
            direct=m.replace(path,reps)
            damaged=m.replace(path,reps,True)
            for (_,v),(_,w) in zip(path,direct):
                np.testing.assert_allclose(v,w,atol=2.e-6,rtol=0)
            np.testing.assert_array_equal(damaged[-1][1],path[-1][1])
            assert not np.allclose(damaged[0][1],direct[0][1])
            assert m.search((direct,rows),x[3],n)[0][0]==3
            for p in f.parameters():
                p.add_(.02*torch.randn_like(p))
            a,b=torch.randn(2,256,128)
            r=torch.randn(256,1)
            torch.testing.assert_close(f(a,b,r),f(b,a,-r),atol=1e-6,rtol=1e-6)
            np.testing.assert_array_equal(m.messages(f,path)[-1],path[-1][1])
    assert m.decision([15,1,32],-5,1.02)=='success'
    assert m.decision([15,0,33],-5,1.02)=='inconclusive'
    for a,b,c in ((14,1,1),(18,-6,1),(16,3,1.021)):
        assert m.decision([a,1,20],b,c)=='negative'
    print('Ragged count weights, exact leaves, symmetry, control and decision tests passed.')


if __name__=='__main__':
    tests()
