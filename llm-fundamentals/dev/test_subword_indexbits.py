"""F414. Check wire format, clipping and decision boundaries."""
import unittest
import numpy as np
from indexbits_probe import bins,encode,decode,verdict
from prekey_index import tree

eq=np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_bins(self):
        x=np.zeros((2,128),dtype='<f2')
        x[:,0],x[:,1]=1,-1
        x[1,2]=-.001
        for b in (2,4):
            k=1<<b
            eq(bins(x,b)[:,:3],[[k-1,0,k//2],[k-1,0,k//2-1]])
            shifted=np.roll(x,5,axis=1)
            wire=encode(shifted,b)
            raw=np.column_stack([wire[:,i*b//8]//(1<<(8-b-i*b%8))%k for i in range(128)])
            eq(raw,bins(shifted,b))
            m=(raw.astype(float)+.5)/k-.5
            eq(decode(wire,b),(m/np.sqrt((m*m).sum(1,keepdims=True))).astype('<f2'))
        eq(decode(encode(x,16),16),x)

    def test_ties(self):
        for ids in [[4,5,2,0,3,1],[2,1,5,3,0,4]]:
            eq(tree.top(np.ones((1,6)),np.array([ids])),[[0,1,2,3]])

    def test_thresholds(self):
        def d(n):return dict(mean=n,ci=[n,n])
        self.assertEqual(verdict(.7,d(0),d(.01),d(0)),'success')
        for a,b,c,e in [(.69,0,.01,0),(.7,-.051,.1,0),(.7,0,-.01,0),(.7,0,.1,-.001)]:
            self.assertEqual(verdict(a,d(b),d(c),d(e)),'negative')
        for i,t in enumerate([-.05,0,-.001]):
            x=[d(.01) for _ in range(3)]
            x[i]['ci'][0]=t
            self.assertEqual(verdict(.7,*x),'inconclusive')


if __name__=='__main__':unittest.main()
