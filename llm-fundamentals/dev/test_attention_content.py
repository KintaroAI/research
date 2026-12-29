import unittest
import numpy as np

import attention_content as s
import attention_content_check as check


class Content(unittest.TestCase):
    def test_centroids(self):
        for n in (32,128):
            x=np.random.default_rng(85).integers(0,5,size=(n,2,64)).astype(np.float32)
            for kind in ('Key','Value','Random','Time'):
                r=s.grouped(x,kind,0,1)
                np.testing.assert_array_equal(r,check.slow(x,kind,0,1))
                np.testing.assert_allclose(x.mean(0),r.mean(0))

    def test_pair(self):
        x=np.zeros((128,2,64))
        x[:,0,0]=np.arange(128)%2
        x[:,1,7]=3*x[:,0,0]+11
        a=s.grouped(x,'Key',0,1)
        self.assertEqual(len(np.unique(a[:,0,0])),2)
        np.testing.assert_array_equal(a[:,1,7],3*a[:,0,0]+11)

    def test_signal(self):
        a=s.synthetic()
        self.assertGreater(a['Key']['signal'],.99)
        self.assertEqual(a['Time']['signal'],0)
        for v in a.values():
            self.assertGreater(v['prefix'],.001)
            self.assertEqual(v['suffix'],0)
            self.assertLess(v['ties'],1e-10)

    def test_rebuild(self):
        z=np.random.default_rng(207).standard_normal((8192,3,64),dtype=np.float32)
        a={arm+'_'+k:v for arm in s.ARMS for k,v in s.replay(z,arm).items()}
        self.assertLess(check.rebuild(z,a),1e-10)
        self.assertEqual(a['Key_trace'][-2,4],19232)
        np.testing.assert_array_equal(a['Now_final'],a['Key_final'])
        np.testing.assert_array_equal(a['Slow_final'],a['Key_final'])
        a['Time_out'][3,1]+=1
        self.assertGreater(check.rebuild(z,a),.9)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            s.grouped(np.empty((64,2,64)),'Key',0,1)
        with self.assertRaises(ValueError):
            s.grouped(np.empty((128,2,64)),'label',0,1)


if __name__=='__main__':
    unittest.main()
