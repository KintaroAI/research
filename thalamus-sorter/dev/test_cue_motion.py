"""Tests use made-up arrays only, without fitting the experiment."""
import base64
import unittest
import numpy as np
import cue_motion as cm


class TestMotion(unittest.TestCase):
    def test_local_offsets(self):
        x = np.zeros((2,2,24,24),np.uint8)
        x[0,0,12,9],x[0,1,11,12] = 255,200
        x[1,0,12,0],x[1,1,12,23] = 255,255
        f = cm.products(x)
        self.assertEqual(f[0].argmax(),3*9+7)
        self.assertEqual(f[0].sum(),1.)
        self.assertEqual(f[1].sum(),0.)
        np.testing.assert_array_equal(cm.centroid(x[:,0]),[[9.5,12.5],[.5,12.5]])
        with self.assertRaises(ValueError):
            cm.products(np.zeros((2,3,24,24),np.uint8))

    def test_weights_are_the_only_cue_path(self):
        x = np.zeros((1,2,2,24,24),np.uint8)
        x[0,0,0,10,9] = x[0,0,1,10,10] = 200
        x[0,1,0,10,11] = x[0,1,1,10,10] = 200
        q = x[:,[0,1,0]].copy()
        W = np.zeros((2,81))
        W[0,[41,39]] = [1,-1]
        result,centers,codes = cm.attend(x,q,np.array([0]),W)
        direct = centers+codes@W.T
        np.testing.assert_allclose(result["Match_xy"],result["Match_gain"]@direct)
        self.assertAlmostEqual(result["Match_xy"][0,0,0],11.5)
        self.assertAlmostEqual(result["Reverse_xy"][0,0,0],33.5)
        np.testing.assert_array_equal(result["Match_gain"][0],result["Match_gain"][1,:,::-1])
        np.testing.assert_array_equal(result["Equal_xy"][:,0],result["Equal_xy"][:,1])
        with self.assertRaises(ValueError):
            cm.attend(np.repeat(x,2,axis=2),q,np.array([0]),W)

    def test_gains(self):
        f = np.eye(2)[None]
        g = cm.gains(np.array([[[2.,1.],[3.,3.],[0.,0.]]]),f)
        self.assertGreater(g[0,0,0],g[0,0,1])
        np.testing.assert_array_equal(g[0,1:],np.full((2,2),.5))
        np.testing.assert_allclose(g.sum(2),np.ones((1,3)))

    def test_gate_thresholds(self):
        wide = dict(Match=dict(queries=200,scenes=100,higher=190,both=85,gain=.9),
                    Reverse=dict(other=170,hits=20),Shuffle=dict(both=55),Equal=dict(both=25),Direct=dict(hits=194))
        rows = {"60":wide,"120":wide,"15":dict(Match=dict(gain=.799))}
        self.assertTrue(all(all(v.values()) for v in cm.gates(rows).values()))
        wide["Match"]["both"] = 84
        self.assertFalse(cm.gates(rows)["60"]["paired"])
        self.assertFalse(cm.gates(rows)["120"]["shuffle"])
        rows["15"]["Match"]["gain"] = .81
        self.assertFalse(cm.gates(rows)["strength"]["graded"])

    def test_raster_preserves_rows(self):
        x = np.zeros((3,24,24),np.uint8)
        x[0,8,10]=5
        x[2,5,4]=1
        result = cm.raster(x)
        self.assertEqual(list(base64.b64decode(result["data"])),[10,8,5,4,5,1])
        self.assertEqual(np.frombuffer(base64.b64decode(result["edges"]),"<u4").tolist(),[0,1,1,2])


if __name__=="__main__":
    unittest.main()
