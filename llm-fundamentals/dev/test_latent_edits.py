import unittest
import numpy as np
import torch
import latent_edits as e


class TestEdits(unittest.TestCase):
    def test_contrasts(self):
        a,b,c,d=list(e.contrast())
        np.testing.assert_array_equal(a[:,3:],b[:,3:])
        np.testing.assert_array_equal(c[:,:4],d[:,:4])
        self.assertFalse(set(e.PHRASES)&{bytes(row).decode() for x in (a,b,c,d) for row in x})

    def test_direction(self):
        delta=torch.eye(2)
        start=torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
        for mask in (1,2,3):
            torch.testing.assert_close(start+e.offsets(delta,mask)[:,0],start[torch.arange(4)^mask])

    def test_unchanged(self):
        x=np.stack([e.words(p) for p in e.PHRASES])
        self.assertEqual(e.scores(x,x)['exact'],1.)
        a=e.scores(x,x[[1,0,3,2]])
        self.assertEqual((a['adj'],a['noun'],a['exact']),(0.,1.,0.))


if __name__=='__main__':
    unittest.main()
