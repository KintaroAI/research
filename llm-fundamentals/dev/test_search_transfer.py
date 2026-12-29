import unittest
import torch
from crossed import Reader
import search_transfer as t


class Transfer(unittest.TestCase):
    def test_order(self):
        model=Reader('Dense')
        x=torch.randint(256,(512,))
        for name in t.ARMS:
            y=t.forward(model,x,name)
            self.assertEqual(y.shape,(512,256))
            self.assertTrue(y.isfinite().all())
            changed=x.clone()
            changed[-5:]=(changed[-5:]+1)%256
            torch.testing.assert_close(y[:-5],t.forward(model,changed,name)[:-5],atol=1e-5,rtol=0)

    def test_threshold(self):
        scores={k:dict(rows=[[1,0]]*32) for k in t.ARMS}
        scores['Key']['rows']=[[.99,0]]*32
        self.assertTrue(t.decision(scores)['passed'])
        scores['Time16']['rows']=[[.993,0]]*32
        self.assertFalse(t.decision(scores)['passed'])

    def test_dense_margin(self):
        scores={k:dict(rows=[[1,0]]*32) for k in t.ARMS}
        scores['Full']['rows']=[[.92,0]]*32
        scores['Key']['rows']=[[.99,0]]*32
        self.assertFalse(t.decision(scores)['passed'])


if __name__=='__main__':
    unittest.main()
