import unittest
import torch
from memory_covariance import fixtures,terms,choose,counting,objective,strings


class TestEvents(unittest.TestCase):
    def test_loss(self):
        self.assertEqual(fixtures(),6)
        z=torch.zeros((3,2,2,2,5),requires_grad=True)
        p=(z+torch.arange(5)).softmax(-1)
        objective(p).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertAlmostEqual(float(terms(p.detach())[2]),0,places=6)

    def test_count(self):
        pairs=[("a is pink. b is red.","pink goes to j. red goes to k."),
               ("a is black. b is cyan.","black goes to j. cyan goes to k.")]
        d=counting(pairs)
        self.assertEqual(d["pink"],1)
        self.assertEqual(d["is"],0)
        self.assertEqual(choose(d,["a is red. b is cyan."]),[[["red","a"],["cyan","b"]]])
        with self.assertRaises(ValueError):
            choose(d,["a is red. b is red."])

    def test_training(self):
        pairs=list(strings())
        self.assertEqual(len(pairs),4096)
        self.assertEqual(pairs,list(strings()))
        self.assertFalse(any("?" in t for pair in pairs for t in pair))


if __name__=="__main__":
    unittest.main()
