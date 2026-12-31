"""Check chronological access, seeded interventions, order controls and whole-vocabulary feedback."""
import inspect
import unittest
from types import SimpleNamespace

import torch

import memory_cities as mc
from memory_conclusion import Join,checksum


class TestCities(unittest.TestCase):
    def test_assignments(self):
        old=list(mc.old_cases("pilot"))
        rows=list(mc.later("pilot",old))
        self.assertEqual(mc.fixtures(),7)
        self.assertEqual(len(rows),32*64)
        mc.verify_order(rows)
        for ix,r in enumerate(rows):
            # Re-read the English observation using the derived records.
            places={x.split()[0]:x.split()[-1] for x in r["text"][:-1].split(". ")}
            owner=dict(mc.entities(old[r["ref"]]))[r["query"]]
            self.assertEqual(places[owner],r["cities"][r["gold"]])
            self.assertTrue(all(rows[ix^bit]["ref"]==r["ref"] for bit in (1,8,16)))
        rows[2]["gold"]^=1
        with self.assertRaises(AssertionError):
            mc.verify_order(rows)

    def test_sweep(self):
        self.assertEqual(list(inspect.signature(Join.conclude).parameters),["self","a","b"])
        join=Join.__new__(Join)
        table=torch.nn.Embedding.from_pretrained(torch.eye(3,dtype=torch.bfloat16))
        join.reader=SimpleNamespace(embed=table,logits=lambda x: x[:,0].float())
        # All three tokens have nonzero mass. The first two are not special-cased.
        x=torch.tensor([[[0.,1.,2.]],[[1.,-1.,0.]]])
        join.owner_prompts=lambda a,b:x
        a=torch.zeros(1,4,3,dtype=torch.bfloat16)
        a[0,1,0]=1
        soft,hard,ids,p,length=join.conclude(a,None)
        self.assertEqual(ids.tolist(),[2,0])
        torch.testing.assert_close(p,x[:,0].softmax(-1))
        self.assertTrue(torch.equal(soft[0,:,0],p.bfloat16()))
        self.assertTrue(torch.equal(hard[0,:,0],table(ids)))
        self.assertTrue(torch.equal(soft[0,:,1],a[0,1::2]))
        self.assertNotEqual(checksum(soft),checksum(hard))
        self.assertEqual(length,1)


if __name__=="__main__":
    unittest.main()
