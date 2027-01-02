"""F644 synthetic CPU checks. No pretrained tokens, vectors or questions."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .canonical import ATOL, BLOCK, Vocabulary


class FakeTokens:
    model = {"A":0,"Ã":1,"First":2,"B":3,"ĠB":4,"Second":5,"<mark>":6}
    pad_token_id = 7
    all_special_ids = [7]
    added_tokens_decoder = {6:SimpleNamespace(special=True),8:SimpleNamespace(special=False)}

    def __init__(self):
        self.backend_tokenizer = self

    def get_vocab(self,with_added_tokens=True):
        return {**self.model,"<pad>":7,"extra":8} if with_added_tokens else self.model

    def decode(self, ids):
        raise AssertionError("byte fragments are not filtered by decoding")


class TestCanonical(unittest.TestCase):
    def test_byte_classes(self):
        weights = torch.zeros((12,3),dtype=torch.bfloat16)
        weights[:6] = torch.tensor([[1,0,0],[0,1,0],[1,0,0],[1,2.**-17,0],[0,0,1],[0,1,0]])
        reader = SimpleNamespace(tokenizer=FakeTokens(),
                                 embed=torch.nn.Embedding.from_pretrained(weights,padding_idx=7))
        v = Vocabulary(reader)
        self.assertEqual(v.ids.tolist(),[0,1,3,4])
        self.assertEqual(v.canonical.tolist(),[0,1,0,3,4,1])
        self.assertTrue(torch.equal(v.canonical[v.canonical],v.canonical))
        self.assertEqual(v.table.dtype,torch.float64)
        labels,scores,near = v.search(weights[:6],batch=2)
        self.assertTrue(torch.equal(labels[:,0],v.canonical))
        self.assertEqual(scores.dtype,torch.float64)
        self.assertFalse(near.any())
        self.assertEqual(weights[labels[:,0]].view(torch.uint8).tolist(),
                         weights[:6].view(torch.uint8).tolist())
        expected = dict(size=4,ordinary=6,multiple=2,affected=4,largest=2,
                        model_tokens=7,added_only=2,unused_rows=3,excluded_base_ids=[6],
                        table_bytes=4*3*8,id_bytes=4*8,canonical_bytes=6*8,
                        canonical_sha256=sha256(np.array([0,1,0,3,4,1],np.int64).tobytes()).hexdigest())
        self.assertEqual({k:v.info[k] for k in expected},expected)
        json.dumps(v.info,allow_nan=False)

    def test_near_is_not_a_tie(self):
        x = torch.tensor([[1.,0.],[1.,2.**-20],[1.,2.**-17]],dtype=torch.bfloat16)
        v = Vocabulary.from_bank([3,17,91],x)
        self.assertEqual(v.ids.tolist(),[3,17,91])
        labels,scores,near = v.search(x,batch=1)
        self.assertEqual(labels.tolist(),[[3,17],[17,3],[91,17]])
        gap = scores[:,0]-scores[:,1]
        self.assertTrue((gap>0).all())
        self.assertLess(gap[1].item(),ATOL)
        self.assertGreater(gap[2].item(),ATOL)
        self.assertEqual(near.tolist(),[1,1,0])
        self.assertEqual(v.search(x,atol=0)[2].tolist(),[0,0,0])
        # Normalizing in float32 cannot separate these first two self-queries.
        unit = torch.nn.functional.normalize(x.float(),dim=-1)
        self.assertEqual((unit[:2]@unit[:2].T).tolist(),[[1.,1.],[1.,1.]])

    def test_identical_direction_distinct_bytes(self):
        # Plus and minus zero differ by byte. Scaling is not byte identity either.
        source = torch.tensor([[1.,0.],[1.,-0.],[2.,0.],[1.,0.]],dtype=torch.float64)
        v = Vocabulary.from_bank([19,7,6,12],source)
        self.assertEqual(v.canonical.tolist(),[6,7,12,12])
        self.assertEqual(v.ids.tolist(),[6,7,12])
        labels,scores,near = v.search(source[0],atol=0)
        self.assertEqual(labels.tolist(),[6,7])
        self.assertEqual(scores.tolist(),[1.,1.])
        self.assertEqual(near.item(),2)
        finer = torch.tensor([[1.,1.],[1.,1.+2.**-32]],dtype=torch.float64)
        self.assertTrue(torch.equal(finer[0].float(),finer[1].float()))
        self.assertEqual(Vocabulary.from_bank([4,8],finer).ids.tolist(),[4,8])

    def test_block_boundary(self):
        x = torch.tensor([0.,1.]).repeat(BLOCK+2,1)
        x[1] = torch.tensor([1.,0.])
        bank = Vocabulary.from_bank(torch.arange(len(x)),x)
        self.assertEqual(bank.ids.tolist(),[0,1])
        self.assertEqual(bank.canonical[-1].item(),0)
        self.assertEqual(bank.info["largest"],len(x)-1)
        x.zero_()
        self.assertEqual(bank.search(torch.tensor([0.,1.]))[0].tolist(),[0,1])

    def test_independent_dense_scores(self):
        rng = np.random.default_rng(644)
        source = rng.normal(size=(81,37)).astype(np.float32)
        ids = rng.permutation(81)*5+12
        bank = Vocabulary.from_bank(ids,source)
        slots = torch.from_numpy(rng.normal(size=(5,9,37)).astype(np.float32)).transpose(0,1)
        slots.requires_grad_(True)
        raw = source.astype(np.float64)
        q = slots.detach().numpy().astype(np.float64)
        scores = (q@raw.T)/np.linalg.norm(q,axis=-1,keepdims=True)/np.linalg.norm(raw,axis=1)
        top = np.argsort(-scores,axis=-1)[...,:2]
        gold = np.take_along_axis(scores,top,axis=-1)
        old = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("medium")
            with torch.autocast("cpu",dtype=torch.bfloat16):
                got,values,near = bank.search(slots,batch=4,atol=.02)
            self.assertEqual(torch.get_float32_matmul_precision(),"medium")
            with self.assertRaises(ValueError):
                bank.search(torch.zeros(1,37))
            self.assertEqual(torch.get_float32_matmul_precision(),"medium")
        finally:
            torch.set_float32_matmul_precision(old)
        self.assertEqual((got.dtype,values.dtype,near.dtype),(torch.int64,torch.float64,torch.int64))
        self.assertFalse(values.requires_grad)
        np.testing.assert_array_equal(got.numpy(),ids[top])
        np.testing.assert_allclose(values.numpy(),gold,rtol=0,atol=2.e-15)
        np.testing.assert_array_equal(near.numpy(),(gold[...,:1]-scores<=.02).sum(-1)-1)

    def test_invalid(self):
        for ids in ([1,1],[-1,2],[1.25,3.],[4,5,6]):
            with self.assertRaises(ValueError):
                Vocabulary.from_bank(ids,torch.eye(2))
        for rows in (torch.ones(2,2),[[0.,0.],[1.,1.]],[[1.,0.],[0.,torch.inf]]):
            with self.assertRaises(ValueError):
                Vocabulary.from_bank([5,7],rows)
        v = Vocabulary.from_bank([2,3],torch.eye(2))
        for q in (torch.ones(1,4),torch.empty(0,2),torch.ones(1,2,dtype=torch.long),
                  torch.full((1,2),torch.nan),torch.zeros(1,2)):
            with self.assertRaises(ValueError):
                v.search(q)
        for kwargs in ({"batch":0},{"atol":-1},{"atol":float("nan")}):
            with self.assertRaises(ValueError):
                v.search(torch.eye(2),**kwargs)
