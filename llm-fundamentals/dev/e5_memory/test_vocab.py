"""F641. Synthetic CPU checks for vocabulary membership, scoring and ties."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .vocab import Vocabulary


class FakeTokenizer:
    # Includes a byte fragment with no stand-alone text round-trip.
    model = {"<blank>":0, "A":2, "Ã":3, "<stop>":5, "ĠB":7, "<mark>":9, "<pad>":11}
    all_special_ids = [5,12]
    pad_token_id = 11
    added_tokens_decoder = {9:SimpleNamespace(special=True),12:SimpleNamespace(special=True),
                            13:SimpleNamespace(special=False)}

    def __init__(self):
        self.backend_tokenizer = self

    def get_vocab(self, with_added_tokens=True):
        return {**self.model, "<new>":12,"extra":13} if with_added_tokens else self.model

    def decode(self, ids):
        raise AssertionError("decoding must not filter byte fragments")


class TestVocabulary(unittest.TestCase):
    def test_membership(self):
        weights = torch.zeros(15,3,dtype=torch.bfloat16)
        weights[[2,3,7]] = 4*torch.eye(3,dtype=weights.dtype)
        reader = SimpleNamespace(tokenizer=FakeTokenizer(),
                                 embed=torch.nn.Embedding.from_pretrained(weights,padding_idx=0))
        v = Vocabulary(reader)
        self.assertEqual(v.ids.tolist(),[2,3,7])
        self.assertTrue(torch.equal(v.table,torch.eye(3)))
        self.assertEqual(v.table.dtype,torch.float32)
        self.assertEqual(v.search(torch.eye(3))[0][:,0].tolist(),v.ids.tolist())
        expected = dict(size=3,width=3,model_tokens=7,tokenizer_tokens=9,embedding_rows=15,
                        added_only=2,unused_rows=6,excluded_base_ids=[0,5,9,11],
                        special_ids=[0,5,9,11,12],table_bytes=36,id_bytes=24,
                        ids_sha256=sha256(v.ids.numpy().tobytes()).hexdigest())
        self.assertEqual({k:v.info[k] for k in expected},expected)
        json.dumps(v.info,allow_nan=False)

    def test_ties_and_near(self):
        v = Vocabulary.from_bank([901,7,12,111,3,17],
                                 [[0.,1.],[1.,0.],[3.,0.],[1.,.001],[5.,0.],[-1.,0.]])
        q = torch.tensor([[1.,0.],[-1.,0.],[0.,1.]])
        ids, scores, near = v.search(q,batch=1)
        self.assertEqual(ids.tolist(),[[3,7],[17,901],[901,111]])
        self.assertEqual(scores[0].tolist(),[1.,1.])
        self.assertEqual(near.tolist(),[3,0,0])
        ids, scores, near = v.search(q[0],atol=0)
        self.assertEqual(ids.tolist(),[3,7])
        self.assertEqual(near.shape,torch.Size([]))
        self.assertEqual(near.item(),2)
        pair = Vocabulary.from_bank([100,4],torch.tensor([[-1.,0.],[1.,0.]]))
        self.assertEqual(pair.search(q[0],atol=2)[2].item(),1)

    def test_dense_reference(self):
        gen = torch.Generator().manual_seed(641)
        ids = torch.randperm(81,generator=gen)*3+9
        bank = torch.randn(81,13,generator=gen,requires_grad=True)
        slots = torch.randn(5,7,13,generator=gen,requires_grad=True).transpose(0,1)
        v = Vocabulary.from_bank(ids,bank)
        self.assertFalse(v.table.requires_grad)
        a = torch.nn.functional.normalize(slots.detach().double(),dim=-1)
        b = torch.nn.functional.normalize(bank.detach().double(),dim=-1)
        full = a @ b.T
        wanted, pick = full.topk(2,dim=-1)
        prior = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("medium")
            with torch.autocast(device_type="cpu",dtype=torch.bfloat16), \
                    patch.object(v,"_best",wraps=v._best) as call:
                got, scores, near = v.search(slots,batch=4,atol=.1)
            self.assertEqual(call.call_count,9)
            self.assertEqual(torch.get_float32_matmul_precision(),"medium")
            with self.assertRaises(ValueError):
                v.search(torch.zeros(1,13))
            self.assertEqual(torch.get_float32_matmul_precision(),"medium")
        finally:
            torch.set_float32_matmul_precision(prior)
        self.assertEqual(got.dtype,torch.long)
        self.assertEqual(near.dtype,torch.long)
        self.assertEqual(scores.dtype,torch.float32)
        self.assertFalse(scores.requires_grad)
        self.assertTrue(torch.equal(got,ids[pick]))
        torch.testing.assert_close(scores,wanted.float(),rtol=0,atol=5.e-7)
        self.assertTrue(torch.equal(near,((wanted[...,:1]-full)<=.1).sum(-1)-1))
        self.assertTrue(torch.equal(v.search(bank)[0][:,0],ids))

    def test_multiple_table_blocks(self):
        # Equal winners straddle a normalization chunk boundary.
        vectors = torch.tensor([0.,1.]).repeat(2050,1)
        vectors[[0,2049]] = torch.tensor([1.,0.])
        v = Vocabulary.from_bank(torch.arange(len(vectors)),vectors)
        vectors.zero_()
        labels, _, near = v.search(torch.tensor([[1.,0.]]))
        self.assertEqual(labels.tolist(),[[0,2049]])
        self.assertEqual(near.tolist(),[1])

    def test_invalid(self):
        for ids in ([4,4],[-1,3],[1,2,3],[1.5,2.]):
            with self.assertRaises(ValueError):
                Vocabulary.from_bank(ids,torch.eye(2))
        for x in (torch.zeros(2,2),torch.full((2,2),torch.nan),torch.full((2,2),torch.inf)):
            with self.assertRaises(ValueError):
                Vocabulary.from_bank([1,2],x)
        v = Vocabulary.from_bank([2,3],torch.eye(2))
        for q in (torch.ones(1,4),torch.empty(0,2),torch.ones(1,2,dtype=torch.long),
                  torch.full((1,2),torch.nan),torch.zeros(1,2)):
            with self.assertRaises(ValueError):
                v.search(q)
        for kwargs in ({"batch":0},{"atol":-1},{"atol":float("nan")}):
            with self.assertRaises(ValueError):
                v.search(torch.eye(2),**kwargs)
