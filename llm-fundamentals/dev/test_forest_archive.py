"""CPU tests of F237 archival writes and address semantics."""
from collections import defaultdict
from types import SimpleNamespace
import unittest

import torch
import numpy as np
from forest_archive import summary
import audit237
from forest_cache import B, Store, Stream
from forest_store import Archive
from story_normalized import Reader


def fixture(blocks, *, same=False):
    raw = torch.randn(4,blocks*B,4,2,64)
    if same:
        raw.fill_(7)
    stream = SimpleNamespace(blocks=blocks, layers=[Store(w,blocks,raw) for w in (1,1,1,4)])
    bank = Archive(stream)
    bank.begin()
    for j in range(blocks):
        for i,c in enumerate(stream.layers):
            c.begin(True)
            slot = c.pages.live[j+1][0]
            c.kv[slot].copy_(raw[i,j*B:(j+1)*B])
    bank.seal()
    return stream,bank,raw


class TestArchive(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(237)

    @torch.inference_mode()
    def test_native(self):
        # Fourteen blocks retire at least eight leaves in every layer.
        model = Reader('Dense').eval()
        x = torch.randint(256,(14*B,))
        stream = Stream(model,'Recent',len(x))
        bank = Archive(stream)
        stream.reset(x)
        base = stream.stream(save=True)
        z,original,q = audit237.observe(model,x)
        self.assertTrue(torch.equal(base,z))
        stream.reset(x)
        bank.begin()
        archived = stream.stream(save=True)
        bank.seal()
        self.assertTrue(torch.equal(base,archived))
        obs = defaultdict(list)
        audit237.inspect(bank,original,q,obs)
        self.assertEqual(max(obs['leaves']),0)
        self.assertLess(max(obs['parents']),1.e-5)
        self.assertLess(max(obs['full']),1.e-4)
        self.assertGreater(min(obs['damage']),.001)

    def test_deep(self):
        _,bank,raw = fixture(64)
        self.assertEqual(len(bank.live),35)
        self.assertEqual(len(bank.stored),442)
        obs = defaultdict(list)
        metrics = audit237.inspect(bank,raw,torch.randn(1,4,1,64),obs)
        self.assertEqual(metrics['stored_leaves'],236)
        self.assertEqual(len(obs['parents']),221)
        self.assertEqual(len(obs['paths']),256)
        out = torch.empty(10,*bank.shape)
        path = bank.open_path(3,7,out)
        self.assertEqual(len(path),10)
        self.assertTrue(torch.equal(out[-1],raw[3,7*B:8*B]))
        for i in range(6):
            self.assertEqual(bank.open_path(3,7,out,i),path[:2*i])

    def test_latency_accounting(self):
        _,archived = audit237.expected(64)
        leaves = sorted(k for k in archived if k[1]+1==k[2])
        np.random.default_rng(237).shuffle(leaves)
        final = [k for k in leaves if k[0]==3]
        timings = dict(leaf_keys=leaves,path_keys=final,
                       path_pages=[10 if k[1]<32 else 8 if k[1]<48 else 6 for k in final],
                       us={k:[1.+i/10 for i in range(n)] for k,n in
                           [('pair',221),('leaf',236),('path',56),('gather',64),('read',64)]},
                       trials=[dict(arm=a,seconds=2. if a=='Active' else 2.04)
                               for a in ['Active','Archive','Archive','Active']*3])
        timings['summary'] = summary(timings)
        audit237.verify_timings(timings)
        self.assertFalse(timings['summary']['cheap'])
        timings['path_pages'][0] += 1
        with self.assertRaises(AssertionError):
            audit237.verify_timings(timings)

    def test_invalid(self):
        stream,bank,raw = fixture(16)
        out = torch.empty(bank.shape)
        with self.assertRaises(ValueError):
            bank.interval(0,-1,B,out)
        with self.assertRaises(KeyError):
            bank.fetch((0,1,4),out)
        with self.assertRaises(ValueError):
            bank.open_path(0,0,out[:0])
        with self.assertRaises(ValueError):
            bank.open_path(0,0,out,-1)
        with self.assertRaises(RuntimeError):
            bank.begin()
        stream.layers[0].reset()
        with self.assertRaises(RuntimeError):
            bank.fetch((0,0,1),out)

    def test_duplicate_addresses_survive(self):
        _,bank,_ = fixture(16,same=True)
        a,b = (0,0,1),(0,1,2)
        self.assertNotEqual(bank.stored[a],bank.stored[b])
        out = torch.empty(bank.shape)
        self.assertTrue(torch.equal(bank.fetch(a,out),bank.fetch(b,out.clone())))

    def test_wrong_wiring(self):
        _,bank,raw = fixture(16)
        a,b = (0,0,1),(0,1,2)
        bank.stored[a],bank.stored[b] = bank.stored[b],bank.stored[a]
        with self.assertRaises(AssertionError):
            audit237.inspect(bank,raw,torch.randn(1,4,1,64),defaultdict(list))


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
