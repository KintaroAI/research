"""F352 synthetic paired-memory and refusal checks."""
import unittest

import numpy as np

import audit352
import storybank_index as index
import storybank_probe as probe

eq = np.testing.assert_array_equal


class StoryBank(unittest.TestCase):
    def test_paired_assignment(self):
        for flag in (True, False):
            expected = 256 if flag else 4096
            rng = np.random.default_rng(3522)
            for n,plan in probe.assignments(flag).items():
                labels, yes, no = probe.visibility(plan)
                bank, query = plan['bank'], plan['query'].ravel()
                eq(query[yes], np.arange(expected))
                eq(query[no], np.arange(expected))
                if not flag:
                    for a,b in zip((labels,yes,no),audit352.assigned(n,rng,plan),strict=True):
                        eq(a,b)
                eq(np.bincount(bank[bank < expected]), np.ones(expected))
                self.assertTrue((bank[:,0] >= expected//2).any() or flag)
                self.assertEqual(bank.shape[1], n)
                eq(labels[no], np.full(expected,-1))

    def test_gather(self):
        plan = probe.assignments(True)[384]
        rng = np.random.default_rng(100)
        picks = rng.integers(384, size=(2,256,4))
        output = probe.gather(plan, picks).reshape(2,256,4)
        for idx,bank in enumerate(plan['bank']):
            eq(output[idx], bank[picks[idx]])

    def test_duplicate_records_are_rejected(self):
        plan = probe.assignments(False)[384]
        plan['bank'][0,1] = plan['bank'][0,0]
        with self.assertRaises(AssertionError):
            probe.visibility(plan)

    def test_exact_width_and_budget(self):
        rng = np.random.default_rng(101)
        for n, parent in ((384,126),(6144,254)):
            bits = rng.integers(256, size=(n,48), dtype='u1')
            test = bits[9:25]
            for kind in index.TREES:
                tree = index.build(bits, kind)
                z = index.search(tree, bits, test)
                self.assertEqual(z[0].shape, (16,parent))
                self.assertEqual(z[1].shape, (16,48))
                if n == 384:
                    exact = index.search(tree, bits, test, 128)
                    eq(exact[2], index.exact(index.directions(bits), index.directions(test)))
                    eq(exact[2][:,0], np.arange(9,25))
                trace = {kind+'-'+k:v[None] for k,v in zip(
                    ('layout','summary','path','leaf'), (*tree,z[0],z[1]), strict=True)}
                result = audit352.audit_tree(trace,kind,0,index.directions(bits),index.directions(test))
                eq(z[2],result)

    def test_reordered_tie(self):
        addresses = np.array([[9,1,31,7,0,11]])
        scores = np.ones(addresses.shape)
        eq(index.top(scores, addresses), [[0,1,7,9]])
        eq(index.top(scores), [[0,1,2,3]])

    def test_lexical(self):
        rng = np.random.default_rng(103)
        records = rng.integers(8, size=(32,64))
        queries = rng.integers(8, size=(16,96))
        pieces = [b' Bob', b' hi', b' Bob', b' mo', b'...', b'AA', b'aA', b'AA']
        p = [index.grams(r,pieces) for r in records]
        expected = []
        for row in queries:
            q = index.grams(row,pieces)
            vals = [len(q & r)/len(q | r) for r in p]
            expected.append(np.argsort(-np.asarray(vals),kind='stable')[:4])
        eq(index.triples(index.inverted(records,pieces),queries,pieces),expected)
        eq(audit352.triples(records,queries,pieces),expected)

    def test_price_tie_and_guard(self):
        z = np.ones((4,4,96))
        ref = np.ones((4,64))
        z[0,3,0] = .5
        z[1,1,32:] = .75
        z[2,2,32:] = .875
        z[3,2,32:] = .9
        choice = index.price(z,ref,256)
        eq(choice['rank'], [3,1,2,2])
        eq(choice['accepted'], [False,True,False,False])
        audit352.refusal(z,ref,256,choice)
        eq(index.price(z,ref,6144)['accepted'],[False,True,False,False])

    def test_refusal_never_counts_as_success(self):
        auth = np.array([0,-1,2,1])
        addresses = np.tile(np.arange(4), (4,1))
        choice = dict(rank=np.array([1,0,2,1]), accepted=np.array([True,False,False,True]),
                      gain=np.array([20.,0.,0.,13.]))
        costs = np.ones((4,32))
        result = probe.outcomes(auth,addresses,choice,costs,2*costs,3*costs)
        eq(result['found'], [True,False,True,True])
        eq(result['after'], [False,False,True,True])
        eq(result['correct'], [False,False,False,True])
        eq(result['Guard'], [2.,3.,3.,2.])

    def test_strict_edges(self):
        self.assertEqual(probe.checks(), 6)


if __name__ == '__main__':
    unittest.main()
