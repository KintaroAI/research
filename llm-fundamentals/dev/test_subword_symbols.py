"""F306 tests. Synthetic dictionaries and packet bytes only."""
import unittest

import numpy as np

import audit306
import subword_symbols as study


def pack(ids):
    rows = ids.reshape(-1,ids.shape[-1])
    bits = ((rows[:,:,None]>>np.arange(12))&1).reshape(len(rows),-1)
    return np.packbits(bits,axis=1,bitorder='little')


def known():
    # Each field has four orthogonal vectors, also under four alternate IDs.
    # An ID in a different field is deliberately a tempting false positive.
    table = np.tile(np.eye(4,dtype='<f2'),(2,1024,1))
    ids = np.zeros((2,42,2,4,2),dtype='<u2')
    ids[0] = np.arange(4)[:,None]+np.array([0,4])
    return ids,table


def controls():
    ids,table = known()
    raw = study.split(ids,table)
    assert (study.vote(raw['Count'])[0]==np.eye(4)).all()
    np.testing.assert_array_equal(raw['Cosine'],raw['Same'])
    assert (raw['Different']==0).all()
    assert (study.vote(raw['Count'])[1]==.25).all()
    assert (study.vote(raw['Cosine'])[1]==.25).all()
    ids[0,:,1] = ids[0,:,1,:,::-1].copy()
    # Identical unordered bags of IDs. The two fields never match.
    other = study.split(ids,table)
    assert (other['Count'][0]==0).all() and (other['Same'][0]==0).all()
    assert (study.vote(other['Different'])[0]==np.eye(4)).all()
    np.testing.assert_array_equal(raw['Cosine'],other['Cosine'])
    np.testing.assert_array_equal(raw['Cosine'][0],other['Different'][0])
    ids[0,:,1] = ids[0,:,1,::-1].copy()
    reversed_scores = study.split(ids,table)['Cosine'][0]
    assert study.ranking(study.vote(reversed_scores))['estimate']==0.


def gallery(ids,table):
    blocks = table[np.arange(len(table)),ids].astype(float).reshape(2,42,2,4,-1)
    blocks /= np.linalg.norm(blocks,axis=-1,keepdims=True)
    before = blocks@blocks[:,:,::-1].swapaxes(-1,-2)
    prior = dict(full={k:study.ranking(study.vote(x)) for k,x in zip(study.PANELS,before,strict=True)})
    return before,prior


class Tests(unittest.TestCase):
    def test_known_controls(self):
        controls()

    def test_all_ids_and_field_order(self):
        rows = np.arange(4096)
        for n in (2,8,32):
            ids = (rows[:,None]+101*np.arange(n))%4096
            np.testing.assert_array_equal(study.unpack(pack(ids)),ids)
            np.testing.assert_array_equal(audit306.arithmetic(pack(ids)),ids)
        np.testing.assert_array_equal(study.unpack(np.array([[0xea,0xf9,0x3c]],'u1')),[[2538,975]])

    def test_denominator_kept_and_signed_contributions(self):
        table = np.array([[[3,0],[1,0]],[[0,4],[0,-12]]],dtype='<f2')
        ids = np.zeros((1,1,2,4,2),int)
        ids[:,:,1,:,1] = 1
        rec = study.split(ids,table)
        norm = 5*np.sqrt(153)
        np.testing.assert_allclose(rec['Same'],9/norm)
        np.testing.assert_allclose(rec['Different'],-48/norm)
        np.testing.assert_allclose(rec['Cosine'],-39/norm)
        study.relabel(rec,table)
        with self.assertRaises(AssertionError):
            study.split(ids,np.zeros_like(table))

    def test_ties_and_mean_votes(self):
        y = np.array([.9,.9-.99e-9,.9-1.01e-9,0.])
        np.testing.assert_array_equal(study.vote(y),[.5,.5,0,0])
        top = np.tile(np.eye(4),(42,2,1,1))
        result = study.ranking(np.stack((top,np.full_like(top,.25))))
        self.assertEqual(result['estimate'],.625)
        self.assertEqual(result['range'],[.25,1.])
        self.assertEqual(result['ties'],168.)
        self.assertEqual(result['ci95'],[.625,.625])
        with self.assertRaises(AssertionError):
            study.vote(np.array([np.nan,0,0,0]))

    def test_original_rank_must_replay(self):
        ids,book = known()
        before,prior = gallery(ids,book)
        with self.assertRaises(AssertionError):
            study.qualify(pack(ids),book,before[...,::-1],prior)
        prior['full']['intact']['directions'][0] = .5
        with self.assertRaises(AssertionError):
            study.qualify(pack(ids),book,before,prior)

    def test_decision_and_wire_collisions(self):
        ids,book = known()
        raw = study.split(ids,book)
        info = study.run(raw,book,repeats=4)
        self.assertTrue(info['passed']['Count'])
        self.assertFalse(info['passed']['Different'])
        shared = info['intact']['equal']
        self.assertEqual(shared['related']['perfect'],336)
        self.assertEqual(shared['unrelated']['perfect'],0)
        self.assertEqual(shared['duplicate_pairs'],4*84*83//2)
        self.assertEqual(info['neutral']['equal']['queries_perfect'],336)
        self.assertEqual(info['neutral']['equal']['duplicate_pairs'],336*335//2)
        self.assertGreater(info['paired']['over_neutral']['Count']['ci95'][0],0)

    def test_independent_recount(self):
        rng = np.random.default_rng(456)
        for fields in (2,8,32):
            ids = rng.integers(0,128,size=(2,42,2,4,fields),dtype='<u2')
            ids[0,::2,1,:,0] = ids[0,::2,0,:,0]
            book = rng.standard_normal((fields,4096,3)).astype('<f2')
            wire = pack(ids)
            baseline,prior = gallery(ids,book)
            raw,cfg = study.qualify(wire,book,baseline,prior)
            report = study.run(raw,book,repeats=3)
            audit306.check_arm(wire,book,baseline,raw,report,cfg,prior,repeats=3)
            raw['voteCount'][0,0,0,0,0] = .12345
            with self.assertRaises(AssertionError):
                audit306.check_arm(wire,book,baseline,raw,report,cfg,prior,repeats=3)

    def test_bootstrap_unit_is_gallery(self):
        ids = study.draws()
        self.assertEqual(ids.shape,(5000,42))
        np.testing.assert_array_equal(ids,audit306.BOOT)
        self.assertEqual(study.interval(np.arange(42)%2)['ci95'],[.5,.5])


if __name__=='__main__':
    unittest.main()
