"""Checks for coordinate relabeling and causal agreement in F117."""
import unittest

import numpy as np
import torch

from shared_spelling import translate, maps, te, read_through
from spelling_score import agree, adaptive, MARK, GROUPS, scores, LOG, gates


class TestSpelling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        te.configure()

    def test_alphabet(self):
        table = translate(dict(permutation=MARK,accepted=True))
        self.assertEqual(bytes(table[list(b'word ink')]),b'wird onk')
        np.testing.assert_array_equal(table[table],np.arange(256))
        np.testing.assert_array_equal(translate(dict(accepted=False)),np.arange(256))
        with self.assertRaises(AssertionError):
            translate(dict(permutation=[0]*27,accepted=True))

    def test_coordinates_equal_reordered_tied_embedding(self):
        table = translate(dict(permutation=MARK,accepted=True))
        raw = np.random.default_rng(234).choice(list(maps.SYMBOLS),129)
        model = te.Model(200,0,37).eval()
        kept = te.model_hash(model)
        with torch.no_grad():
            x = read_through(([model],[],[]),torch.tensor(table[raw],dtype=torch.long))
            y = maps.bs.losses(maps.translated(model,MARK,False),torch.tensor(raw[None])).numpy()
        np.testing.assert_allclose(x,y,atol=3e-6)
        self.assertEqual(te.model_hash(model),kept)

    def test_locked_and_rejected(self):
        raw = np.zeros(128*160)
        eye = torch.eye(27)
        inputs = {str(k):dict(mapping=eye[MARK]) for k in maps.READS}
        self.assertTrue(maps.choose_lock(inputs,raw,raw)['accepted'])
        inputs['128'] = dict(mapping=eye)
        self.assertFalse(maps.choose_lock(inputs,raw,raw)['accepted'])
        inputs = {str(k):dict(mapping=eye) for k in maps.READS}
        self.assertFalse(maps.choose_lock(inputs,raw+.05,raw)['accepted'])

    def test_marginal_and_costs(self):
        raw = np.random.default_rng(13).random((2,128))+.1
        prior = np.array([2,4])
        for n in (2,3):
            parts = [raw]*n
            observed = adaptive(parts)
            np.testing.assert_allclose(observed,raw[:,32:].mean(axis=1)/LOG)
            x,full,fast = agree(parts,prior)
            np.testing.assert_allclose(x,observed)
            np.testing.assert_array_equal(full,fast)
            np.testing.assert_array_equal(full,32*(prior+n-1)+96*n)

    def test_late_reversal_and_crossing_target(self):
        a = np.zeros((1,128))
        b = a.copy()
        d = a.copy()
        b[0,0] = 1
        a[0,32] = d[0,32] = 9*LOG
        # B leads by nine bits but did not win the prefix.
        b[0,33] = 18*LOG
        d[0,33] = 10*LOG
        # Now A leads by nine bits for the first time. It should commit.
        a[0,34:] = 2
        score,_,fast = agree([a,b,d],np.array([2]))
        expected = -np.log2((2**-9 + 2**-18 + 2**-19)/3) + 94*2/LOG
        self.assertAlmostEqual(score[0]*96,expected)
        self.assertEqual(int(fast[0]),32*4+96+2*2)

    def test_relative_costs_before_and_after(self):
        old = np.ones((15,128))
        first = old*2
        other = old[:10]*3
        s = scores(old,first,other,5,{'early':slice(5),'all':slice(None)})
        self.assertIsNone(s['early']['pair'])
        self.assertAlmostEqual(s['all']['second'],3/LOG)
        self.assertAlmostEqual(s['all']['pair'],2/LOG+1/96)

    def test_endpoints_must_cover_both_spellings(self):
        def probe():
            return {k:dict(adaptive=2.,original=2.,targets=20,fast=18,agree=2.) for k in GROUPS}
        def arm():
            return dict(probes={k:probe() for k in (0,1,2)},
                        online={k:dict(adaptive=2.) for k in ('change','return','back')})
        arms = {k:arm() for k in ('Shared','Winner','Duplicate','Frozen')}
        s = arms['Shared']['probes']
        s[0]['Hio']['adaptive'] = 2.1
        data = dict(arms=arms,name='Late',lock=dict(accepted=True,permutation=MARK))
        self.assertTrue(gates(data)['passed'])
        self.assertTrue(gates(data)['cheap'])
        s[2]['Hio']['adaptive'] = 2.031
        self.assertFalse(gates(data)['passed'])
        s[2]['Hio']['agree'] = 2.05
        self.assertFalse(gates(data)['cheap'])


if __name__=='__main__':
    unittest.main()
