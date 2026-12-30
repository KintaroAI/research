"""F288. CPU controls on known text and synthetic packet arithmetic."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import audit288
import edit_panel as panel
import edit_scores as stats


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(os.environ.get('F257_CORPUS',Path.home()/'data/research/llm-fundamentals/exp_00257/001_corpus'))
        cls.ref,cls.test = panel.panel(cls.base)

    def test_complete_contexts(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            np.savez(out/'panel.npz',ref=self.ref,test=self.test,labels=panel.IX)
            audit288.check_panel(out,self.base)
        for data in (self.ref,self.test):
            family = data[panel.IX[:,0]>=3]
            _,counts = np.unique(family[:,2],return_counts=True)
            np.testing.assert_array_equal(counts,[512,512])

    def test_nuisance_and_recovery(self):
        stats.controls(self.ref,self.test)
        clean = stats.baseline(self.test,self.test)
        broken = self.test.copy()
        broken[panel.POSITIONS==3,3] = 0
        bad = stats.baseline(self.test,broken)
        self.assertTrue(stats.qualify(clean,clean))
        self.assertFalse(stats.qualify(clean,bad))
        result = stats.word_change(self.ref,self.test,self.ref,self.test,'Plain')
        self.assertEqual(result['copied_name'],1)
        self.assertEqual(result['copied_verb'],1)
        result = stats.word_change(self.ref,self.test,self.test[panel.OTHER[panel.REVERSE]],
                                   self.test,'Analogy')
        self.assertEqual(result['direction_dest']['estimate'],1)
        self.assertEqual(result['noun']['estimate'],0)

    def test_overlap_offset_and_final(self):
        with TemporaryDirectory() as folder:
            src = Path(folder)
            stream = np.concatenate((self.ref[41],np.zeros(3,dtype='<u2'),self.ref[41],self.test[-1]))
            stream.tofile(src/'train.bin')
            self.assertEqual(panel.overlap(src,self.ref,self.test,5),dict(reference=1,evaluation=1))
            self.assertEqual(audit288.matches(src,self.ref,self.test),dict(reference=1,evaluation=1))

    def test_pack(self):
        ids = np.arange(4096).reshape(512,2,4)
        raw = panel.pack(ids)
        self.assertEqual(raw.shape,(512,12))
        np.testing.assert_array_equal(panel.unpack(raw),ids)
        np.testing.assert_array_equal(audit288.integers(raw),ids)
        with self.assertRaises(AssertionError):
            panel.pack(ids+1)

    def test_projection(self):
        rng = np.random.default_rng(13)
        table = panel.unit(rng.normal(size=(4096,4,64)))
        ids = rng.integers(4096,size=(48,2,4))
        wire = panel.pack(ids)
        self.assertTrue(np.array_equal(panel.project(panel.values(wire,table),table),wire))
        for basis in [table,None]:
            x = rng.normal(size=(48,2,256))
            values = panel.values(panel.project(x,basis),basis)
            np.testing.assert_allclose(np.linalg.norm(values,axis=2),1,atol=.001)
        with self.assertRaises(AssertionError):
            panel.project(np.zeros((1,2,256)),None)

    def test_reversal_analogy_and_control(self):
        rng = np.random.default_rng(50)
        v = rng.normal(size=(panel.N,2,256))
        ops = panel.directions(v)
        for name,delta in audit288.meaning(v.reshape(panel.N,512)).items():
            np.testing.assert_allclose(ops[name].reshape(40,512),delta,atol=1.e-12)
        self.assertFalse(np.array_equal(ops['Swap'],ops['Position']))
        np.testing.assert_array_equal(ops['Direct'][:,:,::-1],ops['Inverse'])

    def test_translated_toy_alphabet(self):
        # Distinct, exactly transferable one-hot signals. Both signs and positions.
        letters = np.eye(256)[(np.arange(panel.N)//128)[:,None]+np.array([0,20])]
        wire = panel.project(letters,None)
        edited,_ = panel.edits(wire,wire,None,True)
        np.testing.assert_array_equal(edited['Direct'],wire[panel.REVERSE])
        np.testing.assert_array_equal(edited[panel.TRACE[0]],wire)
        np.testing.assert_array_equal(edited[panel.TRACE[-1]],wire[panel.REVERSE])
        self.assertFalse(np.array_equal(edited['t4'],wire))
        self.assertFalse(np.array_equal(edited['Analogy'],wire[panel.REVERSE]))

    def test_crossed_draws(self):
        rng = np.random.default_rng(56)
        y = rng.integers(-1,2,size=panel.N)
        audit288.interval(y,audit288.resample(),stats.interval(y))
        np.testing.assert_allclose(stats.interval(np.ones(panel.N))['ci95'],[1,1])


if __name__=='__main__':
    unittest.main()
