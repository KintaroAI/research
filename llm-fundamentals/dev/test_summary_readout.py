"""CPU tests for F197 data alignment, diagnostics and interpretation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import summary_source as common
import summary_readout as work


class ReadoutTests(unittest.TestCase):
    def test_ends(self):
        x = np.random.default_rng(1971).integers(0,256,(5,128),dtype='u1')
        kept = x.copy()
        versions = dict(work.versions(x))
        self.assertEqual(set(versions),set(work.WORDS)|{'natural'})
        for phrase in work.WORDS:
            np.testing.assert_array_equal(versions[phrase][:,:120], x[:,:120])
            self.assertEqual(versions[phrase][:,-8:].tobytes(), phrase.encode()*5)
        np.testing.assert_array_equal(kept,x)

    def test_confusion(self):
        vals = lambda x: np.frombuffer(x.encode(),'u1').reshape(-1,8)
        s = work.summarize(vals('new dog.ned wog.ned dog.new wog.'),vals('new dog.'*4))
        self.assertEqual((s['byte'],s['exact'],s['complete'],s['n']),(.875,.25,1,4))
        self.assertEqual(s['slot_errors'],[0,0,2,0,2,0,0,0])

    def test_pointwise(self):
        a,b = work.probe(),work.probe()
        x = torch.randn(9,8,256)
        z = x.clone()
        z[:,3] += torch.randn_like(z[:,3])
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
        torch.testing.assert_close(a(x)[:,:3],a(z)[:,:3],rtol=0,atol=0)
        torch.testing.assert_close(a(x)[:,4:],a(z)[:,4:],rtol=0,atol=0)
        self.assertFalse(torch.equal(a(x)[:,3],a(z)[:,3]))

    def test_qualification(self):
        values = {w:dict(Raw=dict(exact=.95,byte=.99),Restored=dict(exact=.96),
                         Recipient=dict(exact=.33)) for w in ('natural',*work.WORDS)}
        self.assertEqual(work.decision(values)['decision'],'success')
        values['big cat.']['Restored']['exact'] = .74
        self.assertEqual(work.decision(values)['decision'],'negative')
        values['new dog.']['Raw']['exact'] = .72
        self.assertEqual(work.decision(values)['decision'],'inconclusive')

    def test_verify(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'x.npz'
            rows = dict(y=np.array([0,1,2],dtype='u1'))
            ref = common.persist(path,rows,False)
            self.assertEqual(ref,common.persist(path,rows,True))
            with self.assertRaises(AssertionError):
                common.persist(path,dict(y=rows['y'][::-1]),True)


if __name__=='__main__':
    unittest.main()
