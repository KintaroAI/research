"""F323. CPU checks of paired sampling, reference signs, address selection and gates."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import audit323
import subword_deploy as run


class Reopen(unittest.TestCase):
    def test_limits(self):
        run.check_limits()

    def test_pairs(self):
        rng = np.random.default_rng(183)
        outcomes = {r+s:dict(names=rng.integers(2,size=53).astype(float),bits=-rng.random(37))
                    for r in audit323.READERS for s in audit323.ROUTES}
        for name in run.REFERENCES:
            outcomes[name] = dict(names=np.zeros(53),bits=np.full(37,-2.))
        result = run.paired(outcomes)
        self.assertEqual(len(result),11)
        self.assertEqual(list(result['EightLocated-MeanLocated']),['names'])
        self.assertGreater(result['EightAll-Full']['bits']['estimate'],1)
        expected = audit323.comparisons(outcomes)
        audit323.check(result,expected)
        self.assertEqual(run.decision(result),audit323.verdict(expected))

    def test_no_label_in_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            arr = np.broadcast_to(np.arange(7,-1,-1),(1,3072,8))
            ranks = {s:arr for s in run.probe.SELECTORS}
            ranks['Both'] = arr[:,:,::-1]
            np.savez(path/'orders.npz',**ranks)
            a,b = [run.addresses(path,np.full(512,n)) for n in (0,64)]
            self.assertFalse(np.array_equal(a['Located'],b['Located']))
            for k in ('Recent','All','Both'):
                np.testing.assert_array_equal(a[k],b[k])
            self.assertEqual(a['Both'][0,0].tolist(),[0,1])

    def test_payload(self):
        original = np.arange(2*544).reshape(2,544)
        earlier,query = run.probe.parts(original)
        out = run.probe.assemble(earlier,original[:,-32:],np.array([[0,1],[6,7]]))
        self.assertEqual(out.shape,(2,160))
        np.testing.assert_array_equal(out[1],original[1,-160:])
        np.testing.assert_array_equal(out[:,-16:],query)
        with self.assertRaises(AssertionError):
            run.probe.assemble(earlier,original[:,-32:],np.zeros((2,2),int))


if __name__=='__main__':
    unittest.main()
