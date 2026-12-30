"""Synthetic CPU tests. No study files, models, network or browser required."""
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import subword_branch_guide as g


class InputTests(unittest.TestCase):
    def test_locations(self):
        root = Path('/published')
        expected = root/'llm-fundamentals'/'exp_00307'/'001_descent'
        self.assertEqual(g.folder(root, None, 307), expected)
        self.assertEqual(g.folder(root/'llm-fundamentals', None, 307), expected)
        self.assertEqual(g.folder(None, root, 303), root/'303'/'001_samepacket')

    def test_digest(self):
        with TemporaryDirectory() as root:
            f = Path(root)/'verified.json'
            f.write_bytes(b'null')
            expected = sha256(b'null').hexdigest()
            self.assertEqual(g.pin_file(f, expected), f)
            with self.assertRaisesRegex(ValueError, 'lowercase'):
                g.pin_file(f, expected.upper())
            f.write_bytes(b'null\n')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                g.pin_file(f, expected)

    @staticmethod
    def run_files(batch, n, setup):
        d = g.folder(None, batch, n)
        d.mkdir(parents=True, exist_ok=True)
        data = json.dumps(setup).encode()
        report = json.dumps({'setup':sha256(data).hexdigest()}).encode()
        (d/'setup.json').write_bytes(data)
        for field in ('scores', 'verified'):
            (d/(field+'.json')).write_bytes(report)
        return sha256(report).hexdigest()

    def test_audit_chain_and_preflight(self):
        with TemporaryDirectory() as batch:
            one = lambda n,record: self.run_files(batch, n, record)
            parent = {'f257':one(257, {}), 'f263':'frozen', 'f284':'next', 'f289':'both',
                      'frozen':{m:m.lower() for m in g.MODELS}}
            parent['f290'] = one(290, {'f257':parent['f257']})
            parent['f303'] = one(303, parent)
            parent['observations'] = [
                dict(group=k, count=v, value=0) for k,v in
                dict(prior=6, orders=2016, known=4, stored=3, branches=3, erasure=3).items()
            ]
            pin = one(307, parent)
            self.assertEqual(g.load(None, batch, pin)[-1][303], parent['f303'])
            parent['observations'][1]['count'] -= 1
            with self.assertRaisesRegex(ValueError, 'orders'):
                g.load(None, batch, one(307, parent))
            parent['observations'][1]['count'] += 1
            parent['frozen']['Next'] = 'other'
            with self.assertRaisesRegex(ValueError, 'Model changed'):
                g.load(None, batch, one(307, parent))
            pin = one(307, parent)
            (g.folder(None,batch,307)/'scores.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'not verified'):
                g.load(None,batch,pin)

    def test_markup_is_inert(self):
        attack = '</script><script>x=1</script>\u2028&\u2029'
        data = {'name':attack}
        encoded = g.safe_json(data)
        self.assertEqual(json.loads(encoded), data)
        self.assertFalse(any(x in encoded for x in ('<','>','&','\u2028','\u2029')))
        self.assertNotIn('innerHTML', g.SCRIPT)
        self.assertNotIn('eval(', g.SCRIPT)
        with self.assertRaises(ValueError):
            g.safe_json(float('nan'))

    def test_ids(self):
        g.check_ids(np.array([[0,9999]],dtype='i4'),(1,2))
        for damaged in ([-1,0],[0.,1.],[0,10000],[1]):
            with self.assertRaisesRegex(ValueError,'ID array'):
                g.check_ids(np.array([damaged]),(1,2))

    def test_byte_order(self):
        x = np.array([0x0102,0x0a0b], dtype='>u2')
        self.assertEqual(b64decode(g.pack(x, '<u2')),bytes.fromhex('02010b0a'))
        y = np.array([.35,.55,-.66,1.], dtype='>f8')
        np.testing.assert_array_equal(np.frombuffer(b64decode(g.pack(y[::-1],'<f8')), '<f8'), y[::-1])


class SearchTests(unittest.TestCase):
    def test_centered_unit_directions(self):
        x = np.zeros((2,512),dtype='<f2')
        x[0,:2] = 4,4
        x[1,:2] = 1,-1
        center = np.zeros(512)
        center[0] = 1
        y = g.unit(x.view('u1'),center)
        np.testing.assert_allclose(y[:,:2],[[.6,.8],[0,-1]])
        self.assertEqual(np.count_nonzero(y[:,2:]),0)
        x[1,1] = 0
        with self.assertRaisesRegex(ValueError,'centered'):
            g.unit(x.view('u1'),center)

    def test_close_ties(self):
        np.testing.assert_array_equal(g.votes(np.array([1.,1.-1e-10,1.-2e-9])),[.5,.5,0])
        np.testing.assert_array_equal(g.votes(np.array([-.5,-.2,-.6])),[0,1,0])

    def test_permutations_and_early_choice(self):
        target = np.arange(336)%4
        leaf = (target[:,None,None] == g.ORDER[None,:,:]).astype(float)
        half = leaf.reshape(336,24,2,2).sum(-1)
        saved = np.eye(4)[target]
        actual, hop = g.routing(half,leaf,1.-leaf,saved)
        for name in ('Stored','Expanded','Greedy','Told'):
            np.testing.assert_array_equal(actual[name],1.)
        np.testing.assert_array_equal(actual['Uniform'],.25)
        np.testing.assert_array_equal(actual['RandomHalf'],.5)
        np.testing.assert_array_equal(actual['Retyped'],0.)
        np.testing.assert_array_equal(hop,1.)
        bad, hop = g.routing(1.-half,leaf,leaf,1.-saved)
        np.testing.assert_array_equal(bad['Greedy'],0.)
        np.testing.assert_array_equal(bad['Stored'],0.)
        np.testing.assert_array_equal(bad['Expanded'],1.)
        np.testing.assert_array_equal(hop,0.)
        split, hop = g.routing(half*0,leaf*0,leaf*0,saved*0)
        np.testing.assert_array_equal(hop,.5)
        np.testing.assert_array_equal(split['Greedy'],.25)
        np.testing.assert_array_equal(split['Expanded'],.25)
        np.testing.assert_array_equal(split['Told'],.5)

    def test_each_set_recounted(self):
        x = np.zeros((336,24))
        x[:8] = 1.
        rec = dict(episodes=[1.]+[0.]*41, estimate=1/42)
        self.assertAlmostEqual(g.check_episodes(x,rec,'paired'),1/42)
        with self.assertRaisesRegex(ValueError,'paired'):
            g.check_episodes(np.roll(x,8,axis=0),rec,'paired')
        with self.assertRaisesRegex(ValueError,'panel shape'):
            g.check_episodes(x[:,:23],rec,'missing order')


if __name__ == '__main__':
    unittest.main()
