"""No model loads. Set SUBWORD_BATCH=/tmp/subtree-1230 to include the archive checks."""
import base64
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_edit_guide as guide


class TestGuide(unittest.TestCase):
    def test_checked_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'setup.json').write_text('{}')
            old = {'setup':guide.digest(root/'setup.json')}
            for name in ('scores','verified'):
                (root/f'{name}.json').write_text(json.dumps(old))
            pin = guide.digest(root/'verified.json')
            self.assertEqual(guide.signed(root,pin),(old,{}))
            with self.assertRaisesRegex(ValueError,'digest'):
                guide.signed(root,'0'*64)
            (root/'setup.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'digest'):
                guide.signed(root,pin)
            (root/'scores.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'Unverified'):
                guide.signed(root,pin)
            (root/'panel.npz').write_bytes(b'0')
            with self.assertRaisesRegex(ValueError,'digest'):
                guide.arrays(root,{'raw':{'panel':'b'*64}},'panel')

    def test_inert_inline_values(self):
        source = {'pins':{str(n):h for n,h in guide.PINS.items()},'vocab':['</script><div>','\u2028','☃','&','__MAIN__']}
        raw = guide.encode(source)
        self.assertNotIn('<',raw)
        self.assertEqual(json.loads(raw),source)
        out = guide.html(source,'index-v1.html')
        self.assertEqual(out.count('</script>'),2)
        self.assertIn("default-src 'none'",out)
        self.assertNotIn('.innerHTML',out)
        self.assertNotIn('fetch(',out)
        for bad in ('https://example.org','//host/a.html','../one.html','javascript:bad.html','" onload="x.html'):
            with self.assertRaises(ValueError):
                guide.html(source,bad)

    def test_serialization(self):
        x = np.array([[1,255],[256,9999]],dtype='>u2')
        guide.check_ids(x,(2,2))
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(guide.packed(x)),dtype='<u2'),x.ravel())
        for invalid in (x+1,x.astype('f4'),np.array([0,-1,2,3])):
            with self.assertRaises(ValueError):
                guide.check_ids(invalid,(2,2))


@unittest.skipUnless(os.getenv('SUBWORD_BATCH'),'Set SUBWORD_BATCH to check the saved runs')
class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ['SUBWORD_BATCH'])
        cls.data = guide.collect(cls.root,True)

    def test_interpolation(self):
        data = self.data
        rows = data['edits']['arms']['F263Mean']['policies']
        def phrase(key,i=0):
            ids = np.frombuffer(base64.b64decode(rows[key]['ids']),dtype='<u2').reshape(-1,8)
            return ''.join(data['vocab'][x] for x in ids[i])
        self.assertEqual([phrase(k).split()[3] for k in guide.STEPS],
                         'dog dog dog bird girl park cat cat cat'.split())
        self.assertEqual(phrase('Analogy'),' Max found a house in the woods.')
        self.assertEqual(phrase('Direct',2328),' Alex found his friend in the woods.')
        self.assertTrue(phrase('Plain',32).startswith(' finally'))
        self.assertEqual(rows['Direct']['noun'],2552)
        self.assertEqual(rows['Direct']['exact'],2229)

    def test_losses(self):
        info = self.data['integrity']
        self.assertEqual(info['comparisons']['Mean']['bands']['primary'],
                         dict(lost=810,gained=0,confirmed=763,represented=776))
        self.assertEqual(info['arms']['F263Mean']['group']['primary']['observed'],5239)
        ids = np.array(info['targets'][7808:])
        self.assertEqual([int((ids==k).sum()) for k in guide.KATE],[19,3])
        for name, a in info['arms'].items():
            y = np.frombuffer(base64.b64decode(a['natural']),dtype='<u2').reshape(-1,7830)[:,7808:]
            np.testing.assert_array_equal(y==ids,np.full_like(y,name.startswith('F259'),dtype=bool))

    def test_repair(self):
        folder = self.root/'295'/guide.RUNS[295]
        if not (folder/'verified.json').is_file():
            self.skipTest('F295 optional')
        study,_ = guide.signed(folder,guide.REPAIR_PIN)
        data = guide.repairs(folder,study,self.data['integrity'])
        self.assertEqual(data['examples'],dict(rescued=6846,damaged=6471))
        full = data['arms']['Mean']['OldBoth']['leaf']
        self.assertEqual((full[0]['n'],full[0]['fixed'],full[1]['damaged']),(870,0,4348))


if __name__=='__main__':
    unittest.main()
