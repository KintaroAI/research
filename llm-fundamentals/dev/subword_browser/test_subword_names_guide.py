"""Portable rendering and optional F323 archive test."""
import json
import os
from pathlib import Path
import unittest

import subword_names_guide as guide


class Examples(unittest.TestCase):
    def test_page(self):
        payload = dict(report={r:{k:dict(count=120,bits=2.32) for k in guide.READERS}
                               for r in guide.ROUTES},cases=['</script>'])
        page = guide.page('<header></header>',payload)
        self.assertNotIn(b'DATA_HERE',page)
        self.assertNotIn(b'<!--ROWS-->',page)
        self.assertEqual(page.count(b'<td>120 '),16)
        self.assertEqual(page.count(b'</script>'),1)
        self.assertIn(b'\\u003c/script>',page)

    def test_signature(self):
        with self.assertRaises(ValueError):
            guide.check(False)

    @unittest.skipUnless(os.getenv('SUBWORD_NAMES'),'run with SUBWORD_NAMES pointing at the evidence root')
    def test_real(self):
        root = Path(os.environ['SUBWORD_NAMES'])
        studies = {}
        for i in (257,293,301,323):
            p, = (root/'llm-fundamentals'/f'exp_{i:05d}').glob('001_*')
            b = (p/'verified.json').read_bytes()
            studies[i] = dict(path=p,result=json.loads(b),digest=guide.sha256(b).hexdigest())
        data = guide.collect(root,studies)
        self.assertEqual(len(data['cases']),512)
        self.assertEqual(data['report']['All']['Exact']['count'],374)
        self.assertEqual(data['report']['All']['Mean']['count'],333)
        studies[293]['result']['raw']['examples'] = '123'
        with self.assertRaises(ValueError):
            guide.collect(root,studies)


if __name__=='__main__':
    unittest.main()
