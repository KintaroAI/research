"""F322 offline guide tests. Set SUBWORD_DATA or SUBWORD_BATCH for archive checks."""
from base64 import b64decode
from contextlib import redirect_stderr
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import subword_archive_guide as guide


PIN = '830307e8626930ea3f638ba6a152d41a4a1c1dbe84844af89916e536abdc4313'
BATCH = os.environ.get('SUBWORD_BATCH')
DATA = os.environ.get('SUBWORD_DATA')


def unpack(value,fmt):
    return np.frombuffer(b64decode(value,validate=True),dtype=fmt)


def recover(encoded,source=None):
    """Scalar decoder independent of both the vectorized packer and the browser."""
    if 'at' in encoded:
        arr = source.ravel().copy()
        positions = unpack(encoded['at'],'<u4')
        for pos,value in zip(positions,unpack(encoded['ids'],'<u2'),strict=True):
            arr[pos] = value
        return arr
    table = unpack(encoded['table'],'<u2')
    assert len(table)==len(set(table))==216
    stream = iter(b64decode(encoded['stream'],validate=True))
    values = []
    for b in stream:
        values.append(table[b] if b<216 else (b-216)*256+next(stream))
    return np.asarray(values,dtype=np.uint16)


class Page(HTMLParser):
    def __init__(self,html):
        super().__init__()
        self.links = []
        self.ids = []
        self.body = ''
        self.active = False
        self.scripts = 0
        self.feed(html)

    def handle_starttag(self,tag,attrs):
        values = dict(attrs)
        if 'id' in values:
            self.ids.append(values['id'])
        self.links.extend(v for k,v in attrs if k in ('href','src'))
        if tag=='script':
            self.scripts += 1
            self.active = values.get('id')=='payload'

    def handle_endtag(self,tag):
        if tag=='script':
            self.active = False

    def handle_data(self,data):
        if self.active:
            self.body += data


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_dense_stream_includes_all_ids(self):
        rng = np.random.default_rng(3004)
        values = rng.permutation(10000).astype(np.uint16)
        encoded = guide.encode(values)
        np.testing.assert_array_equal(recover(encoded),values)
        self.assertEqual(encoded,guide.encode(values))
        self.assertIn(255,b64decode(encoded['stream']))
        flat = np.repeat(np.array([0,9999,216],dtype=np.uint16),200)
        self.assertEqual(len(b64decode(guide.encode(flat)['stream'])),len(flat))
        np.testing.assert_array_equal(recover(guide.encode(flat)),flat)

    def test_sparse_offsets_above_uint16(self):
        truth = np.zeros((16384,8),dtype=np.uint16)
        result = truth.copy()
        result[0,0],result[8192,0],result[-1,-1] = 7,255,9999
        code = guide.encode(result,truth)
        self.assertEqual(unpack(code['at'],'<u4').tolist(),[0,65536,131071])
        np.testing.assert_array_equal(recover(code,truth),result.ravel())
        np.testing.assert_array_equal(recover(guide.encode(truth,truth),truth),truth.ravel())

    def test_bad_id_dtype_shape_and_reference(self):
        valid = np.array([0,2],dtype=np.uint16)
        for wrong in (np.array([10000,1],dtype=np.uint16),valid.astype(float),valid.astype(np.int64)):
            with self.assertRaises(ValueError):
                guide.encode(wrong)
            with self.assertRaises(ValueError):
                guide.valid_ids(wrong,(2,))
        with self.assertRaises(ValueError):
            guide.valid_ids(valid,(1,2))
        with self.assertRaises(ValueError):
            guide.encode(valid,valid.reshape(2,1))

    def test_paired_phrase_counts_and_direction(self):
        truth = np.array([[1,1],[2,2],[3,3],[4,4]],dtype=np.uint16)
        seen = np.array([False,False,True,True])
        baseline = truth.copy()
        baseline[0,1] = baseline[3,1] = 0
        now = truth.copy()
        now[1,1] = 0
        scores = guide.scores(truth,baseline,now,np.roll(now,2,axis=0),seen)
        self.assertEqual(scores['absent'],dict(n=2,tokens=3,exact=1,damaged=1,fixed=1,agreement=2,donor=0))
        self.assertEqual(scores['present'],dict(n=2,tokens=4,exact=2,damaged=0,fixed=1,agreement=3,donor=0))
        self.assertEqual(scores['all'],dict(n=4,tokens=7,exact=3,damaged=1,fixed=2,agreement=5,donor=0))
        with self.assertRaisesRegex(ValueError,'donor'):
            guide.scores(truth,baseline,now,np.roll(now,1,axis=0),seen)

    def test_file_checks_before_use(self):
        setup = self.path/'setup.json'
        result = self.path/'verified.json'
        scores = self.path/'scores.json'
        setup.write_bytes(b'{"device":"test"}')
        result.write_bytes(json.dumps(dict(setup=sha256(setup.read_bytes()).hexdigest())).encode())
        scores.write_bytes(result.read_bytes())
        pin = sha256(result.read_bytes()).hexdigest()
        self.assertEqual(guide.report(self.path,pin.upper())[1],dict(device='test'))
        for bad in ('x','x'*64,'0'*64):
            with self.assertRaises(ValueError):
                guide.report(self.path,bad)
        scores.write_bytes(result.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'scores'):
            guide.report(self.path,pin)
        scores.write_bytes(result.read_bytes())
        setup.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Hash mismatch'):
            guide.report(self.path,pin)

    def test_offline_links_and_escaping(self):
        data = dict(pin=PIN,views={w:{r:dict(absent=dict(n=8747,exact=50)) for r in guide.MODELS}
                                  for w in guide.MODELS},text='</script><img src="external">')
        page = Page(guide.html(data))
        self.assertEqual(json.loads(page.body),data)
        self.assertEqual(page.scripts,2)
        self.assertEqual(len(page.ids),len(set(page.ids)))
        self.assertIn('index.html',page.links)
        self.assertIn('reports.html#f322',page.links)
        for link in page.links:
            if link.startswith('#'):
                self.assertIn(link[1:],page.ids)
            else:
                self.assertRegex(link,r'^(index\.html|reports\.html#f\d+)$')
        with patch.object(guide,'LIMIT',256):
            with self.assertRaisesRegex(ValueError,'size limit'):
                guide.html(data)

    def test_paths_and_protected_outputs(self):
        self.assertEqual(guide.folder(None,self.path,322),self.path/'322'/'001_backread')
        self.assertEqual(guide.folder(self.path,None,322),
                         self.path/'llm-fundamentals'/'exp_00322'/'001_backread')
        home = self.path/'index.html'
        home.write_bytes(b'keep')
        (self.path/'archive.html').symlink_to(home)
        with redirect_stderr(StringIO()):
            for name in ('index.html','copy.html','reports.html','page.txt','archive.html'):
                with self.assertRaises(SystemExit):
                    guide.main(['--batch',str(self.path),'--pin',PIN,'-o',str(self.path/name)])
        self.assertEqual(home.read_bytes(),b'keep')


@unittest.skipUnless(BATCH or DATA,'set SUBWORD_BATCH or SUBWORD_DATA for archived F322 checks')
class LiveArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = guide.collect(DATA,PIN,BATCH)
        cls.truth = recover(cls.data['truth']).reshape(16384,8)
        cls.known = np.unpackbits(unpack(cls.data['present'],'u1'),bitorder='little').astype(bool)

    def test_roundtrip_all_readers_and_donors(self):
        folder = guide.folder(DATA,BATCH,322)
        for writer in guide.MODELS:
            with np.load(folder/(writer+'.npz'),allow_pickle=False) as f:
                for reader in guide.MODELS:
                    ids = recover(self.data['readings'][writer][reader],self.truth).reshape(self.truth.shape)
                    np.testing.assert_array_equal(ids,f[reader])
                    np.testing.assert_array_equal(np.roll(ids,8192,axis=0),f[reader+'_donor'])
        folder = guide.folder(DATA,BATCH,259)
        with np.load(folder/'Mean.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(self.truth,f['ids'])
        folder = guide.folder(DATA,BATCH,311)
        with np.load(folder/'membership.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(self.known,f['windows'])

    def test_matrix_orientation_and_featured_example(self):
        counts = self.data['views']
        self.assertEqual([[counts[w][r]['absent']['exact'] for w in guide.MODELS] for r in guide.MODELS],
                         [[8477,0,0],[0,8746,0],[8733,0,8745]])
        self.assertEqual(counts['Old']['Dual']['absent']['damaged'],2)
        self.assertEqual(counts['Old']['Dual']['absent']['fixed'],258)
        self.assertEqual(counts['Old']['Dual']['absent']['donor'],937)
        row = self.data['featured']-1
        self.assertFalse(self.known[row])
        def read(name):
            ids = recover(self.data['readings']['Old'][name],self.truth).reshape(self.truth.shape)
            return b''.join(bytes.fromhex(self.data['pieces'][i]) for i in ids[row])
        self.assertEqual(read('Old'),b' The slide went "wh Tom"')
        self.assertEqual(read('Dual'),b' The slide went "whoosh"')

    def test_deterministic_and_bounded(self):
        page = guide.html(self.data)
        self.assertEqual(page,guide.html(self.data))
        self.assertEqual(json.loads(Page(page).body),self.data)
        self.assertLess(len(page.encode()),1_750_000)


if __name__=='__main__':
    unittest.main()
