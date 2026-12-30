"""Offline copy guide checks. Set SUBWORD_BATCH or SUBWORD_DATA to add archive checks.

The optional F320 tests run with INCLUDE_DUAL=1. No models or accelerators needed.
"""
from base64 import b64decode
from contextlib import redirect_stderr
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import subword_copy_guide as guide


F314 = 'db0775326205317ccf5e7adc855777a3341dd918228b6d8a07f746eee47a0908'
F320 = '1909acee33a7e1980165e6166144e9d92278c2f142af382f3122ba0e4ae7e330'
BATCH = os.environ.get('SUBWORD_BATCH')
DATA = os.environ.get('SUBWORD_DATA')
DUAL = os.environ.get('INCLUDE_DUAL')=='1'


def unpack(data,fmt='<u2'):
    return np.frombuffer(b64decode(data,validate=True),dtype=fmt)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Document(HTMLParser):
    def __init__(self,page):
        super().__init__()
        self.ids,self.links = [],[]
        self.scripts = []
        self.in_data = False
        self.value = ''
        self.feed(page)

    def handle_starttag(self,tag,attrs):
        values = dict(attrs)
        if 'id' in values:
            self.ids.append(values['id'])
        self.links += [v for k,v in attrs if k in ('src','href')]
        if tag=='script':
            self.scripts.append(values)
            self.in_data = values.get('id')=='payload'

    def handle_endtag(self,tag):
        if tag=='script':
            self.in_data = False

    def handle_data(self,value):
        if self.in_data:
            self.value += value


class Checks(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)

    def test_pin_then_file_then_setup(self):
        settings = self.path/'setup.json'
        report = self.path/'verified.json'
        scores = self.path/'scores.json'
        settings.write_bytes(b'{"items":5}')
        report.write_text(json.dumps(dict(setup=digest(settings))))
        pin = digest(report)
        scores.write_bytes(report.read_bytes())
        self.assertEqual(guide.study(self.path,pin.upper())[1],dict(items=5))
        for bad in ('','0'*63,'z'*64,'0'*64):
            with self.assertRaises(ValueError):
                guide.study(self.path,bad)
        scores.write_bytes(report.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'verified'):
            guide.study(self.path,pin)
        scores.write_bytes(report.read_bytes())
        settings.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'Digest'):
            guide.study(self.path,pin)

    def test_archive_and_staging(self):
        root = self.path/'llm-fundamentals'
        p = root/'exp_00314'/'001_dose'
        self.assertEqual(guide.folder(self.path,None,314),p)
        self.assertEqual(guide.folder(root,None,314),p)
        self.assertEqual(guide.folder(None,self.path,320),self.path/'320'/'001_tworeaders')

    def test_reject_reserved_names_and_symlinks(self):
        target = self.path/'reports.html'
        target.write_bytes(b'preserve')
        (self.path/'copy.html').symlink_to(target)
        with redirect_stderr(StringIO()):
            for name in ('reports.html','INDEX.HTML','text.txt','copy.html'):
                with self.assertRaises(SystemExit):
                    guide.main(['--batch',str(self.path),'--pin',F314,'-o',str(self.path/name)])
        self.assertEqual(target.read_bytes(),b'preserve')

    def test_byte_order_offsets_and_bounds(self):
        a = np.zeros((2048,64),dtype='>u2')
        b = a.copy()
        b[0,0],b[1024,0],b[-1,-1] = 9999,513,257
        where,replacements = guide.edits(a,b)
        self.assertEqual(unpack(where,'<u4').tolist(),[0,65536,131071])
        self.assertEqual(unpack(replacements).tolist(),[9999,513,257])
        self.assertEqual(guide.edits(a,a),['',''])
        with self.assertRaises(ValueError):
            guide.edits(a,a.T)
        for broken in ([-1],[10000],[1.0],[True],[1,2]):
            with self.assertRaises(ValueError):
                guide.ids(np.asarray(broken),(1,),'test')

    def test_equal_margins_can_hide_swaps(self):
        a = np.array([True,True,False,False])
        self.assertEqual(guide.deltas(a,np.roll(a,1)),dict(base=2,correct=2,n=4,fixed=1,damaged=1))
        with self.assertRaises(ValueError):
            guide.deltas(a,a[:-1])
        with self.assertRaises(ValueError):
            guide.deltas(a,a.astype('uint8'))

    def test_recount_clean_and_donor_at_every_width(self):
        t = np.zeros((2,64),dtype='<u2')
        a = np.zeros((4,4,2,64),dtype='<u2')
        a[3,0,0,7] = 1
        a[0,2,0,16] = 2
        a[:,1] = 3
        levels = []
        for i in range(4):
            row = {k:dict(acc=1,exact=1) for k in ('clean','first','second')}
            row['shuffle'] = dict(acc=0,exact=0)
            levels.append(row)
        levels[0]['first'] = dict(acc=127/128,exact=15/16)
        levels[3]['clean'] = dict(acc=127/128,exact=.5)
        np.savez(self.path/'A.npz',ids=t,pred=a)
        info = dict(raw=digest(self.path/'A.npz'))
        with patch.object(guide,'ROWS',2):
            def read():
                return guide.transcription(self.path,'A',info,t,dict(report=dict(levels=levels)))
            pred,donor = read()
            np.testing.assert_array_equal(pred,a[:,0])
            self.assertFalse(donor.any())
            levels[0]['first']['exact'] = .5
            with self.assertRaisesRegex(ValueError,'accuracy'):
                read()
            t[1,63] = 4
            with self.assertRaisesRegex(ValueError,'Different clean'):
                read()

    def test_marker_order_and_omitted_extra_requests(self):
        # The final 22 requests must never influence the natural marker denominator.
        seen = np.array([1,3,4,6])
        primary = np.array([False,True,True,False])
        eligible = np.array([3,4,7])
        real = np.zeros((4,26),dtype='<u2')
        real[:,:4] = seen
        real[3,1] = 0
        old = np.zeros(26,dtype='<u2')
        old[2] = 4
        insert = np.arange(8,dtype='<u2')[:,None,None]*np.ones((8,4,8),dtype='<u2')
        insert[4,0,2] = 1
        np.savez(self.path/'A-markers.npz',natural=real,legacy=old,pred=insert)
        def facts(n,observed):
            return dict(observed=observed,ids=n,histogram=[0]*31+[1,n-1],
                        natural=[dict(width=8<<i,correct=observed-int(i==3)) for i in range(4)])
        marks = dict(all=facts(8,4),primary=facts(3,2))
        legacy = dict(all=dict(n=4,correct=1),primary=dict(n=2,correct=1))
        report = dict(markers=dict(A=digest(self.path/'A-markers.npz')),
                      arms=dict(A=dict(markers=marks,legacy=legacy)))
        with patch.multiple(guide,VOCAB=8,SEEN=4):
            def read():
                return guide.marker_bank(self.path,'A',report,seen,primary,eligible)
            packet,stats,hits,mask,_ = read()
            self.assertEqual(stats,dict(leaf=4,old=1,root=3,fresh=2))
            self.assertEqual(hits[4],31)
            self.assertEqual(unpack(packet['insert'],'u1').tolist(),[32,32,31,32])
            self.assertEqual(mask.tolist(),[False,False,True,False])
            self.assertEqual(unpack(packet['leaf']).tolist(),seen.tolist())
            marks['all']['observed'] = 26
            with self.assertRaisesRegex(ValueError,'insertion'):
                read()

    def test_only_shared_positions_checked(self):
        locations = np.r_[768*np.arange(588),64,768*2048]
        reads = np.zeros((4,2048,64),dtype='<u2')
        natural = np.zeros((4,590),dtype='<u2')
        natural[:,-2:] = 4
        guide.check_overlap(locations,reads,natural)
        reads[1,587,0] = 1
        with self.assertRaisesRegex(ValueError,'disagree'):
            guide.check_overlap(locations,reads,natural)
        with self.assertRaisesRegex(ValueError,'shared'):
            guide.check_overlap(locations[1:],reads,natural[:,1:])

    def test_dual_cutoffs_and_absolute_gate(self):
        baseline = dict(correct=130800,exact=1843)
        edge = dict(old=7418,fresh=5187,correct=130800-1310,exact=1843-102)
        self.assertTrue(all(guide.retention(edge,baseline,True).values()))
        for key,name in [('old','legacy'),('fresh','fresh'),('correct','tokens'),('exact','exact')]:
            before = dict(edge)
            before[key] -= 1
            flags = guide.retention(before,baseline,True)
            self.assertEqual([k for k,v in flags.items() if not v],[name])
        self.assertFalse(guide.retention(edge,baseline,False)['original'])

    def test_html_safe_offline_and_no_dual(self):
        record = dict(summary=dict(leaf=1,root=1,old=1,exact=1,correct=1,donor=1,losses=0,fresh=1))
        data = dict(models={k:record for k in ('Mean','Uniform','Four','Eight')},old=1,pins={'314':F314},
                    pieces=['</script><img src="external">'])
        page = guide.html(data)
        audit = Document(page)
        self.assertEqual(json.loads(audit.value),data)
        self.assertEqual(len(audit.scripts),2)
        self.assertEqual(len(audit.ids),len(set(audit.ids)))
        self.assertNotIn('dual',audit.ids)
        self.assertIn('index.html',audit.links)
        self.assertIn('reports.html#f314',audit.links)
        self.assertNotIn('reports.html#f320',audit.links)
        for link in audit.links:
            if link.startswith('#'):
                self.assertIn(link[1:],audit.ids)
            else:
                self.assertRegex(link,r'^(index\.html|reports\.html#f\d+)$')
        self.assertNotIn('src="external"',page)
        with patch.object(guide,'LIMIT',256):
            with self.assertRaises(ValueError):
                guide.html(data)


@unittest.skipUnless(BATCH or DATA,'set SUBWORD_BATCH or SUBWORD_DATA to verify saved reports')
class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = guide.collect(DATA,F314,F320 if DUAL else None,BATCH)
        cls.page = guide.html(cls.payload)
        cls.audit = Document(cls.page)

    def test_full_roundtrip(self):
        self.assertLess(len(self.page.encode()),2_000_000)
        self.assertEqual(json.loads(self.audit.value),self.payload)
        self.assertEqual(self.page,guide.html(self.payload))
        self.assertEqual(len(self.audit.ids),len(set(self.audit.ids)))
        self.assertEqual('reports.html#f320' in self.audit.links,DUAL)
        self.assertEqual('dual' in self.audit.ids,DUAL)
        self.assertEqual(len(self.payload['pieces']),10000)
        self.assertEqual(self.payload['old'],5849)
        for link in self.audit.links:
            if link.startswith('#'):
                self.assertIn(link[1:],self.audit.ids)
            else:
                self.assertRegex(link,r'^(index\.html|reports\.html#f\d+)$')

    def test_all_original_passages_with_sparse_errors(self):
        truth = unpack(self.payload['truth']).reshape(2048,64)
        exact = {}
        for key,record in self.payload['models'].items():
            folder = guide.folder(DATA,BATCH,guide.RUNS[key][0])
            with np.load(folder/(key+'.npz'),allow_pickle=False) as f:
                pred = f['pred'][3,0]
                np.testing.assert_array_equal(f['ids'],truth)
            where,sub = record['edits']
            clone = truth.copy().ravel()
            clone[unpack(where,'<u4')] = unpack(sub)
            np.testing.assert_array_equal(clone.reshape(truth.shape),pred)
            exact[key] = (truth==pred).all(1)
        self.assertEqual([int(x.sum()) for x in exact.values()],[1023,1169,1649,1843]+([1787] if DUAL else []))
        self.assertEqual(int((~exact['Mean']&exact['Eight']).sum()),842)
        self.assertEqual(int((exact['Mean']&~exact['Eight']).sum()),22)
        if DUAL:
            self.assertEqual(self.payload['changes']['text']['damaged'],159)
            self.assertEqual(self.payload['changes']['text']['fixed'],103)

    def test_first_occurrences_and_all_readers(self):
        markers = self.payload['markers']
        leaves = unpack(markers['leaves']).reshape(7808,8)
        first = unpack(markers['first'],'<u4')
        ids = leaves[np.arange(7808),first%8]
        self.assertEqual(int(((first%768<64)&(first//768<2048)).sum()),588)
        self.assertEqual(int((unpack(markers['frequency'],'<u4')<100).sum()),126)
        self.assertTrue(np.all(ids[1:]>ids[:-1]))
        self.assertEqual(int(unpack(markers['primary'],'u1').sum()),5239)
        stats = [m['summary'] for m in self.payload['models'].values()]
        self.assertEqual([s['old'] for s in stats],[33,38,31,36]+([7727] if DUAL else []))
        self.assertEqual([s['losses'] for s in stats],[813,274,0,0]+([0] if DUAL else []))
        if DUAL:
            self.assertTrue(all(self.payload['retention'].values()))
            self.assertEqual(self.payload['changes']['archive']['damaged'],2)
            self.assertEqual(self.payload['changes']['archive']['fixed'],1880)
            self.assertEqual(self.payload['changes']['old']['fixed'],7691)


if __name__=='__main__':
    unittest.main()
