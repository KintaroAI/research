"""Unit tests for the F324 guide. Set TREE_DATA and optional TREE_324_PATH / TREE_324_PIN for real checks."""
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

import numpy as np

if __package__:
    from . import deep_guide as g
else:
    import deep_guide as g

ROOT = os.environ.get('TREE_DATA')
PIN = os.environ.get('TREE_324_PIN',g.F324_SHA)
PATH = os.environ.get('TREE_324_PATH')


def recover(truth,record):
    packed,values = [b64decode(s,validate=True) for s in record]
    changed = np.unpackbits(np.frombuffer(packed,dtype='u1'),bitorder='little').astype(bool)
    taken = truth.copy().reshape(-1)
    taken[changed] = np.frombuffer(values,dtype='<u2')
    return taken.reshape(truth.shape)


def models():
    base = [100000,10,80000,20000,810,0]
    return {name:dict(counts=[base.copy() for _ in range(6)]) for name in g.MODELS}


class Document(HTMLParser):
    def __init__(self,text):
        super().__init__()
        self.ids = set()
        self.links = set()
        self.internal = set()
        self.scripts = 0
        self.reading = False
        self.data = ''
        self.feed(text)

    def handle_starttag(self,tag,attrs):
        values = dict(attrs)
        if 'id' in values:
            if values['id'] in self.ids:
                raise ValueError('Repeated HTML id')
            self.ids.add(values['id'])
        for k,a in attrs:
            if k in ('href','src'):
                if a.startswith('#'):
                    self.internal.add(a[1:])
                else:
                    self.links.add(a)
        if tag=='script':
            self.scripts += 1
            self.reading = values.get('id')=='payload'

    def handle_data(self,text):
        if self.reading:
            self.data += text

    def handle_endtag(self,tag):
        if tag=='script':
            self.reading = False


class Checks(unittest.TestCase):
    def test_integrity(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            setup = b'{}'
            contents = json.dumps(dict(setup=sha256(setup).hexdigest())).encode()
            pin = sha256(contents).hexdigest()
            (path/'verified.json').write_bytes(contents)
            (path/'scores.json').write_bytes(contents)
            (path/'setup.json').write_bytes(setup)
            self.assertEqual(g.read(path,pin.upper()),(json.loads(contents),{}))
            for bad in ('','abc',None,'x'*64,'0'*64):
                with self.assertRaises(ValueError):
                    g.read(path,bad)
            (path/'setup.json').write_bytes(setup+b' ')
            with self.assertRaisesRegex(ValueError,'digest'):
                g.read(path,pin)
            (path/'scores.json').write_bytes(contents+b' ')
            with self.assertRaisesRegex(ValueError,'Unverified'):
                g.read(path,pin)

    def test_values(self):
        truth = np.arange(16,dtype='i4').reshape(2,8)
        self.assertIs(g.ids(truth,(2,8)),truth)
        for bad in (truth.astype(float),truth-1,truth+10000,truth.T):
            with self.assertRaises(ValueError):
                g.ids(bad,(2,8))
        with self.assertRaises(ValueError):
            g.edits(truth[:,:7],truth[:,:7])

    def test_edits(self):
        truth = np.arange(2048).reshape(8,256)
        few = truth.copy()
        few[1::3,::5]=9981
        for case in (truth,(truth+1)%2048,few,truth[:,::-1]):
            np.testing.assert_array_equal(recover(truth,g.edits(truth,case)),case)
        expected = g.edits(np.array([0]*8),np.array([1,0,0,0,0,0,1,0]))
        self.assertEqual(b64decode(expected[0]),b'A')

    def test_nested_counts(self):
        truth = np.arange(512).reshape(2,256)
        pred = np.tile(truth,(6,1,1))
        pred[:,0,127:129]+=1
        common = truth<256
        levels = []
        for k,w in enumerate(g.SIZES):
            clean = dict(acc=510/512,exact=1-(2 if k<5 else 1)/(512//w),
                         block=.5,top100=254/256,tail=1.)
            levels.append(dict(size=w,packets=256//w,clean=clean))
        actual = g.compare(truth,pred,common,np.arange(512),levels)
        self.assertEqual(actual['counts'][4],[510,2,254,256,510,1])
        self.assertEqual(actual['counts'][5],[510,1,254,256,510,1])
        for i in range(6):
            np.testing.assert_array_equal(recover(truth,actual['edits'][i]),pred[i])
        levels[5]['clean']['tail'] = .5
        with self.assertRaisesRegex(ValueError,'tail'):
            g.compare(truth,pred,common,np.arange(512),levels)

    def test_claim(self):
        stats = models()
        for name in g.MODELS:
            stats[name]['counts'][3][0] = 130000
        stats['Random']['counts'][5][0] += 4096
        diff = {label+str(size):dict(estimate=0.) for size in g.SIZES for label in ('token','exact')}
        diff['token256'] = dict(estimate=1/32,ci95=[.025,.032])
        study = dict(paired=diff,checks=dict(gain=True,positive=True,retain=True,isolation=True),
                     arms=dict(Random=dict(levels=[dict(clean=dict(acc=.92),shuffle=dict(acc=.02))]*6)),
                     training={k:dict(reason='complete',steps=60000) for k in ('Plain','Random')},decision='success')
        self.assertTrue(g.results(study,stats)['success'])
        study['decision']='negative'
        with self.assertRaisesRegex(ValueError,'decision'):
            g.results(study,stats)
        study['decision']='success'
        study['training']['Random']['steps'] = 1000
        with self.assertRaisesRegex(ValueError,'complete'):
            g.results(study,stats)
        stats['Plain']['counts'][5][0] += 1
        with self.assertRaisesRegex(ValueError,'paired'):
            g.results(study,stats)

    def test_escaping(self):
        data = dict(models=models(),source='b'*64,interval=[-.03,0],gain=-.01,
                    vocab=['</script><script src="evil"></script>'],success=False)
        page = Document(g.html(data))
        self.assertEqual(page.links,{'index.html'})
        self.assertTrue(page.internal<=page.ids)
        self.assertEqual(page.scripts,2)
        self.assertEqual(json.loads(page.data),data)

    def test_paths(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            target = folder/'index.html'
            target.write_text('preserve')
            (folder/'copy.html').symlink_to(target)
            for bad in ('index.html','REPORTS.HTML','copy.html','data.bin'):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    g.main(['--data',str(folder),'--pin','0'*64,'-o',str(folder/bad)])
            self.assertEqual(target.read_text(),'preserve')

    @unittest.skipUnless(ROOT and PIN,'Set TREE_DATA to check recorded runs')
    def test_actual(self):
        data = g.collect(ROOT,PIN,PATH)
        doc = Document(g.html(data))
        self.assertEqual(data,json.loads(doc.data))
        self.assertEqual(len(data['vocab']),10000)
        self.assertEqual(data['follow']['source'],g.F335_SHA)
        self.assertIn('Multi',data['models'])
        self.assertEqual(data['budget']['source'],g.F343_SHA)
        self.assertEqual([len(x) for x in data['budget']['values'].values()],[5,5,4])
        self.assertIn('budget',doc.ids)
        self.assertIn('practice',doc.ids)
        self.assertEqual(data['practice']['source'],g.F346_SHA)
        base = g.collect(ROOT,PIN,PATH,False)
        self.assertEqual(set(data['models'])-set(base['models']),{'Multi'})
        self.assertNotIn('follow',base)
        truth = np.frombuffer(b64decode(data['truth']),dtype='<u2').reshape(512,256)
        self.assertEqual(len(np.unique(truth)),3930)
        self.assertEqual(data['models']['F279']['counts'][5][0],93379)
        self.assertEqual(data['models']['F279']['counts'][5][1],0)
        self.assertEqual(data['models']['F279']['counts'][4][1],2)
        self.assertIn('packed',doc.ids)
        self.assertEqual(data['storage']['source'],g.F357_SHA)
        self.assertEqual(len(data['storage']['rows']),16)
        self.assertEqual(data['storage']['short'],g.F367_SHA)
        self.assertEqual(len(data['storage']['effects']),2)
        self.assertIn('shorter',doc.ids)
        for item in data['storage']['rows'].values():
            predicted = recover(truth,item['edits'])
            self.assertLess(predicted.max(),10000)
            self.assertEqual(int((predicted==truth).sum()),item['correct'])
            self.assertEqual(int((predicted==truth).all(1).sum()),item['whole'])
        for model,records in data['models'].items():
            for width,counts,packed in zip(g.SIZES,records['counts'],records['edits'],strict=True):
                pred = recover(truth,packed)
                self.assertLess(pred.max(),10000)
                self.assertEqual(int((pred==truth).sum()),counts[0])
                self.assertEqual(int((pred==truth).all(1).sum()),counts[5])
                self.assertEqual(int((pred==truth).reshape(-1,width).all(1).sum()),counts[1])


if __name__=='__main__':
    unittest.main()
