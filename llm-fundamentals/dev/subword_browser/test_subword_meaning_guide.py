"""Builder checks with synthetic data and optional open records.

Set SUBWORD_BATCH=/tmp/subtree-1230 or SUBWORD_DATA=~/data/research to check
all candidate lookups against F285 and F290 as well.
"""
from base64 import b64decode
from html.parser import HTMLParser
from io import StringIO
from contextlib import redirect_stderr
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import subword_meaning_guide as guide


def unpack(blob,kind,shape):
    return np.frombuffer(b64decode(blob,validate=True),kind).reshape(shape)


def matrix(item):
    values = unpack(item['matrix'],'<f8',(-1,4,4))
    if 'rows' in item:
        values = values[unpack(item['rows'],'<u2',(-1,))]
    return values


class Tags(HTMLParser):
    def __init__(self,html):
        super().__init__()
        self.ids,self.links,self.external = [],[],[]
        self.feed(html)
        self.close()

    def handle_starttag(self,tag,attrs):
        dct = dict(attrs)
        if 'id' in dct:
            self.ids.append(dct['id'])
        if 'src' in dct or 'srcset' in dct:
            self.external.append(dct)
        if 'href' in dct:
            self.links.append(dct['href'])


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.where = {n:guide.folder(None,self.root,n,{}) for n in guide.RUNS}

    def record(self,n,setup,**report):
        path = self.where[n]
        path.mkdir(parents=True,exist_ok=True)
        (path/'setup.json').write_text(json.dumps(setup))
        payload = dict(setup=guide.digest(path/'setup.json'),**report)
        for k in ('scores','verified'):
            (path/(k+'.json')).write_text(json.dumps(payload))
        return guide.digest(path/'verified.json')

    def test_partial_reports(self):
        root = self.where[290]
        root.mkdir(parents=True)
        (root/'scores.json').write_text('{"leaked":"Do not publish"}')
        page = guide.collect(batch=self.root)
        self.assertEqual(page['studies'],{})
        html = guide.html(page,self.root)
        self.assertNotIn('Do not publish',html)
        self.assertIn('Awaiting verification',html)
        self.assertNotIn('id="a-method"',html)
        self.assertNotIn('id="h-method"',html)
        self.assertEqual(Tags(html).links.count('index.html'),2)
        with self.assertRaisesRegex(ValueError,'Missing verified runs'):
            guide.collect(batch=self.root,required=[290])
        missing = self.root/'missing.html'
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            guide.main(['--batch',str(self.root),'--complete','-o',str(missing)])
        self.assertFalse(missing.exists())

    def test_path_and_cli(self):
        root = self.root/'llm-fundamentals'
        self.assertEqual(guide.folder(self.root,None,290,{}),root/'exp_00290/001_neighbors')
        self.assertEqual(guide.folder(root,None,285,{}),root/'exp_00285/001_handoff')
        self.assertEqual(guide.folder(None,None,257,{257:'a'}),Path('a'))
        self.assertEqual(guide.assigned(['F285=a','290=b']),{285:'a',290:'b'})
        for argv in [['285=a','F285=b'],['290='],['123=x']]:
            with self.assertRaises(ValueError):
                guide.assigned(argv)
        with self.assertRaises(ValueError):
            guide.assigned(['257=no'],pin=True)
        index = self.root/'index.html'
        index.write_text('main guide')
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            guide.main(['--batch',str(self.root),'-o',str(index)])
        self.assertEqual(index.read_text(),'main guide')
        target = self.root/'nested/meaning.html'
        guide.main(['--batch',str(self.root),'-o',str(target)])
        self.assertTrue(target.read_text().startswith('<!doctype html>'))

    def test_hash_chain(self):
        pin = self.record(285,dict(f257=guide.PINS[257],f263='A',f283='B',f284='C'))
        reload = lambda: guide.collect(batch=self.root,pins={285:pin},examples=False)
        with self.assertRaisesRegex(ValueError,'digest differs from pin'):
            guide.collect(batch=self.root)
        page = reload()
        file = self.where[285]/'x.npz'
        self.assertIsNone(guide.bound(page,285,'x.npz','4'))
        file.write_bytes(b'example data')
        sha = guide.digest(file)
        self.assertEqual(guide.bound(page,285,'x.npz',sha),file)
        file.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            guide.bound(page,285,'x.npz',sha)
        data = self.where[285]/'scores.json'
        data.write_text('other')
        with self.assertRaisesRegex(ValueError,'scores differ'):
            reload()
        data.write_bytes((self.where[285]/'verified.json').read_bytes())
        (self.where[285]/'setup.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'setup mismatch'):
            reload()

    def test_mismatched_dependencies(self):
        setup = dict(f257=guide.PINS[257],f263='A',f283='B',f284='C')
        pins = {285:self.record(285,setup),290:self.record(290,{**setup,'f284':'wrong'})}
        with self.assertRaisesRegex(ValueError,'different f284'):
            guide.collect(batch=self.root,pins=pins,examples=False)
        pins[290] = self.record(290,{**setup,'f257':'mismatch'})
        with self.assertRaisesRegex(ValueError,'tokenizer changed'):
            guide.collect(batch=self.root,pins=pins,examples=False)

    def test_untrusted_text(self):
        page = guide.collect(batch=self.root)
        attack = '</script><img src=unsafe onerror=alert(1)>'
        page['payload']['example'] = [attack]
        page['notices'].append(attack)
        rendered = guide.html(page,self.root)
        self.assertNotIn(attack,rendered)
        self.assertIn(r'\u003c/script>',rendered)
        self.assertIn('&lt;/script&gt;',rendered)
        self.assertFalse(Tags(rendered).external)
        self.assertNotIn('.innerHTML',rendered)
        self.assertNotIn('eval(',rendered)
        self.assertNotIn('fetch(',rendered)
        self.assertIn('Content-Security-Policy',rendered)


class Scoring(unittest.TestCase):
    def test_both_grammars(self):
        def parse(s,side):
            bank = [b' '+w for w in s.split()]
            return guide.parse(np.arange(len(bank)),side,bank)
        expected = ('Tim','Tom','dog')
        self.assertEqual(parse(b'Today Tim gave a small dog to Tom','q'),expected)
        self.assertEqual(parse(b'Today Tom got a small dog from Tim','r'),expected)
        self.assertEqual(parse(b'At the park , Tom received a little dog from Tim','e'),expected)
        self.assertEqual(parse(b'At the park , Tim handed a little dog to Tom','p'),expected)
        self.assertEqual(parse(b'Today Tim got a small dog from Tom','q'),('Tom','Tim','dog'))
        for bad in (b'Today Tim got a small dog to Tom',b'Today Tim gave a small dog to Tim',
                    b'Today Tim gave a small house to Tom',b'Today Tim gave a small dog to Ian'):
            self.assertIsNone(parse(bad,'q'))

    def test_exact_scores(self):
        values = np.arange(32,dtype='<f8').reshape(2,4,4)
        values[0,0,:] = [0.,-0.,.5,.5+1.e-10]
        for x,packed in [(values,False),(np.tile(values,(40,1,1)),True)]:
            archive = guide.shared_matrices(x)
            self.assertEqual('rows' in archive,packed)
            self.assertEqual(matrix(archive).tobytes(),x.tobytes())

    def test_physical_to_canonical(self):
        q = np.array([[1,2,0,3],[3,0,1,2]])
        p = np.array([[2,1,0,3],[2,0,3,1]])
        physical = np.arange(8).reshape(2,4)+10
        panel = dict(oq=q,op=p,pi=physical,qi=physical,ri=physical,ei=physical)
        for side,order in zip('qrpe',(q,q,p,p)):
            expected = np.array([[row[names.tolist().index(j)] for j in range(4)]
                                 for row,names in zip(physical,order,strict=True)])
            np.testing.assert_array_equal(guide.canonical(panel,side),expected)
        panel['positions'] = np.array([0,3])
        parts = guide.event_slice(panel,'p',np.arange(128).reshape(2,64))
        np.testing.assert_array_equal(parts,np.array([np.arange(16),np.arange(112,128)]))

    def test_four_way_votes(self):
        available = np.ones(336,bool)
        for fixed in (False,True):
            groups = (42,2,4) + ((4,) if fixed else ())
            total = int(np.prod(groups))
            for tied,rate in [(True,.25),(False,1.)]:
                label = np.eye(4)
                if fixed:
                    label = label[:,None,:]
                values = np.broadcast_to(label*(1e-11 if tied else 1.),groups+(4,))
                record = dict(episodes=[rate]*42,estimate=rate,families=[rate]*4,directions=[rate]*2,
                              orientations=[rate]*2,strict=0 if tied else total,ties=total if tied else 0,
                              joint={'estimate':rate},uniform=.25)
                result = guide.animal_wins(values,record,available)
                np.testing.assert_array_equal(result,np.full((42,2,4),rate))
                with self.assertRaisesRegex(ValueError,'tie count mismatch'):
                    guide.animal_wins(values,{**record,'ties':1})

    def test_balanced_pool_ties(self):
        mask = np.zeros((42,2,4,42),bool)
        mask[::2,:,:,::2] = True
        mask[1::2,:,:,1::2] = True
        sim = np.zeros((336,336))
        # Give disallowed records a larger score. No masked candidate can win.
        for i in range(336):
            sim[i,i] = 100.
            sim[i,((i^4)+8)%336] = 50.
        eligible = [[j for j in range(336) if i//4%2!=j//4%2 and i//8%2==j//8%2] for i in range(336)]
        nearest = np.array([row[:5] for row in eligible])
        metrics = {k:dict(estimate=.25,episodes=[.25]*42) for k in ('p1','p5')}
        result = guide.animal_pool(sim,nearest,mask,metrics)
        chosen = unpack(result['idx'],'<u2',(336,7))
        np.testing.assert_array_equal(chosen[:,:5],nearest)
        np.testing.assert_array_equal(chosen[0],[4,5,6,7,20,4,5])
        np.testing.assert_array_equal(chosen[:,5]%4,np.arange(336)%4)
        self.assertTrue((chosen[:,6]%4!=np.arange(336)%4).all())
        np.testing.assert_array_equal(unpack(result['credit'],'<f8',(336,2)),np.full((336,2),.25))
        self.assertTrue(unpack(result['tie'],'u1',(336,2)).all())
        nearest[0,0] = 0
        with self.assertRaisesRegex(ValueError,'ordering'):
            guide.animal_pool(sim,nearest,mask,metrics)


BATCH = os.getenv('SUBWORD_BATCH')
ROOT = os.getenv('SUBWORD_DATA')


@unittest.skipUnless(BATCH or ROOT,'Set SUBWORD_BATCH or SUBWORD_DATA for archive checks')
class Archives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = guide.collect(data=ROOT,batch=BATCH,required=(257,285,290))
        cls.paths = {k:row['path'] for k,row in cls.page['records'].items()}
        cls.payload = cls.page['payload']
        cls.vocab = [bytes.fromhex(x) for x in cls.payload['bank']]

    def test_complete_and_summary_modes(self):
        self.assertFalse(self.page['notices'])
        self.assertEqual(set(self.payload),{'events','animals','bank'})
        self.assertEqual(len(self.vocab),10_000)
        self.assertEqual(len(self.payload['events']['views']),4)
        self.assertEqual(set(self.payload['animals']['methods']),set(guide.ANIMAL_NAMES))
        full = guide.html(self.page,Path.cwd())
        tags = Tags(full)
        self.assertEqual(len(tags.ids),len(set(tags.ids)))
        self.assertFalse(tags.external)
        self.assertEqual(tags.links.count('index.html'),2)
        for link in tags.links:
            self.assertNotIn('://',link)
            if link.startswith('#'):
                self.assertIn(link[1:].split('?')[0],tags.ids)
            elif link!='index.html':
                self.assertTrue(Path(link).is_file(),link)
        self.assertIn('id="h-method"',full)
        self.assertIn('id="a-method"',full)
        self.assertIn('49.87%',full)
        self.assertIn('47.92%',full)
        self.assertIn('60.42%',full)
        self.assertIn('40.88%',full)
        compact = guide.collect(data=ROOT,batch=BATCH,examples=False)
        summary = guide.html(compact,Path.cwd())
        self.assertNotIn('id="h-method"',summary)
        self.assertNotIn('id="a-method"',summary)
        self.assertIn('49.87%',summary)
        self.assertIn('47.92%',summary)
        self.assertIn('Key diversity',summary)
        with TemporaryDirectory() as tmp:
            page = guide.collect(data=ROOT,batch=BATCH,runs={290:tmp})
            partial = guide.html(page,Path.cwd())
            self.assertIn('id="h-method"',partial)
            self.assertNotIn('id="a-method"',partial)
            self.assertIn('after the animal study is verified',partial)

    def test_handoff_examples(self):
        section = self.payload['events']
        base = self.paths[285]
        with np.load(base/'panel.npz',allow_pickle=False) as panel:
            for side in 'qrpe':
                ids = unpack(section['ids'][side],'<u2',(-1,64 if side=='p' else 16))
                np.testing.assert_array_equal(ids,panel[side])
                physical = 'q' if side in 'qr' else 'p'
                order = unpack(section['order'][physical],'u1',(-1,4))
                np.testing.assert_array_equal(order,panel['o'+physical])
                lookup = unpack(section['lookup'][side],'<u2',(-1,4))
                np.testing.assert_array_equal(lookup[np.arange(1536)[:,None],order],panel[side+'i'])
            for tag,view in section['views'].items():
                self.assertEqual(view['sides'],guide.VIEWS[tag])
                qp = panel['oq']
                pp = panel['op']
                with np.load(base/('scores-'+tag+'.npz'),allow_pickle=False) as scores:
                    for key,item in view['methods'].items():
                        values = matrix(item)
                        self.assertEqual(values.shape,(1536,4,4))
                        physical = values[np.arange(1536)[:,None,None],qp[:,:,None],pp[:,None,:]]
                        np.testing.assert_array_equal(physical,scores[key+'_sim'])
            # Example shown on page load. Reversing the giver changes the answer.
            j = 517
            np.testing.assert_array_equal(panel['cells'][j],[4,0,0,1,1])
            qi = panel['qi'][j,1]
            self.assertTrue(b'Today Tim gave a small dog to Tom' in b''.join(self.vocab[t] for t in panel['q'][qi]))
            self.assertEqual([qp[j,1],pp[j,1],pp[j,3]],[0,0,2])
            keys = matrix(section['views']['main']['methods']['F284Synopsis'])
            self.assertGreater(keys[j,0,2],keys[j,0,0])
            self.assertGreater(keys[j,2,2],keys[j,2,0])
            for name,reader in section['reads'].items():
                with np.load(base/('read-'+name+'.npz'),allow_pickle=False) as saved:
                    for side,data in reader.items():
                        through = unpack(data['ids'],'<u2',(-1,16))
                        original = saved[side]
                        expected = np.array([row[16*k:16*(k+1)]
                                             for row,k in zip(original,panel['positions'],strict=True)]) if side=='p' else original
                        np.testing.assert_array_equal(through,expected)

    def test_animal_examples(self):
        view = self.payload['animals']
        base = self.paths[290]
        words = view['animals']
        ids = unpack(view['ids'],'<u2',(11,336,16))
        pos = unpack(view['pos'],'u1',(11,336))
        with np.load(base/'detail.npz',allow_pickle=False) as archive:
            np.testing.assert_array_equal(unpack(view['opened'],'<u2',(336,16)),archive['decoded'])
        with np.load(base/'panel.npz',allow_pickle=False) as panel:
            np.testing.assert_array_equal(ids,panel['ids'])
            pool = panel['pool'].reshape(336,42)
            for q in range(336):
                word = words[q%8]
                for key in (0,2,8,9,10):
                    self.assertEqual(self.vocab[ids[key,q,pos[key,q]]].decode().strip(),word)
                self.assertEqual(self.vocab[ids[1,q,pos[1,q]]].decode().strip(),'pet')
                self.assertEqual(self.vocab[ids[3,q,pos[3,q]]].decode().strip(),words[q%8^4])
        for name,item in view['methods'].items():
            with np.load(base/(name+'.npz'),allow_pickle=False) as archive:
                for edit,data in item['scores'].items():
                    expected = archive[edit].reshape(336,-1)
                    np.testing.assert_array_equal(unpack(data['data'],'<f8',expected.shape),expected)
                picks = unpack(item['pooled']['idx'],'<u2',(336,7))
                scores = unpack(item['pooled']['scores'],'<f8',(336,7))
                sim = archive['sim']
                np.testing.assert_array_equal(archive['nearest'],picks[:,:5])
                for q in range(336):
                    self.assertTrue(np.all(pool[q,picks[q]//8]))
                    self.assertTrue(np.all(picks[q]//4%2!=q//4%2))
                    self.assertEqual(picks[q,5]%4,q%4)
                    self.assertNotEqual(picks[q,6]%4,q%4)
                    self.assertEqual(max(scores[q,5:]),scores[q,0])
                np.testing.assert_array_equal(sim[np.arange(336)[:,None],picks],scores)
                if name=='Synopsis':
                    self.assertEqual(np.argmax(archive['intact'][0,0,0]),0)
                    np.testing.assert_array_equal(picks[0,:5]%8,np.full(5,4))
                    np.testing.assert_array_equal(picks[5,:5]%8,np.full(5,3))


if __name__=='__main__':
    unittest.main()
