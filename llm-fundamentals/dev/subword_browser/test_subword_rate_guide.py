"""CPU checks for the offline guide. Set SUBWORD_BATCH to include the verified examples."""
from base64 import b64decode
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rate_view import page
import subword_rate_guide as guide


class TestSerializers(unittest.TestCase):
    def test_all_symbols_in_both_slots(self):
        code = np.arange(4096)
        value = code+((4095-code)<<12)
        raw = (value[:,None]>>(8*np.arange(3))).astype('u1')
        fields = guide.symbols(raw)
        np.testing.assert_array_equal(fields[:,0,0],code)
        np.testing.assert_array_equal(fields[:,1,0],4095-code)
        np.testing.assert_array_equal(guide.symbols(np.array([[0xea,0xf9,0x3c]],'u1')),[[[2538],[975]]])
        with self.assertRaises(ValueError):
            guide.symbols(raw[:,:2])
        repeated = np.tile(raw[:3],(1,32))
        for name in ('Fixed','Learned'):
            out = guide.discrete_root(repeated,name)
            self.assertEqual(out.shape,(3,64))
            np.testing.assert_array_equal(out[1],[1]*32+[4094]*32)

    def test_low_order_and_grouping(self):
        raw = np.full((1,96),255,'u1')
        np.testing.assert_array_equal(guide.discrete_root(raw,'Hybrid'),[[1,3]*256])
        raw = np.full((1,128),0b11100100,'u1')
        np.testing.assert_array_equal(guide.discrete_root(raw,'Two'),[[0,1,2,3]*128])
        for k in ('Sign','Ramp'):
            np.testing.assert_array_equal(guide.discrete_root(raw[:,:64],k),[[0,0,1,0,0,1,1,1]*64])

    def test_trits_require_canonical_padding(self):
        raw = np.full((1,103),242,'u1')
        raw[0,-1] = 8
        np.testing.assert_array_equal(guide.discrete_root(raw,'Trit'),np.full((1,512),2))
        raw[0,-1] = 9
        with self.assertRaises(ValueError):
            guide.discrete_root(raw,'Trit')
        raw[0,-1],raw[0,5] = 8,243
        with self.assertRaises(ValueError):
            guide.discrete_root(raw,'Trit')

    def test_embed_arbitrary_pieces_as_text(self):
        obj = {'pieces':['</script><img id="test">','CAT','“dog”','&',chr(8232)]}
        encoded = guide.encode(obj)
        self.assertNotIn('<',encoded)
        self.assertEqual(json.loads(encoded),obj)
        doc = page(encoded)
        self.assertEqual(doc.count('</script>'),2)
        self.assertIn("default-src 'none'",doc)
        self.assertIn('href="index.html"',doc)
        self.assertNotIn('.innerHTML',doc)
        self.assertNotIn('fetch(',doc)
        for bad in ('https://test.example/','../guide.html','javascript:alert(1)','index.html?evil'):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                guide.main(['--main',bad])

    def test_pin_required(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'data'
            path.write_bytes(b'old')
            check = sha256(b'old').hexdigest()
            self.assertEqual(guide.checked(path,check),path)
            path.write_bytes(b'new')
            with self.assertRaises(ValueError):
                guide.checked(path,check)


class TestCounting(unittest.TestCase):
    def test_repeats_are_not_collisions(self):
        ids = np.array([[4],[4],[6],[8]],'<u2')
        wire = np.array([[2],[2],[2],[1]],'u1')
        report,pairs = guide.identity(ids,wire)
        self.assertEqual(report,dict(unique=2,clashes=1,largest=3,lookup=3))
        self.assertEqual(pairs,[[0,2]])
        self.assertEqual(guide.identity(ids[:2],wire[:2])[1],[])

    def test_count_token_leaf_and_passage(self):
        ids = np.zeros((2048,64),'<u2')
        pred = ids.copy()
        pred[1,3] = 1
        donor = np.roll(pred,1024,axis=0)
        wire = np.zeros((8192,12),'u1')
        m = guide.metrics(ids,pred,donor,wire,16)
        self.assertEqual((m['correct'],m['complete']),(131071,2047))
        self.assertEqual((m['packets'],m['cost']),(4,48))
        self.assertEqual((m['leaf'],m['exact']),(1-1/16384,1-1/8192))
        with self.assertRaises(AssertionError):
            guide.metrics(ids,pred,pred,wire,16)

    def test_replay_packet_cosine(self):
        side = np.arange(1,5)[:,None]*np.eye(4)
        other = np.roll(side,1,axis=0)
        matrix = guide.search_cosine((side,other))
        np.testing.assert_array_equal(matrix,np.eye(4)[:,[3,0,1,2]][None])
        with self.assertRaises(ValueError):
            guide.search_cosine([side,np.zeros_like(side)])

    def test_directional_search_and_ties(self):
        truth = np.array([[1,2,3,0]])
        rival = truth^1
        same = np.zeros((1,4,4))
        for rivals,p in ((None,.25),(rival,.5)):
            votes,score = guide.ballots(same,truth,rivals)
            self.assertTrue((score==p).all())
            np.testing.assert_array_equal(votes.sum(3),np.ones((2,1,4)))
            unique = np.eye(4)[truth]
            self.assertTrue((guide.ballots(unique,truth,rivals)[1]==1).all())
        near = same.copy()
        near[0,0,1] = 0.999e-9
        self.assertEqual(guide.ballots(near,truth,rival)[1][0,0,0],.5)
        near[0,0,1] = 1.01e-9
        self.assertEqual(guide.ballots(near,truth,rival)[1][0,0,0],1.)
        self.assertEqual(guide.ballots(near,truth,rival)[1][1,0,1],1.)


def ids(blob,width):
    return np.frombuffer(b64decode(blob),'<u2').reshape(-1,width)


@unittest.skipUnless(os.getenv('SUBWORD_BATCH'),'requires verified open artifacts')
class TestOpenExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = guide.collect(Path(os.environ['SUBWORD_BATCH']),True,os.getenv('DICTIONARY_PIN'))

    def text(self,row):
        return ''.join(self.data['pieces'][x] for x in row)

    def test_discrete_collision_and_collapse(self):
        leaf = self.data['leaf']
        self.assertEqual(leaf['examples']['G1'][0],[17,11521])
        self.assertEqual([len(leaf['examples'][x]) for x in ('G1','G2')],[136,2])
        rows = [leaf['rows'].index(i) for i in leaf['examples']['G1'][0]]
        arms = leaf['arms']
        p = ids(arms['G1']['pred'],8)
        self.assertEqual([self.text(p[i]) for i in rows],[' boy named Timmy. Timmy loved toys and']*2)
        self.assertEqual(arms['Hard']['unique'],1)
        self.assertEqual((arms['G4']['unique'],arms['G4']['clashes'],arms['G4']['exact']),(15829,0,11074))
        self.assertEqual(self.data['matched']['Spread']['5000']['pairs'],2006)

    def test_shared_tree_openings_and_links(self):
        leaf,tree = self.data['leaf'],self.data['tree']
        openings = ids(leaf['ids'],8)[[leaf['rows'].index(i) for i in tree['leaves']]]
        self.assertEqual(len(openings),410)
        np.testing.assert_array_equal(openings,ids(tree['ids'],64)[:,:8])
        arms = tree['arms']
        self.assertEqual(arms['Mean']['levels'][-1]['complete'],1023)
        for k in ('Joint','Protected'):
            root = arms[k]['levels'][-1]
            self.assertEqual(root['unique'],2048)
            self.assertEqual(root['steps'][0]['whole'],0)

    def test_equal_rate_and_root_only(self):
        arms = self.data['roots']
        leaf = self.data['tree']['arms']['Protected']['levels'][0]
        self.assertEqual((leaf['cost'],leaf['complete']),(96,150))
        for k,stats in [('F280Hybrid',(96,6)),('F280Trit',(103,11)),('F270Two',(128,82))]:
            self.assertEqual((arms[k]['cost'],arms[k]['complete']),stats)
        if self.data['dictionary'] is not None:
            for k in ('Fixed','Learned','Hybrid'):
                self.assertEqual(arms['F291'+k]['cost'],96)

    def test_search_uses_a_different_source(self):
        s = self.data['search']
        self.assertEqual(s['views']['Synopsis']['Fit384']['hard'],.65234375)
        cost = s['costs']['Fit384']
        self.assertEqual((cost['index'],cost['break_even']),(4317184,4298))
        q = ids(s['query'],16)
        self.assertEqual(self.text(q[0]),'Lily and her mom played hide and seek at the park, and Lily felt happy')


if __name__=='__main__':
    unittest.main()
