"""F267 CPU tests. No checkpoint is loaded."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit267
import subword_gallery as g


def toy():
    texts = g.render()
    pieces = [b'.']+sorted({(' '+w).encode() for t in texts for w in t[:-1].split()})
    ids = np.array([[pieces.index((' '+w).encode()) for w in t[:-1].split()]+[0] for t in texts])
    return g.Panel(ids,pieces,texts,{})


def packet(p):
    """A perfect label channel which forgets the person and frame."""
    n = len(p.ids)
    symbols = np.zeros((n,2),dtype='i8')
    symbols[:1536] = g.LABELS[:,2:]
    symbols[1536:] = (np.arange(256)%4)[:,None]
    z = np.eye(256,dtype='f4')[symbols]
    val = np.repeat(z[:16],128,axis=0)
    raw = dict(decoded=p.ids[symbols[:,0]*4+symbols[:,1]],vectors=z,
               center=val.astype('f8').mean(axis=0), val_vectors=val)
    for name,x in [('wire',z),('val_wire',val)]:
        raw[name] = x.astype('<f2').view('u1').reshape(len(x),-1)
    table = np.random.default_rng(267).standard_normal((len(p.pieces),256)).astype('f4')
    raw['inputs'] = table[p.ids]
    raw['context'] = raw['inputs'].reshape(n,2,4,256).mean(axis=2)
    raw.update(input_center=table.mean(axis=0,dtype='f8'),
               context_center=raw['context'].mean(axis=0,dtype='f8'))
    return raw


class AnimalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = toy()
        cls.tasks = g.searches()

    @unittest.skipUnless(os.getenv('F257_CORPUS') and os.getenv('F146_CACHE'), 'open input paths')
    def test_open_inputs(self):
        p = g.build(Path(os.environ['F257_CORPUS']),Path(os.environ['F146_CACHE']))
        self.assertEqual(p.audit['text'],audit267.TEXT)
        self.assertEqual(p.audit['strings'],1792)
        self.assertEqual(g.qualify(p,self.tasks)['markers'],1536)

    def test_scan_boundaries(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'train.bin'
            phrase = self.p.texts[-1]
            for size in (3,17,64):
                b = ('other words'+phrase.upper()).encode()
                path.write_bytes(b)
                with self.assertRaises(AssertionError):
                    g.training_scan(path,[phrase],sha256(b).hexdigest(),chunk=size)
                g.training_scan(path,[self.p.texts[0]],sha256(b).hexdigest(),chunk=size)
            with self.assertRaises(AssertionError):
                g.training_scan(path,[phrase], 'f'*64)

    def test_layout(self):
        g.qualify(self.p,self.tasks)
        self.assertEqual([len(t.q) for t in self.tasks.values()],[12288,12288,4096,512])
        for k,axis in (('animal',0),('action',1)):
            s = self.tasks[k]
            self.assertEqual(np.count_nonzero(s.primary),3072//(1+axis))
            q = g.LABELS[s.q]
            c = g.LABELS[s.candidates]
            self.assertTrue(np.all(q[:,None,0] == c[:,:,0]))
            self.assertTrue(np.all((q[:,None,1]<2) != (c[:,:,1]<2)))
            self.assertTrue((s.strata['passive'] & s.strata['opposite_half'])[s.primary].all())
            self.assertTrue(np.all(c[:,:,2+axis] == np.arange(4)))
            self.assertTrue(np.all(c[:,:,3-axis] != q[:,None,3-axis]))
        for kind in ('theme','joint'):
            s = self.tasks[kind]
            score = g.score(s,(s.truth[:,None] == np.arange(s.candidates.shape[1])).astype(float))
            self.assertEqual(score['all']['estimate'],1.)
            if kind == 'joint':
                for key in ('animal_only','action_only','neither'):
                    self.assertEqual(score['primary'][key],0.)

    def test_ties_and_labels(self):
        np.testing.assert_array_equal(g.vote(g.cosine(np.zeros((4,3)))),np.ones((4,4))*.25)
        self.assertEqual(g.vote(np.array([[1.,1.-5e-10,1.-2e-9,0.]]))[0].tolist(),[.5,.5,0.,0.])
        self.assertEqual(g.markers('A Puppy got rescued.'),(1,2))
        self.assertEqual(g.markers('Dog kitten, saw and spotted.'),(-1,-1))
        self.assertEqual(g.markers('Cats and dogged sawfish.'),(-1,-1))
        inputs = self.p.ids[:2].copy()
        inputs[:,0] = [-1,10001]
        np.testing.assert_array_equal(self.p.parse(inputs),-np.ones((2,2)))
        with self.assertRaises(AssertionError):
            g.vote(np.array([[np.nan,0.]]))

    def test_permutations(self):
        s = self.tasks['animal']
        # One non-self-inverse cycle. Backward comparisons must apply its inverse.
        target = (s.truth+np.where(s.forward,1,-1))%4
        scores = (np.arange(4)==target[:,None]).astype(float)
        result = g.score(s,scores)
        self.assertEqual(result['primary']['estimate'],0.)
        self.assertEqual(max(result['mapping']['scores']),1.)
        self.assertGreater(result['mapping']['rank'],1)

    def test_packet_and_independent_recount(self):
        p = self.p
        raw = packet(p)
        audit267.check_packet(raw,p.ids,'Vector')
        result = g.report(p,raw,self.tasks)
        self.assertEqual(json.loads(json.dumps(result,allow_nan=False)),result)
        self.assertEqual(g.decision({'Vector':result}),'success')
        marks = audit267.decode(raw['decoded'],p.pieces)
        for j, kind in enumerate(('animal','action')):
            info = result['message'][kind]
            scores, ok = audit267.recount(raw['vectors']-raw['center'],j,info,marks)
            self.assertTrue(ok)
            self.assertTrue((scores==1).all())
            self.assertEqual(info['mapping']['rank'],1)
            self.assertEqual(info['primary']['gain']['estimate'],.75)
            # A correct nearest match with a false decode cannot support recovery.
            bad = g.score(self.tasks[kind], (self.tasks[kind].truth[:,None]==np.arange(4)).astype(float),
                          np.full(len(p.ids),-1))
            self.assertEqual(bad['primary']['estimate'],1.)
            self.assertEqual(bad['primary']['gain']['estimate'],0.)
            self.assertEqual(g.decision({'Vector':{'message':{'animal':bad}}}),'negative')
            info['primary']['strict'] -= 1
            with self.assertRaises(AssertionError):
                audit267.recount(raw['vectors']-raw['center'],j,info,marks)
        raw['wire'][5,4] ^= 1
        with self.assertRaises(AssertionError):
            audit267.check_packet(raw,p.ids,'Vector')

    def test_mixed_codes_and_paired_controls(self):
        # Use a tiny alphabet to exercise collisions, partial ties and incorrect labels.
        p = self.p
        raw = packet(p)
        rng = np.random.default_rng(5)
        codes = rng.integers(0,5,size=(len(p.ids)+2048,2))
        vectors = np.eye(256,dtype='f4')[codes]
        values = codes[:,0]+4096*codes[:,1]
        wire = ((values[:,None] >> [0,8,16]) & 255).astype('u1')
        raw.update(wire=wire[:-2048], val_wire=wire[-2048:], codes=codes[:-2048],
                   vectors=vectors[:-2048], val_vectors=vectors[-2048:],
                   center=vectors[-2048:].mean(axis=0,dtype='f8'),
                   decoded=p.ids[values[:-2048]%len(p.ids)])
        audit267.check_packet(raw,p.ids,'Spread')
        result = g.report(p,raw,self.tasks)
        self.assertEqual(result['direct']['main_wire']['unique'],25)
        self.assertEqual(g.decision({'Vector':result}),'negative')
        tags = audit267.decode(raw['decoded'],p.pieces)
        for axis,kind in enumerate(('animal','action')):
            item = result['message'][kind]
            self.assertGreater(item['primary']['ties'],0)
            own, _ = audit267.recount(raw['vectors']-raw['center'],axis,item,tags)
            x = raw['inputs'][np.arange(1536),g.POS[g.LABELS[:,1],axis]]
            for key, z in [('word',x-raw['input_center']),
                           ('context',raw['context']-raw['context_center'])]:
                other, _ = audit267.recount(z,axis,result[key][kind])
                audit267.interval(own-other,result['gains'][key][kind])
        raw['codes'][0,0] += 1
        with self.assertRaises(AssertionError):
            audit267.check_packet(raw,p.ids,'Spread')


if __name__ == '__main__':
    unittest.main()
