"""F315. Synthetic CPU checks, without reading any study archives."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import audit315 as verify
import breadth_probe as gallery
import subword_countwords as study


def artificial_panel(rng):
    markers = np.arange(32,dtype='i8').reshape(8,4)
    original = rng.integers(33,96,size=(48,2,8,16),dtype='<u2')
    pos = np.where(np.indices((48,2,8))[:2].sum(0)%2,11,4)
    for c in range(8):
        for orientation in (0,1):
            pairs = rng.permutation([(i,j) for i in markers[c] for j in markers[c] if i!=j]*2)
            for g,pair in enumerate(pairs):
                for s in (0,1):
                    row = (2*g+orientation,s,c)
                    original[row][pos[row]] = pair[s]
    return dict(ids=original,pos=pos,markers=markers,neutral=np.array(32,dtype='i8'))


def mock_references(path,edits,pos,pieces,rng):
    np.savez(path/'edits.npz',ids=edits,pos=pos)
    reference = {}
    for k in ('Adjacent','Rotate'):
        x = rng.normal(size=(9,48,2,8,512)).astype('<f2')
        # Plant exact ties as well as ordinary near-neighbors.
        x[0,0,1,:,:] = x[0,0,1,0]
        center = rng.normal(size=512)*.001
        sim = gallery.cross(x,center)
        np.savez(path/(k+'.npz'),wire=x.reshape(-1,512).view('u1'),center=center,sim=sim)
        reference[k] = gallery.performance(sim)
    sim = gallery.lexical(edits,pieces,np.ones(96),pos)['Trigram']
    np.savez(path/'Trigram.npz',sim=sim)
    reference['Trigram'] = gallery.performance(sim)
    return reference


class Counts(unittest.TestCase):
    def test_preflight(self):
        self.assertEqual(study.controls(),dict(multiplicity=4,features=4,known=4))
        np.testing.assert_array_equal(gallery.draws(),verify.DRAW)

    def test_exact_products_and_rotation(self):
        rng = np.random.default_rng(5)
        rows = rng.integers(257,size=(2,4,80),dtype='<u2')
        rows[1,0] = 256  # Includes encoded cell IDs larger than 16 bits.
        for rotate in (False,True):
            m = np.zeros((257,257),dtype='<u4')
            for group in rows:
                for j,seq in enumerate(group):
                    for i in seq[:64]:
                        for k in group[j-int(rotate),64:]:
                            m[i,k] += 1
                            m[k,i] += 1
            computed = study.count(*study.parts(rows,rotate),v=257,chunk=3)
            np.testing.assert_array_equal(computed,m,strict=True)
            np.testing.assert_array_equal(verify.inverted(rows,rotate,257),m,strict=True)
            self.assertEqual(int(computed.sum()),16384)
        a = study.count(*study.parts(rows,False),v=257)
        np.testing.assert_array_equal(a.sum(0),m.sum(0))
        self.assertFalse(np.array_equal(a,m))

    def test_unit_positive_pmi(self):
        counts = np.array([[9,4,2,0],[4,0,0,0],[2,0,2,0],[0,0,0,0]],dtype='<u4')
        t,m = study.positive(counts,block=2)
        np.testing.assert_array_equal(m,[15,4,4,0])
        self.assertAlmostEqual(t[0,0],0)
        self.assertAlmostEqual(t[0,2],0)
        self.assertAlmostEqual(t[0,1],1)
        np.testing.assert_allclose(np.linalg.norm(t,axis=1),[1,1,1,0])
        np.testing.assert_allclose(t,verify.pmi(counts)[0],atol=1e-12)
        np.testing.assert_allclose(t,study.positive(8*counts)[0],atol=1e-12)

    def test_presence_and_pooling(self):
        rng = np.random.default_rng(8)
        rows = rng.integers(17,size=(4,5,80),dtype='<u2')
        df,w = study.idf(rows,18)
        expected = np.zeros(18,dtype=int)
        for seq in rows.reshape(-1,80):
            for field in (seq[:64],seq[64:]):
                expected[list(set(field))] += 1
        np.testing.assert_array_equal(df,expected)
        np.testing.assert_allclose(w,1+np.log(41/(expected+1)))
        np.testing.assert_array_equal(df,verify.incidence(rows,18)[0])
        t = np.eye(18)
        t[-1] = 0
        ids = np.array([[1,17,1,2]])
        x = study.pool(ids,t,w)[0]
        self.assertAlmostEqual(x[1],2*w[1]/w[ids].sum())
        np.testing.assert_allclose(x,study.pool(ids[:,::-1],t,w)[0])

    def test_margin_and_controls(self):
        def make(intact,neutral=.125):
            a = gallery.interval(np.full(48,intact))
            b = gallery.interval(np.full(48,neutral))
            return dict(intact=a,neutral=b,drop=gallery.delta(a,b))
        views = dict(Counts=make(.25),CountsRotate=make(.175),Adjacent=make(.29),
                     Rotate=make(.11),Trigram=make(.17))
        self.assertEqual(study.decide(views)['decision'],'success')
        views['Adjacent'] = make(.31)
        s = study.decide(views)
        self.assertTrue(s['signal'])
        self.assertFalse(s['checks']['margin'])
        self.assertEqual(s['decision'],'negative')
        views.update(Counts=make(.125),CountsRotate=make(.15))
        s = study.decide(views)
        self.assertFalse(any(s['checks'].values()))

    def test_recreate_accepted_offsets(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(8)
            train = rng.integers(50,size=400000,dtype='<u2')
            ix = np.random.default_rng(2991).choice(len(train)-79,1280*256,replace=False)
            # One group has an exact continuation duplicate and another a prefix duplicate.
            i,j = ix[:2]
            train[j+64:j+80] = train[i+64:i+80]
            a,b = ix[256:258]
            train[b:b+64] = train[a:a+64]
            starts,rows = study.draw(train)
            self.assertNotIn(i,starts)
            self.assertNotIn(a,starts)
            self.assertEqual(starts.shape,(1024,256))
            train.tofile(root/'train.bin')
            train[:100000].tofile(root/'validation.bin')
            val = np.stack([train[384*i:384*i+64] for i in range(256)]).reshape(-1,16)
            np.savez(root/'offsets.npz',starts=starts)
            cfg = dict(offsets=study.stamp(starts),stream=study.stamp(rows),validation=study.stamp(val))
            actual,known = verify.stream(root,root,cfg,cfg)
            np.testing.assert_array_equal(rows,actual)
            np.testing.assert_array_equal(val,known)
            starts[0,0] += 1
            np.savez(root/'offsets.npz',starts=starts)
            with self.assertRaises(AssertionError):
                verify.stream(root,root,cfg,cfg)

    def test_gallery_replay_and_damaged_reference(self):
        rng = np.random.default_rng(91)
        rows = rng.integers(95,size=(10,16,80),dtype='<u2')
        val = rng.integers(96,size=(1024,16),dtype='<u2')
        panel = artificial_panel(rng)
        pieces = [(' Foo%02d'%i).encode() for i in range(96)]
        edits = gallery.edit(panel)
        with TemporaryDirectory() as root,redirect_stdout(StringIO()):
            base = Path(root)
            out = base/'result'
            out.mkdir()
            (out/'setup.json').write_text('{}')
            np.savez(base/'panel.npz',**panel)
            upstream = mock_references(base,edits,panel['pos'],pieces,rng)
            ids,pos = verify.panel(base,base,dict(edits=study.stamp(edits[:2])),
                                   dict(edits=study.stamp(edits)))
            refs = study.references(base,ids,pieces,dict(views=upstream))
            report = study.compare(out,rows,val,ids,pos,refs,False,96)
            self.assertEqual(report,study.compare(out,rows,val,ids,pos,refs,True,96))
            self.assertEqual(report['views']['Marker']['neutral_ties'],768)
            self.assertEqual(report['views']['MarkerRotate']['neutral']['estimate'],.125)
            self.assertEqual(report['statistics']['Counts']['absent'],1)
            def audit(scores):
                verify.recount(out,scores,rows,val,ids,pos,verify.references(base,ids,pieces),upstream,96)
            audit(report)
            broken = deepcopy(report)
            broken['statistics']['Counts']['counts'] = '0'*64
            with self.assertRaises(AssertionError):
                audit(broken)
            broken = deepcopy(report)
            broken['paired']['drop_difference']['ci95'][0] -= .1
            with self.assertRaises(AssertionError):
                audit(broken)
            bad = deepcopy(upstream)
            bad['Trigram']['intact']['estimate'] += .1
            with self.assertRaises(AssertionError):
                study.references(base,ids,pieces,dict(views=bad))


if __name__=='__main__':
    unittest.main()
