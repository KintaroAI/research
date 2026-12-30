"""CPU-only controls. No readers or learned key scores are loaded."""
import os
from pathlib import Path
import unittest
import numpy as np

import audit285
import handoff_panel as cases
import handoff_search as search


class Handoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(os.environ.get('F257_CORPUS',Path.home()/'data/research/llm-fundamentals/exp_00257/001_corpus'))
        cls.panel,cls.pieces = cases.generate(base)
        cls.parser = cases.Parser(cls.pieces)
        cls.lex = search.lexical_rows(cls.panel,cls.pieces,cls.parser)
        cls.matrix = search.controls(cls.panel,cls.lex,'qp')

    def test_surface_controls(self):
        self.parser.check(self.panel)
        search.analytic(self.panel,self.matrix)
        events,other = audit285.questions(self.panel,self.pieces)
        for k,v in audit285.rules(self.panel,other,'qp').items():
            np.testing.assert_allclose(v,self.matrix[k],atol=1e-12,rtol=0)
        self.assertEqual(events['p'].shape,(3072,16))

    def test_first_actor_and_repeated_objects(self):
        score,_,_ = search.measure(self.panel,self.matrix['First'],'First',{})
        self.assertEqual(score['roles']['estimate'],.5)
        self.assertEqual(score['roles']['same'],1)
        self.assertEqual(score['roles']['opposite'],0)
        repeated = search.controls(self.panel,self.lex,'rp')
        self.assertTrue(np.all(search.votes(search.aligned(self.panel,repeated['ID']),'object')[0][...,0]==1))
        self.assertTrue(np.all(search.votes(search.aligned(self.panel,repeated['ID']),'roles')[0][...,0]==.5))

    def test_exact_and_damaged_arguments(self):
        observed = {s:self.panel[s].copy() for s in cases.SIZES}
        clean,keep = search.decoded(self.panel,observed,self.parser)
        self.assertTrue(all(x['arguments']==x['exact']==1 for x in clean.values()))
        observed['q'][0,[1,7]] = observed['q'][0,[7,1]]
        observed['r'][0,5] = self.parser.noun[-1]
        observed['e'][0,5] = 0
        observed['p'][0,16*self.panel['positions'][0]+9] = 0
        bad,keep = search.decoded(self.panel,observed,self.parser)
        for k,v in keep.items():
            self.assertFalse(v[0])
            self.assertTrue(v[1:].all())
            self.assertEqual(bad[k]['invalid']>0,k in 'ep')

    def test_overlap_boundaries(self):
        groups = cases.novelty_sets(self.panel,self.pieces)
        rows = set.union(*groups.values())
        flags = np.zeros(65536,dtype=bool)
        flags[np.frombuffer(b''.join(rows),dtype='<u2')[::16]] = True
        probe = self.panel['e'][0]
        wanted = {bytes(probe)}
        batch = np.full((3,80),9999,dtype='<u2')
        for start in (0,58,64):
            batch.fill(9999)
            batch[1,start:start+16] = probe
            self.assertEqual(cases.hits(batch,rows,flags),wanted)
            batch[1,start+15] = 9999
            self.assertFalse(cases.hits(batch,rows,flags))
        # Distinct examples must not create a false positive spanning two rows.
        batch.fill(9999)
        batch[0,-8:],batch[1,:8] = probe[:8],probe[8:]
        self.assertFalse(cases.hits(batch,rows,flags))

    def test_random_labels_and_recount(self):
        rng = np.random.default_rng(23)
        sim = rng.integers(0,7,(1536,4,4)).astype('f8')
        bits = {'F263':{k:rng.random(n)>.3 for k,(n,_) in cases.SIZES.items()}}
        dest = search.objectives(self.panel,'qp',bits)
        got,_,raw = search.measure(self.panel,sim,'F263',dest)
        for task in search.DIMS:
            hit,weights,margin,flags = audit285.recount(self.panel,'qp',sim,bits,task)
            np.testing.assert_array_equal(raw[task],weights*12)
            np.testing.assert_array_equal(flags['F263'],dest['F263'])
            self.assertAlmostEqual(hit.mean(),got[task]['estimate'])
            self.assertAlmostEqual(margin.mean(),got[task]['margin']['mean'])
            self.assertAlmostEqual((hit*flags['F263']).mean(),got[task]['joint']['F263']['estimate'])

    def test_tolerance_and_orientation(self):
        x = np.zeros((1,2,4,4))
        x[...,0] = 1
        x[...,1] = 1-5e-10
        x[...,2] = 1-2e-9
        v,_ = search.votes(x,'both')
        np.testing.assert_array_equal(v[0,0,0],[.5,.5,0,0])
        self.assertTrue(np.all(search.votes(x,'roles')[0][...,0]==1))

    def test_panel_draws(self):
        one = np.ones(1536)
        np.testing.assert_allclose(search.interval(one)['ci95'],[1,1])
        x = np.arange(1536).reshape(12,8,-1).astype(float)
        x[:,:,0] += 10
        original = search.interval(x)
        self.assertEqual(original,search.interval(x[:,:,::-1]))
        self.assertLess(original['worst_drop_row'],original['estimate'])


if __name__=='__main__':
    unittest.main()
