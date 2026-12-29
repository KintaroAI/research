"""F204. Synthetic CPU tests only. No fixture or learned weights are used."""
from unittest import TestCase,main
import numpy as np
import torch

import audit204
import latent_codec
import story_normalized
import summary_history as old
import summary_query as query
from test_summary_history import sample


class QueryTests(TestCase):
    def test_choices(self):
        query.fixtures()
        # Crossings must choose independently.
        a = np.zeros((2,2,2,8,192))
        starts = np.array([[3,32],[109,188]])
        for i,j in np.ndindex(2,2):
            s = starts[i,j]
            a[i,j,1,0,s:s+4] = .08
        chosen = query.addresses(a)
        for signal in ('Rise','Mass','Third'):
            np.testing.assert_array_equal(starts,chosen[signal+'4'])
            np.testing.assert_array_equal(starts//64*64,chosen[signal+'64'])
        self.assertFalse(chosen['Past4'].any())
        # Only the provisional layer changes its mind.
        a[:,:,:,4] = a[:,:,:,0]
        a[:,:,:,0] = 0.
        later = query.addresses(a)
        self.assertFalse(later['Third4'].any())
        np.testing.assert_array_equal(starts,later['Rise4'])
        rng = np.random.default_rng(204)
        for k,s in query.fixed(192,rng).items():
            self.assertTrue(s.max()<=192-query.budget(k) and s.min()==s.max())

    def test_shifts(self):
        rows,x = sample()
        raw = torch.randn(2,2,448,3)
        decoded = [torch.zeros(2,r['cut'],3) for r in rows]
        pos = np.array([[[0,4],[64,68]],[[4,12],[128,252]]])
        out = query.read(decoded,raw,pos,4)
        for i,m,l in np.ndindex(2,2,2):
            start = pos[i,m,l]
            expected = raw[i,m,start:start+4]
            torch.testing.assert_close(expected,out[i,m,l,start:start+4])
            self.assertEqual(torch.count_nonzero(out[i,m,l]).item(),12)
        altered = raw.clone()
        altered[:,:,32:36] += 100.
        torch.testing.assert_close(out,query.read(decoded,altered,pos,4))
        with self.assertRaises(AssertionError):
            query.read(decoded,raw,pos,64)
        self.assertEqual(query.coverage(rows,pos,4,np.ones(2,bool))['strict_despite_miss'],2)

    @torch.no_grad()
    def test_reader(self):
        rows,x = sample()
        torch.manual_seed(204)
        src = story_normalized.Reader('Dense').eval()
        stats = torch.randn(256),torch.tensor(1.5)
        models = src,latent_codec.init('Ordered'),None,*stats
        roots = {k:(latent_codec.init(k,seed=216),stats) for k in old.root.KINDS}
        estimate,recent,raw = query.prompt(models,roots,x,rows)
        h = old.lower(src,x)
        original = dict(old.histories(models,roots,old.earlier(h,rows),rows))
        expected = old.earlier(h,rows)
        torch.testing.assert_close(raw,expected,atol=0,rtol=0)
        changed = x.clone()
        for i,r in enumerate(rows):
            changed[i,...,r['target']:] = 255-changed[i,...,r['target']:]
            torch.testing.assert_close(estimate[i],original['Ordered'][i,:,:r['cut']],atol=0,rtol=0)
        alt,local,_ = query.prompt(models,roots,changed,rows)
        choices = []
        for i in range(len(rows)):
            signal,error = query.probabilities(src,estimate[i],recent[i],check=True)
            self.assertLess(error,1e-5)
            self.assertEqual(signal.shape,(2,2,2,8,rows[i]['cut']))
            np.testing.assert_array_equal(signal,query.probabilities(src,alt[i],local[i])[0])
            # Flipping just recent inputs must flip that axis alone.
            flipped,_ = query.probabilities(src,estimate[i],recent[i].flip(0))
            np.testing.assert_allclose(signal,flipped[:,::-1],rtol=0,atol=1e-6)
            choices.append(query.addresses(signal)['Rise64'])
        for key,kind in query.CONTROLS.items():
            starts = np.stack([query.oracle(r['first'])['Oracle4'] for r in rows])
            state = query.get_history(key,estimate,raw,starts)
            z = query.logits(src,state,h,rows)
            torch.testing.assert_close(z,old.logits(src,original[kind],h,rows),rtol=0,atol=0)
        for pos in (np.stack(choices),np.array([[[0,64],[64,0]],[[64,0],[192,128]]])):
            state = query.get_history('Rise64',estimate,raw,pos)
            z = query.logits(src,state,h,rows)
            direct = query.logits(src,state,h,rows,verify=True)
            torch.testing.assert_close(z,direct,rtol=0,atol=0)
            np.testing.assert_allclose(old.score(z,x,rows),old.reference_scores(direct,rows),
                                       atol=1e-7,rtol=0)

    def test_cpu_audit(self):
        rows,x = sample()
        rng = np.random.default_rng(204)
        blocks = [rng.random((2,2,2,8,r['cut'])) for r in rows]
        cuts = [r['cut'] for r in rows]
        checked = audit204.reconstruct(blocks,cuts,rows)
        fixed = np.random.default_rng(204)
        z = torch.randn((2,2,2,2,4,256))
        original = old.score(z,x,rows)
        independent = audit204.logits_to_scores(z.double().numpy(),rows)
        np.testing.assert_allclose(original,independent,rtol=0,atol=1e-7)
        values = old.crosscheck(original)
        held = audit204.check_effect(independent,old.summary(values))
        np.testing.assert_array_equal(held,values['strict'])
        for i,r in enumerate(rows):
            choices = dict(**query.addresses(blocks[i]),**query.fixed(r['cut'],fixed),
                           **query.oracle(r['first']))
            for name,addr in choices.items():
                np.testing.assert_array_equal(checked[name][i],addr)

    def test_budget(self):
        rows,_ = sample()
        a,b,c,d,e = [query.cost(k,rows) for k in ('Rise4','Third4','Last4','Ordered','Raw')]
        self.assertEqual(a['read_bytes'],b['read_bytes'])
        self.assertEqual(b['read_bytes'],c['read_bytes'])
        self.assertEqual(a['storage_bytes'],d['storage_bytes']+e['storage_bytes'])
        self.assertEqual(a['exact_read_bytes'],4096)
        self.assertEqual(a['read_bytes'],7168+2)
        self.assertGreater(a['provisional_pairs'],0)
        self.assertEqual(b['provisional_pairs'],0)
        self.assertGreater(b['query_rectangle_pairs'],0)
        self.assertEqual(c['query_rectangle_pairs'],0)
        self.assertEqual(len(query.ARMS),18)
        p = query.protocol(rows,448)
        self.assertEqual(p['encoded_roots'],12)
        self.assertFalse(p['routine_nlogn'])

    def test_decisions(self):
        score = np.zeros((12,2,2,2))
        score[:,0,:,0] = score[:,1,:,1] = 4.
        arrays = {k:score.copy() for k in query.ARMS}
        self.assertEqual(query.decision(arrays)['decision'],'inconclusive')
        for k in (*query.FIXED,'Past'):
            arrays[k+'4'].fill(0)
        self.assertEqual(query.decision(arrays)['decision'],'success')
        arrays['Rise4'] *= .7
        self.assertEqual(query.decision(arrays)['decision'],'negative')


if __name__=='__main__':
    main()
