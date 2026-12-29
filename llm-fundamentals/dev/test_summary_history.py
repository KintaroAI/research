"""CPU tests for F200 crossed storage, single-name margins and score directions."""
import unittest
import numpy as np
import torch

import crossed
import latent_codec as codec
import latent_message as sender
import summary_history as h


def sample():
    specs = [dict(pair=('Tom','Max'),target=302,first=14,gap=285),
             dict(pair=('Lily','Lucy'),target=389,first=68,gap=317)]
    x = np.random.default_rng(201).integers(0,256,(2,1,1,448),dtype='u1')
    x = np.broadcast_to(x,(2,2,2,448)).copy()
    for i,r in enumerate(specs):
        for j,name in enumerate(r['pair']):
            value = np.frombuffer(name.encode(),'u1')
            t,f = r['target'],r['first']
            x[i,j,:,f:f+len(name)] = value
            x[i,:,j,t:t+len(name)] = value
    return h.prepare(specs), torch.from_numpy(x)


class HistoryTests(unittest.TestCase):
    def test_assignment(self):
        rows,x = sample()
        self.assertEqual([r['cut'] for r in rows],[128,256])
        local = torch.randn(2,2,2,x.shape[-1],3)
        store = torch.randn(2,2,x.shape[-1],3)
        z = h.join(store,local,rows)
        expected = h.reference_join(store,local,rows).view(2,2,2,2,x.shape[-1],3)
        torch.testing.assert_close(z,expected.permute(0,3,1,2,4,5))
        for i,r in enumerate(rows):
            cut = r['cut']
            self.assertTrue(torch.equal(z[i,0,1,1,:cut],store[i,0,:cut]))
            self.assertTrue(torch.equal(z[i,0,1,1,cut:],local[i,1,1,cut:]))
            self.assertGreaterEqual(abs(r['first']-r['other']),4)

    def test_alignment(self):
        rows,x = sample()
        torch.manual_seed(11)
        z = torch.randn((2,2,2,2,4,256))
        score = h.score(z,x,rows)
        np.testing.assert_allclose(score,h.reference_scores(z,rows),rtol=0,atol=1e-10)
        # The fourth byte is invalid for Tom. The fourth byte for Lily is a y.
        z[0,:,:,:,3,:] = 200.
        z[1,1,0,0,3,ord('y')] = 200.
        changed = h.score(z,x,rows)
        np.testing.assert_array_equal(score[0],changed[0])
        self.assertGreater(changed[1,1,0,0],score[1,1,0,0])
        self.assertEqual(np.count_nonzero(changed!=score),1)

    def test_orthogonal(self):
        h.controls()
        # A known prior, a memory contribution, a recent contribution and an interaction.
        history = np.array([1.,-1.])[None,:,None]
        recent = np.array([1.,-1.])[None,None,:]
        d = .2+6*history+3*recent+.7*history*recent
        scores = np.stack((d,np.zeros_like(d)),-1)
        original = h.crosscheck(scores)
        swapped = h.crosscheck(scores.transpose(0,2,1,3))
        self.assertTrue(original['strict'][0])
        self.assertTrue(swapped['recent_strict'][0])
        self.assertAlmostEqual(original['memory'][0],6.)
        self.assertAlmostEqual(original['recent'][0],3.)
        self.assertAlmostEqual(swapped['memory'][0],3.)
        zero = h.crosscheck(np.zeros_like(scores))
        self.assertFalse(zero['matched'][0])
        self.assertFalse(zero['swapped'][0])
        self.assertAlmostEqual(zero['memory'][0],0.)

    def test_decision(self):
        choice = np.zeros((128,2,2,2))
        choice[:,0,:,0] = choice[:,1,:,1] = 1.
        values = {k:choice.copy() for k in h.ARMS}
        self.assertEqual(h.decision(values)['decision'],'inconclusive')
        values['Mean'] *= .5
        values['Set'] *= .5
        self.assertEqual(h.decision(values)['decision'],'success')
        values['Ordered'] *= .7
        self.assertEqual(h.decision(values)['decision'],'negative')

    @torch.no_grad()
    def test_memory(self):
        rows,ids = sample()
        src = crossed.Reader('Dense').eval()
        stats = torch.randn(256),torch.tensor(1.5)
        first = codec.init('Ordered')
        models = src,first,None,*stats
        roots = {kind:(codec.init(kind,seed=216),stats) for kind in sender.KINDS}
        recent = h.lower(src,ids)
        raw = h.earlier(recent,rows)
        all_old = dict(h.histories(models,roots,raw,rows))
        self.assertEqual(tuple(all_old),h.ARMS)
        for i,r in enumerate(rows):
            for arm in all_old:
                self.assertFalse(all_old[arm][i,:,r['cut']:].any())
            for arm,key in [('Oracle','first'),('Random','other')]:
                mask = torch.arange(ids.shape[-1])
                patch = (mask>=r[key])&(mask<r[key]+4)
                self.assertTrue(torch.equal(all_old[arm][i,:,patch],raw[i,:,patch]))
                self.assertTrue(torch.equal(all_old[arm][i,:,~patch],all_old['Ordered'][i,:,~patch]))
        self.assertEqual(h.payload_cost('Ordered',rows)['total'],6144)
        self.assertEqual(h.payload_cost('Oracle',rows)['extra'],4098)
        self.assertEqual(h.payload_cost('Children',rows)['total'],6144*8)
        for arm in ('Raw','Ordered','Oracle'):
            standard = h.logits(src,all_old[arm],recent,rows)
            alternate = h.logits(src,all_old[arm],recent,rows,reference=True)
            torch.testing.assert_close(standard,alternate,atol=0,rtol=0)
            if arm=='Raw':
                native = src(ids.long().flatten(0,2)).view(2,2,2,ids.shape[-1],256)
                for i,r in enumerate(rows):
                    pos = r['target']-1
                    for m in range(2):
                        torch.testing.assert_close(standard[i,m,m],native[i,m,:,pos:pos+4])
        self.assertLess(h.causal(src,rows,ids),1e-5)


if __name__=='__main__':
    unittest.main()
