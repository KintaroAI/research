"""CPU-only F152 checks with invented text, outcomes and a toy predictor."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

import check_story_name as audit


class Names(unittest.TestCase):
    def test_gaps_and_order(self):
        for gap, group in [(127,0),(128,1),(255,1),(256,2),(511,2),(640,3)]:
            row = audit.candidate('Mia'+' '*gap+'Mia')
            self.assertEqual((row['gap'],row['group']), (gap,group))
        for text in ['Tim'+' '*512+'Tim','Bob'+' '*639+'Bob','Tom'+' '*2043+'Tom',
                     'Rose rosebud Rose','Lily Lucy Lily','Lily lILY Lily','éMax Max']:
            self.assertIsNone(audit.candidate(text),text)
        self.assertEqual(audit.candidate('Tim Ben Tim Ben')['pair'],['Ben','Max'])
        self.assertEqual(audit.candidate('Tim Ben Ben ran to Tim')['pair'],['Tim','Bob'])
        row = audit.candidate('★ Amy, hi 🙂 Amy. Mia')
        self.assertEqual((row['first'],row['gap'],row['original']), (4,10,1))

    def test_holdout(self):
        data = [dict(story='Sam: Sam'),dict(story='Sam came. Sam went.'),
                dict(story='Tom  came. Tom smiled.')]
        data.extend(dict(story=f'Case {i}. Sam told Sam') for i in range(160))
        rows, pilot, counts = audit.select(data,{audit.normalized('SAM:  Sam')})
        self.assertEqual(counts,[161,0,0,0])
        self.assertEqual([rows[0]['index'],rows[-1]['index'],pilot[0]['index'],pilot[-1]['index']],
                         [1,129,130,161])

    def test_bytes_and_alignment(self):
        data = [dict(story='Anna met Anna once.'),dict(story='x'*2040+' Sam Sam')]
        rows = audit.select(data,set())[0]
        ids = audit.contexts(rows,data)
        self.assertEqual(ids[0,1,0].tobytes().rstrip(b'\0'), b'Emma met Anna')
        self.assertEqual(ids[1,0,1,-8:].tobytes(), b' Tom Sam')
        # Give weight to the preceding byte and the very first byte. This
        # distinguishes the context, individual name bytes and read positions.
        def model(tokens,erase):
            z = torch.zeros((*tokens.shape,256))
            z.scatter_(2,tokens[:,:,None],2.)
            z.scatter_add_(2,tokens[:,0,None,None].expand(-1,tokens.size(1),1),
                           torch.full((*tokens.shape,1),3.))
            return z
        scores = audit.log_scores(model,rows,ids,False,'cpu')
        for i,row in enumerate(rows):
            for j in range(2):
                for k,name in enumerate(row['pair']):
                    data = ids[i,j,k]
                    answer = 0.
                    for t, byte in enumerate(name.encode(),row['target']):
                        weights = np.ones(256)
                        weights[data[t-1]] *= math.exp(2)
                        weights[data[0]] *= math.exp(3)
                        answer += math.log2(weights[byte]/weights.sum())
                    self.assertAlmostEqual(scores[i,j,k],answer,places=10)

    def test_ties(self):
        scores = [[[0,-2],[-1,0]],[[-2,0],[0,-1]],[[0,0],[0,-4]],[[-1,-2],[0,0]]]
        rows = [dict(original=i) for i in (0,1,0,1)]
        stats = audit.summary(audit.outcomes(scores,rows))
        self.assertEqual(stats,dict(accuracy=.5,original=.5,both=1,positive=2,reversed=1,
                                    ties=2,n=4,mean=-.375,median=-.5))
        flat = audit.summary(audit.outcomes(np.zeros((4,2,2)),rows))
        self.assertEqual((flat['ties'],flat['accuracy'],flat['both'],flat['positive']),(8,.5,0,0))
        with self.assertRaises(ValueError):
            audit.outcomes(np.full((4,2,2),np.nan),rows)

    def test_paired(self):
        rows = [dict(original=0)]*4
        x = np.array([[[0,-1],[-1,0]]]*3+[[[0,0],[0,0]]])
        draws = np.array([[0,0,0,0],[0,1,2,3],[3,3,3,3]])
        fits, boot = {}, {}
        for label,raw in [('Cross-1461',x),('CrossErased-1461',x)]:
            vectors = audit.outcomes(raw,rows)
            fits[label] = dict(stats=[audit.summary(vectors)]*4)
            boot[label] = [audit.resample(vectors,draws)]*4
        self.assertEqual(boot['Cross-1461'][0]['both'].tolist(),[1,.75,0])
        pair = audit.pairs(fits,boot)['1461']['Cross-Erased'][3]
        self.assertEqual(pair['ci95']['both'],[0.,0.])
        self.assertEqual(pair['ci95']['median'],[0.,0.])

    def test_replay_rejects_changed_score_and_leak(self):
        rows = [dict(original=0)]*512
        raw = np.tile([[-1.,-2.],[-2.,-1.]],(512,1,1))
        stats = dict(accuracy=1.,original=1.,n=128,both=128,positive=128,reversed=0,
                     mean=1.,median=1.)
        rec = dict(scores=raw.tolist(),stats=[stats]*4,erase=False)
        samples = np.tile(np.arange(128),(4,1,1))
        with patch.object(audit,'log_scores',return_value=raw):
            fit,_ = audit.verify_fit(None,rec,rows,None,False,samples)
            self.assertEqual(fit['stats'][3]['ci95']['both'],[1.,1.])
            with self.assertRaisesRegex(ValueError,'far local'):
                audit.verify_fit(None,rec,rows,None,True,samples)
            rec['scores'][0][0][0] -= .01
            with self.assertRaisesRegex(ValueError,'score error'):
                audit.verify_fit(None,rec,rows,None,False,samples)

    def test_decisions(self):
        fits = {arm+'-'+s:dict(stats=[dict(both=64,median=1.)])
                for arm in ('Dense','Exact','Cross') for s in audit.SEEDS}
        pairs = {s:{key:[dict(both=.125,ci95=dict(both=[.0625,.25]))]
                    for key in ('Cross-Erased','Exact-Cross')} for s in audit.SEEDS}
        def verdict():
            return audit.verdict(fits,pairs)
        self.assertEqual([r['status'] for r in verdict().values()],['pass','pass'])
        pairs['1461']['Cross-Erased'][0]['ci95']['both'][0] = 0
        pairs['1461']['Exact-Cross'][0]['both'] = 12/128
        self.assertEqual([r['status'] for r in verdict().values()],['inconclusive']*2)
        fits['Cross-1462']['stats'][0]['median'] = 0
        fits['Dense-1462']['stats'][0]['both'] = 63
        self.assertEqual([r['status'] for r in verdict().values()],['fail','fail'])
        for seed in audit.SEEDS:
            del pairs[seed]['Exact-Cross']
        self.assertEqual(verdict()['deficit']['status'],'untested')


if __name__ == '__main__':
    unittest.main()
