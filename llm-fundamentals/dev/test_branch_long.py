"""F202. Claim thresholds and paired-score signs."""
import unittest
import branch_long as b


def obs(n,seconds=1.,bpb=.8):
    def create(k):
        scores=[[[1.,0.],[0.,1.]]]*k+[[[1.,0.],[1.,0.]]]*(128-k)
        return dict(scores=scores,report=dict(bpb=bpb),measure=dict(both=k,median=1.))
    return dict(intact=create(n),erased=create(0),seconds=seconds)


class Checks(unittest.TestCase):
    def test_both_directions(self):
        self.assertEqual(b.hits(obs(17)['intact']).sum(),17)
        self.assertLess(b.comparison(obs(10)['intact'],obs(80)['intact'])['ci'][1],0)

    def test_recall(self):
        x=dict(Dense=obs(100,1.25),Key=obs(80),TreeRandom=obs(30))
        self.assertEqual(b.judge(x)['decision'],'success')
        x['Key']=obs(79)
        self.assertEqual(b.judge(x)['decision'],'negative')
        x['Dense']=obs(79)
        self.assertEqual(b.judge(x)['decision'],'inconclusive')

    def test_joint(self):
        for k in (obs(90,1.01),obs(90,bpb=.81)):
            a=b.judge(dict(Dense=obs(100,1.25),Key=k,TreeRandom=obs(90)))
            self.assertEqual(a['decision'],'negative')
            self.assertEqual(a['comparisons']['Key']['random']['ci'],[0.,0.])


if __name__=='__main__':
    unittest.main()
