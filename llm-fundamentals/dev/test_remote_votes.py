import unittest

import remote_votes as votes


class TestVotes(unittest.TestCase):
    def test_policy(self):
        choices=set()
        for a in votes.ARMS:
            name,mass,layers=votes.policy(a)
            op=name+('Log' if mass else '')
            self.assertIn(op,votes.offset.MODES)
            choices.add((name,mass,layers))
            count=votes.src.slots('Wide4',8192)
            for i in layers:
                count+=8*(8192-(5 if i==4 else 2)*128)
            self.assertEqual(count,votes.offset.slots(op,8192,layers))
        self.assertEqual(len(choices),13)

    def test_split_decision(self):
        def row(bpb,n=100):
            return dict(text=dict(bpb=bpb,windows=[bpb]*32),medium=dict(both=n))
        base={a:row(1.5) for a in votes.ARMS}
        base.update(Dense=row(1.),Wide4=row(2.),MeanMass=row(1.1,80),ZeroMass=row(1.1,0))
        fixture={'1461':base,'1462':base.copy()}
        self.assertEqual(votes.summary(fixture)['mechanisms'],dict(content=False,mass=True))
        fixture['1462']['MeanMass']=row(1.01,79)
        self.assertEqual(votes.summary(fixture)['decision'],'negative')
        fixture['1461']['MeanMass']=row(1.01,80)
        fixture['1462']['MeanMass']=row(1.01,80)
        self.assertEqual(votes.summary(fixture)['decision'],'success')


if __name__=='__main__':
    unittest.main()
