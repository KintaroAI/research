from unittest import TestCase
import torch
from cell_curiosity import Group,train_step
from practice_frequency import corrected
from live_practice import corrected_table,choose,practice


class LiveTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(44)

    def test_choices(self):
        scores=torch.tensor([[0.,1.,1.],[0.,1.,0.]])
        self.assertEqual(choose('Random',1,scores,scores),0)
        self.assertEqual(choose('Shared',1,scores,scores),1)
        self.assertEqual(choose('Periodic',4,scores,scores),0)
        self.assertEqual(choose('Periodic',5,scores,scores),1)
        self.assertEqual(choose('Corrected',5,scores,torch.roll(scores,1,1)),2)
        self.assertEqual(choose('Corrected',5,scores,scores*0),0)
        with self.assertRaises(ValueError):
            choose('Shared',0,scores,scores)

    def test_votes(self):
        counts=torch.randint(1,9,(4,8,4)).double()
        counts[0,0] = 1
        counts[2,1,:3] = 1
        reference=torch.stack([corrected(c,'Adjusted') for c in counts])/counts.sum(2,keepdim=True)
        self.assertTrue(torch.equal(corrected_table(counts),reference))

    def test_shared_exact(self):
        a=[Group(),Group()]
        torch.manual_seed(44)
        b=[Group(),Group()]
        for t in range(1,33):
            x=torch.randn(8,16)
            asked=[]
            def reveal(s,i):
                asked.append((s,i))
                return (s+i+t)%4
            out=practice(a,'Shared',t,x,reveal)
            self.assertEqual(asked,[(0,out['chosen']),(1,out['chosen'])])
            ref=train_step(b,x,reveal,'Shared',t)
            for k in ('scores','winners','answers'):
                self.assertEqual(out[k],ref[k])
            self.assertEqual(ref['chosen'],[out['chosen']]*2)
        self.assertEqual([g.state() for g in a],[g.state() for g in b])
