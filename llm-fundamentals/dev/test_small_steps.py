import unittest
import torch
import small_steps as ss


class Small(unittest.TestCase):
    def test_resume(self):
        net=torch.nn.Linear(1,1)
        opt=ss.te.optimizer(net)
        net(torch.ones(1,1)).sum().backward()
        opt.step()
        new=ss.slow_resume(net,opt)
        ss.slow.compare(new.state_dict(),opt.state_dict())
        new.step()
        self.assertAlmostEqual(new.param_groups[0]['lr'],.0001)
        self.assertTrue(all(int(d['step'])==2 for d in new.state.values()))

    def test_gates(self):
        def row(total,cost):
            return dict(scores=dict(total=total,updates=2048),after={'S':dict(routed=cost)})
        arms=dict(frozen=row(2,1),random=row(2.1,3),winner=row(1.99,1.029))
        self.assertTrue(ss.st.decision(arms)['passed'])
        arms['winner']=row(2.,1.)
        self.assertFalse(ss.st.decision(arms)['passed'])
        arms['winner']=row(1.99,1.031)
        self.assertFalse(ss.st.decision(arms)['passed'])
