import unittest
import block_writing as b


class TestBlocks(unittest.TestCase):
    def test_curriculum(self):
        for order in b.DIRECTIONS:
            pair=next(p for p in b.mw.PAIRS if p in (order,order[::-1]))
            self.assertCountEqual(b.mw.schedule(pair),list(b.mw.schedule(order[0]))+
                                  list(b.mw.schedule(order[1])))

    def test_gate(self):
        result = {f'512-{i}':{'scores':dict(filter=dict(old=2.,new=2.,all=2.),
                                            final=dict(old=2.2,new=2.,all=2.1),
                                            joint=dict(all=2.))} for i in (0,1)}
        self.assertTrue(b.decision(result)['passed'])
        for k,x in [('old',2.09),('new',1.96),('all',2.01)]:
            f=result['512-1']['scores']['final']
            saved=f[k]
            f[k]=x
            self.assertFalse(b.decision(result)['passed'])
            f[k]=saved
