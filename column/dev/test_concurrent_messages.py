"""C79 chronology, feedforward inputs, stale reports and gates on synthetic data."""
import unittest

import check_concurrent_messages as audit
import concurrent_messages as p
from test_reopen_links import examples


class Concurrent(unittest.TestCase):
    def test_all_predictions_precede_feedback(self):
        events = []
        class Spy:
            def __init__(self,name):
                self.name = name
            def predict(self,x):
                events.append((self.name,x))
                return [0,1]*4
            def feedback(self,bits):
                events.append((self.name,bits))
        low,top,oracle = [Spy(k) for k in 'LTO']
        lower = [1,0]*4
        noise = [1]*16
        order = list(range(23,-1,-1))
        z,truth = p.step((low,top,oracle),[0]*24,noise,order,lower,[0]*8)
        self.assertEqual([k for k,_ in events],list('LTOLTO'))
        self.assertEqual(z,[1]*16+[1,0]*4)
        self.assertEqual(truth,[1]*16+[0,1]*4)
        self.assertEqual(events[1][1],z)
        self.assertEqual(events[2][1],truth)
        self.assertEqual(events[3][1],[False]*8)
        self.assertEqual(events[4][1],[True,False]*4)
        self.assertEqual(events[5][1],[True,False]*4)

    def test_layer_and_independent_histories(self):
        rows = (examples()*4)[:2048]
        fixed = [[0,1,2,3] for _ in range(8)]
        baseline,_ = p.six.train('Six',rows[:1024],fixed)
        layer = p.Layer(fixed)
        for t,(x,y) in enumerate(rows,1):
            guess = layer.predict(x)
            if t==1:
                with self.assertRaises(AssertionError):
                    layer.predict(x)
            layer.feedback(p.correct(guess,y))
            if not t%128 and t<2048:
                layer.revise(t)
        rec = layer.record()
        self.assertEqual(baseline['end'],rec['stages']['1024']['before'])
        self.assertEqual(baseline['trace'],[h[:1024] for h in rec['trace']])
        live = p.old.events(rec,rows)
        entries = p.inspect(rec,rows,live,list(range(8)),1,fixed)
        for block in entries[0]["blocks"]:
            block["test"] = 0  # Frozen scores are checked separately.
        raw = [x+y for x,y in rows]
        audit.replay(rec,raw,fixed[0],0,list(range(8)),1,entries[0])
        entries[0]['blocks'][0]['votes']['wrong'] += 1
        with self.assertRaises(AssertionError):
            audit.replay(rec,raw,fixed[0],0,list(range(8)),1,entries[0])

    def test_history_counts_wrong_xor_even_if_leader_different(self):
        rows = [([0]*24,[1]*8)]*128
        rec = dict(trace=[[[[1,0],'0000',False,0]]*128 for _ in range(8)],
                   end=dict(leaders=[[1,'0000',False,0]]*8))
        live = p.old.events(rec,rows)
        log = p.inspect(rec,rows,live,list(range(8)),1,[list(range(4))]*8)
        self.assertEqual(log[0]['blocks'][0]['votes']['wrong'],128)
        self.assertEqual(log[0]['blocks'][0]['bad'],128)
        self.assertIsNone(log[4]['blocks'][0]['votes'])

    def test_each_clock_independent(self):
        rows = {k:dict(late=dict(errors=0),final=dict(errors=0),swaps=dict(conflicts=2000,
            joint=1600,noise_flips=409),paths=[True]*6+[False]*2,bottom=7) for k in p.POINTS}
        self.assertTrue(all(v['passed'] for v in p.decide(rows)['clocks'].values()))
        rows['Concurrent1024']['final']['errors'] = 410
        verdict = p.decide(rows)
        self.assertFalse(verdict['clocks']['1024']['passed'])
        self.assertTrue(verdict['clocks']['2048']['passed'])
        rows['Oracle2048']['swaps']['joint'] = 1599
        self.assertFalse(p.decide(rows)['clocks']['2048']['references'])


if __name__=='__main__':
    unittest.main()
