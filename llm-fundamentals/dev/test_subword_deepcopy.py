"""F324. CPU controls for stream order, exposure and decision logic."""
import unittest
import numpy as np
import subword_deepcopy as task
import audit324
import audit279


class ContinuationTests(unittest.TestCase):
    def test_replacements(self):
        # Out-of-vocabulary sentinels make every replacement distinguishable.
        source = np.arange(10000,11000,dtype='<u2')
        starts = np.array([[0,10,400,744],[0,20,300,744]])
        rows,counts = task.prepare(source,starts)
        np.testing.assert_array_equal(rows['Plain'],np.stack([source[i:i+256] for i in starts.flat]))
        diff = rows['Random']!=rows['Plain']
        self.assertTrue((rows['Random'][diff]<10000).all())
        self.assertTrue((diff.reshape(-1,64).sum(1)==8).all())
        self.assertEqual(counts['changed'],8*32)
        self.assertFalse(np.array_equal(rows['Random'][0],rows['Random'][4]))
        np.testing.assert_array_equal(source,np.arange(10000,11000,dtype='<u2'))

    def test_audit(self):
        # Cross the chunk boundary with repeated and overlapping natural words.
        source = np.arange(10000,dtype='<u2')
        starts = np.random.default_rng(101).integers(9745,size=(357,8))
        rows,counts = task.prepare(source,starts)
        self.assertEqual(audit324.replay_inputs(source,starts.ravel()),counts)
        self.assertNotEqual(counts,task.prepare(source,starts[::-1])[1])
        self.assertEqual({len(a) for a in rows.values()},{starts.size})

    def test_decision(self):
        good = dict(clean=dict(acc=.95),shuffle=dict(acc=.01))
        levels = [good.copy() for _ in range(6)]
        pair = dict(token256=dict(estimate=.02,ci95=[.001,.04]))
        train = {k:dict(steps=60000,reason='complete') for k in task.FITS}
        check = lambda: task.decision(pair,levels,train)[0]
        self.assertEqual(check(),'success')
        for field,fail in [('estimate',.0199),('ci95',[0.,.04])]:
            old = pair['token256'][field]
            pair['token256'][field] = fail
            self.assertEqual(check(),'negative')
            pair['token256'][field] = old
        levels[3]['clean'] = dict(acc=.949)
        self.assertEqual(check(),'negative')
        levels[3] = good
        levels[2]['shuffle'] = dict(acc=.90)
        self.assertEqual(check(),'negative')
        train['Plain']['steps'] = 10000
        self.assertEqual(check(),'inconclusive')

    def test_nested_units(self):
        ids = np.arange(4*256).reshape(4,-1)
        predictions = {k:np.tile(ids,(6,1,1)) for k in (*task.FITS,'Start','F279')}
        predictions['Start'][5] += 1
        predictions['Plain'][4:,0,:128] += 1
        levels = [dict(clean=dict(acc=1.),shuffle=dict(acc=0.))]*6
        arms = {k:dict(levels=levels) for k in predictions}
        training = {k:dict(steps=60000,reason='complete') for k in task.FITS}
        result = task.compare(predictions,ids,arms,training,0)
        self.assertEqual(result['paired']['exact128']['estimate'],1/8)
        self.assertEqual(result['paired']['exact256']['estimate'],1/4)
        self.assertEqual(result['paired']['token256']['estimate'],1/8)
        self.assertEqual(result['decision'],'negative')
        audit324.contrasts(predictions,ids,result)
        result['paired']['token256']['ci95'][0] = .1
        with self.assertRaises(AssertionError):
            audit324.contrasts(predictions,ids,result)

    def test_stop(self):
        weak,good = [dict(acc=.02,shuffle=.01)]*6,[dict(acc=.91,shuffle=.02)]*6
        h = {'5000':weak,'10000':weak,'20000':good,'30000':good}
        self.assertEqual(audit279.stop(h,10000),'short_depths')
        h['10000'] = good
        self.assertEqual(audit279.stop(h,10000),'complete')
        self.assertEqual(audit279.stop(h,30000,True),'budget')


if __name__=='__main__':
    unittest.main()
