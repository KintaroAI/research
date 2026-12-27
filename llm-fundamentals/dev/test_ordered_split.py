import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import unittest

import ordered_split as run


class Ordered(unittest.TestCase):
    def test_delays_past_one_block(self):
        rows=np.full((6272,129),32,dtype=np.uint8)
        for delay in (32,64,75,83,128):
            t=6144+delay
            values=np.zeros((6272,2))
            counts=np.zeros_like(values,dtype=int)
            values[t-32:,0]=10.
            counts[t-32:,0]=np.arange(1,len(counts)-t+33)
            alarm=SimpleNamespace(t=t,first=t,base=SimpleNamespace(threshold=[5.]))
            control=dict(cases={'SG':dict(chain=run.te.digest(rows.tobytes()),
                          All=dict(first=t,start=t-31,passed=True,longest_before=0,limit=5.,delay=delay))})
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)
                np.savez(path/'scores.npz',**{'ordered-SG-scores':values,'ordered-SG-streaks':counts})
                obs=run.confirm(rows,alarm,values[:t,0],counts[:t,0],path,'SG',control)
                self.assertEqual(obs['delay'],delay)
                self.assertEqual(obs['alarm']['streak'],32)
                counts[t-3,0]-=1
                with self.assertRaises(AssertionError):
                    run.confirm(rows,alarm,values[:t,0],counts[:t,0],path,'SG',control)

    def test_delayed_first_prediction(self):
        for delay in (75,83):
            n=run.cold.END-delay
            log={k:np.zeros(n) for k in ('choice','best','routed','saved','live')}
            log['choice'][:5]=1
            summary=run.cold.summarize(log,'SG',delay)
            self.assertEqual(summary['second']['length'],run.ROWS-delay)
            self.assertEqual(summary['second']['saved_updates'],5)
            self.assertEqual(summary['returns']['length'],2048)
            self.assertEqual(summary['returns']['saved_updates'],0)

    def test_order_preserves_all_targets(self):
        v=np.arange(run.ROWS*128+1,dtype=np.int64).astype(np.uint8)
        data={k:v.tobytes() for k in 'SGH'}
        rows,_=run.pc.bc.f60.batches(data,None)
        for x in rows.values():
            self.assertEqual(v.tobytes(),x[0,:1].tobytes()+x[:,1:].tobytes())
            np.testing.assert_array_equal(x[1:,0],x[:-1,-1])
