"""F375. Keep the F372 controls and test block and position sensitivity."""
import unittest

import numpy as np
import actor_checks as checks
import audit375
from test_subword_binding import Tests as Previous


class Dummy:
    def encode(self,text):
        self.ids=[checks.WORDS.index(text.strip())+100]
        return self

    def decode(self,ids):
        return ' '+checks.WORDS[ids[0]-100]


class More(unittest.TestCase):
    def test_conditional(self):
        checks.controls()

    def test_sensitivity(self):
        x=np.zeros((1024,2,8),dtype=int)
        y=np.zeros((4608,8),dtype=int)
        y[[2216,2221],1]=1
        masks=checks.subsets(x,y)
        hit=np.arange(2048)%2
        trace={'x-hit':hit,'x-actor':np.ones((2048,2))}
        split=checks.strata(trace,masks,['x'])
        self.assertEqual(split['Block']['x']['n'],16)
        self.assertEqual(split['Clean']['x']['rate'],.5)
        audit375.subset(masks,trace,split)
        y[600,1]=1
        with self.assertRaises(AssertionError):
            checks.subsets(x,y)

    def test_qualify(self):
        x={}
        for k,n in (('Original',256),('Fresh',1024),('Shift',1024)):
            x[k]=np.zeros((n,2,8),dtype=int)
            x[k][:,:,4]=np.repeat(100+np.arange(8),n//8)[:,None]
        y=np.vstack(list(x.values())).reshape(-1,8)
        y[0,0]=1
        y[516,4]=1
        y[3000,1]=1
        metrics=checks.readings(Dummy(),x,y)
        self.assertEqual(metrics['Original-actors'],(1,512))
        self.assertEqual(metrics['Fresh-nouns'],(1,2048))
        self.assertEqual(metrics['Shift-actors'],(1,2048))
        self.assertEqual(metrics['Fresh-complete'],(2047/2048,2048))


if __name__=='__main__':
    unittest.main()
