"""CPU packet boundaries, isolation, decisions and paired-name tests for F374."""
import unittest

import numpy as np

import audit374 as audit
import subword_usefulbits as app


class Checks(unittest.TestCase):
    def test_literal(self):
        for n,b in [(470,823),(544,952),(32,56)]:
            ids = np.arange(3072*n).reshape(3072,n)%10000
            packet = app.pack(ids)
            self.assertEqual(packet.shape,(3072,b))
            np.testing.assert_array_equal(ids,app.unpack(packet,n))
            if n==470:
                bad = packet.copy()
                bad[0,-1] |= 128
                with self.assertRaises(AssertionError):
                    app.unpack(bad,n)

    def test_huffman(self):
        rng = np.random.default_rng(6)
        freq = [10,6,4,1,0]
        x = rng.integers(5,size=(12,544))
        np.testing.assert_equal(audit.expected_huffman(freq,x),app.huffman(x,freq))

    def test_isolation(self):
        ids = np.zeros((2,512),dtype='i8')
        cue = np.array([63])
        ids[0,64] = 5
        self.assertEqual(app.isolation(ids,cue,128),1)
        with self.assertRaises(AssertionError):
            app.isolation(ids,cue,64)
        ids[0,64] = 0
        ids[0,63] = 12
        self.assertEqual(app.isolation(ids,cue,64),0)

    def test_recount(self):
        x = np.zeros((3072,544),dtype='<u2')
        x[2048::2,127] = 4
        y = np.zeros((2048,32),dtype='<u2')
        names = -np.ones((512,2,2))
        names[:,0,1] = -3
        names[:200,1,0] = -2
        answer = dict(names=names,cost=y.astype(float),pred=y,ids=x)
        full = np.arange(512)<200
        cues = np.full(512,127)
        item,loss = app.score('Full',answer,x,x,y,cues,full)
        check,wins,cost = audit.recount(answer,'Full',x,y,cues,None)
        self.assertEqual(item,check)
        self.assertEqual(item['wins'],200)
        self.assertEqual(item['cue'],512)
        np.testing.assert_array_equal(wins,loss['names'])
        np.testing.assert_array_equal(cost,loss['cost'])

    def test_margins(self):
        app.limits()


if __name__=='__main__':
    unittest.main()
