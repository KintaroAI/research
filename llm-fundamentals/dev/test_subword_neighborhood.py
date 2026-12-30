import unittest

import numpy as np
import fresh_gallery as fg
import neighborhood_probe as q
from subword_neighborhood import field_count


class Neighborhood(unittest.TestCase):
    def test_oracles(self):
        word,pos=fg.sampler().schedule()
        markers=np.arange(1,33).reshape(8,4)
        ids=np.zeros((*pos.shape,16),dtype=int)
        np.put_along_axis(ids,pos[...,None],markers[np.arange(8),word][...,None],3)
        d=dict(ids=ids,pos=pos,word=word,markers=markers,neutral=99)
        q.controls(d)
        x=np.broadcast_to(np.eye(32)[np.arange(768)%8*4+word.ravel()],(2,768,32))
        np.testing.assert_array_equal(q.averages(x,d),np.broadcast_to(np.eye(32),(2,2,32,32)))
        self.assertRaises(AssertionError,fg.layout,dict(d,word=(word+1)%4))

    def test_matching(self):
        ids=np.tile(np.arange(32),(1536,1))
        ids[0]=np.roll(ids[0],1)
        count=field_count(ids)
        self.assertEqual(count[0,0,1],0)
        self.assertEqual(count[1,0,1],32)

    def test_ties(self):
        row=np.array([[11.,10.,9.,8.,7.,6.,5.,4.,3.,2.,2.,2.,1.]])
        val=fg.topk(row,row==2,10)
        self.assertAlmostEqual(val[0],.1)


if __name__=='__main__':unittest.main()
