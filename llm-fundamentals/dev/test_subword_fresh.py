import unittest
import numpy as np
import fresh_gallery as fg
import subword_categories as original


class Fresh(unittest.TestCase):
    def test_sampler(self):
        s=fg.sampler()
        self.assertTrue(set(original.WORDS).isdisjoint(s.WORDS))
        self.assertTrue({'leaf','leaves','princesses','feet'}.issubset(s.ALL_FORMS))
        self.assertTrue(s.POSSIBLE.search('A cute elephant!'))
        self.assertIsNone(s.POSSIBLE.search('An elephantine construction.'))

    def test_pool(self):
        word,pos=fg.sampler().schedule()
        markers=np.arange(1,33).reshape(8,4)
        ids=np.zeros((*pos.shape,16),dtype=int)
        np.put_along_axis(ids,pos[...,None],markers[np.arange(8),word][...,None],3)
        fields=dict(ids=ids,pos=pos,word=word,markers=markers,neutral=99)
        fg.controls(fields)
        self.assertEqual(np.count_nonzero(fg.clean_and_neutral(fields)==99),768)
        w=fg.layout(fields)[0]
        sim=np.equal.outer(w,w).astype(float)
        _,tr=fg.scores(np.stack((sim,sim)),fields)
        np.testing.assert_allclose(tr[:,1],36/372)

    def test_tie(self):
        x=np.array([[4.,3.,3.,1.]])
        good=np.array([[True,True,False,False]])
        self.assertEqual(fg.topk(x,good,2)[0],.75)


if __name__=='__main__':unittest.main()
