from itertools import permutations
import unittest

import numpy as np

import breadth_probe as probe


def fixture():
    markers = np.arange(32).reshape(8,4)
    pos = np.full(probe.SHAPE,4)
    pos[::2,1] = pos[1::2,0] = 11
    ids = np.full((*probe.SHAPE,16),50,dtype='<u2')
    schedule = np.repeat(np.array(list(permutations(range(4),2))),4,axis=0)
    np.put_along_axis(ids,pos[...,None],(4*np.arange(8)+schedule[:,:,None])[...,None],3)
    return dict(ids=ids,markers=markers,pos=pos,neutral=np.array(49))


def controls():
    data = fixture()
    x = probe.edit(data)
    c = np.take_along_axis(x,data['pos'][None,...,None],4)[...,0]//4
    c[1] = 0
    sim = probe.cross(np.eye(8)[c],np.zeros(8))
    scores = probe.performance(sim,source=x[0],decoded=x[0],pos=data['pos'])
    for k in ('intact','rotated','fixed','joint','marker_return'):
        assert scores[k]['estimate']==1
    assert scores['neutral']['estimate']==.125
    assert probe.performance(sim[...,::-1])['intact']['estimate']==0
    assert probe.performance(sim*0)['intact']['estimate']==.125


class Breadth(unittest.TestCase):
    def test_choices(self):
        controls()

    def test_family_shift(self):
        data = fixture()
        data['ids'][:,1] = np.roll(data['ids'][:,1],1,axis=1)
        with self.assertRaises(AssertionError):
            probe.edit(data)

    def test_donor(self):
        x = fixture()
        sim = np.tile(np.eye(8),(9,48,2,1,1))
        s = probe.performance(sim,None,x['ids'],np.roll(x['ids'],1,axis=2),x['pos'])
        self.assertEqual(s['intact']['estimate'],1.)
        self.assertEqual(s['marker_return']['estimate'],0.)
        self.assertEqual(s['joint']['estimate'],0.)

    def test_lexical(self):
        x = fixture()
        pieces = [(' term'+str(i)).encode() for i in range(51)]
        scores = probe.lexical(probe.edit(x),pieces,np.ones(51),x['pos'])
        self.assertEqual(scores['Trigram'].shape,(9,48,2,8,8))
        self.assertEqual(probe.performance(scores['Frequency'])['intact']['estimate'],.125)

    def test_differences(self):
        x = np.tile(np.eye(8),(9,48,2,1,1))
        x[1] = 0
        ids = fixture()
        vectors = np.arange(9*768).reshape(9,48,2,8,1)
        correct = probe.performance(x,vectors,ids['ids'],ids['ids'],ids['pos'])
        chance = probe.performance(x*0)
        a = dict(Adjacent=correct,Protected=correct,Rotate=chance,Mean=chance,Trigram=chance)
        self.assertEqual(probe.decide(a)[1],dict(Adjacent=True,Protected=True,combined=False))
        correct['variance'] = 0
        self.assertFalse(probe.decide(a)[1]['Adjacent'])


if __name__=='__main__':
    unittest.main()
