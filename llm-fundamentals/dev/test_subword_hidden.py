"""Tests of chronology-free retrieval and the precommitted F355 screen."""
import unittest
import numpy as np

import hidden_lookup as lookup
import hidden_probe as probe


def ordering():
    q=np.eye(3,dtype='f4')
    bank=np.repeat(q,300,axis=0)
    found,score=lookup.scan(q*8,bank)
    np.testing.assert_array_equal(found,np.arange(900).reshape(3,-1)[:,:256])
    np.testing.assert_array_equal(score,np.ones_like(score))


def mass():
    score=np.array([[.9,.4],[.8,.8]])
    labels=np.array([[2,4],[4,2]])
    truth=np.array([2,2])
    np.testing.assert_allclose(lookup.count(score,labels,truth,0),[.5,.5])
    np.testing.assert_allclose(lookup.count(score,labels,truth,80),[1.,.5])
    score+=2
    np.testing.assert_allclose(lookup.count(score,labels,truth,20),[1/(1+np.exp(-10)),.5])


def choose():
    grid=np.ones((9,8))
    x=probe.choose(grid)
    assert x['Tuned']==x['Hidden10']==dict(weight=0.,policy='k10b0',rule=0)
    grid[6,3]=grid[3,3]=grid[0,4]=0.
    x=probe.choose(grid)
    assert x['Tuned']['weight']==.01 and x['Tuned']['policy']=='k64b0'
    assert x['Hidden10']['weight']==.02
    grid[1,3]=grid[2,3]=0
    assert probe.choose(grid)['Tuned']['policy']=='k10b20'


def rejection():
    y=probe.pilot(np.ones(32),np.zeros((32,9,2)))
    assert y['Tuned']['weight']==y['Hidden10']['weight']==0.


def screen():
    def tag(a=.005,b=.001,w=.01,l=.0005):
        return probe.verdict(dict(weight=w,gain=dict(estimate=a,ci95=[l,.01]),
                                  over_permuted=dict(estimate=b,ci95=[l,.01])))
    assert tag()=='success' and tag(l=0)=='inconclusive'
    assert tag(a=.0049)==tag(w=0)==tag(b=0)=='negative'


class Hidden(unittest.TestCase):
    def test_ordering(self):ordering()
    def test_mass(self):mass()
    def test_grid(self):choose()
    def test_reject(self):rejection()
    def test_screen(self):screen()


if __name__=='__main__':
    unittest.main()
