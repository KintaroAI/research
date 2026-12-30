"""Unit checks for F325. No network, GPU or archived models needed."""
import unittest

import numpy as np

import suffix_panel
import suffix_probe as probe

eq=np.testing.assert_array_equal


class SuffixTests(unittest.TestCase):
    def test_balanced_folds(self):
        for n in (72,104,136):
            gaps=np.arange(n*3)//n*64+96
            rows=dict(names=[{'gap':g} for g in gaps],text=[{}]*2112)
            packet=dict(context=np.zeros((3*n,2,288),dtype='u2'),
                        answers=np.repeat(np.arange(3*n)[:,None],2,axis=1),
                        text=np.broadcast_to(np.arange(2112)[:,None],(2112,320)))
            packet['context'][np.arange(n*3),1,287-gaps]=1
            pilot=[[],[]]
            for flag in (True,False):
                h,t,a,c=probe.fold(rows,packet,flag)
                self.assertEqual(len(a),24 if flag else 3*(n-8))
                eq(c,287-gaps[a[:,0]])
                eq(t[:,0],h[:len(t),0])
                self.assertEqual(h.shape,(len(t)+2*len(a),288))
                for old,col in zip(pilot,(a,t),strict=True):
                    self.assertFalse(set(old)&set(col[:,0]))
                    old.extend(col[:,0])
            self.assertEqual([len(set(u)) for u in pilot],[3*n,2112])
            self.assertEqual(suffix_panel.partition(n+4),n)

    def test_exact_read(self):
        seq=np.arange(288)[None].repeat(4,axis=0)
        blocks,tail=probe.split(seq)
        seq[:]=0
        rows=probe.select(blocks,tail,np.array([0,1,2,0]))
        self.assertEqual(rows.shape,(4,160))
        eq(rows[:,0],[0,64,128,0])
        eq(rows[:,63],[63,127,191,63])
        eq(rows[:,64:],np.arange(192,288)[None].repeat(4,axis=0))
        with self.assertRaises(AssertionError):
            probe.select(blocks,tail,np.array([0,1,2,-1]))

    def test_priorities(self):
        priorities=probe.priorities(3,25)
        eq(np.sort(priorities,axis=1),np.tile(np.arange(3),(53,1)))
        eq(priorities[3::2],priorities[4::2])
        eq(probe.ranking(np.zeros((53,3)),priorities),priorities.argmin(1))

    def test_equal_margin(self):
        scores=np.array([[250,201,230],[249,200,230],[130,150,160],[221,221,200]])
        pr=np.tile([1,0,2],(4,1))
        eq(probe.ranking(scores,pr,20),[0,2,2,1])
        with self.assertRaises(AssertionError):
            probe.ranking(np.full((4,3),np.nan),pr)

    def test_controls(self):
        bank=dict(priority=np.tile(np.arange(3),(3,1)),
                  bits=np.tile([121,110,104],(3,1)),
                  surface=np.tile([.1,.4,.2],(3,1)),
                  cosine=np.tile([.3,.3,.7],(3,1)),
                  intro=np.array([0,2,0]),
                  price=np.array([[200,197,200],[198,199,200],[180,182,188]])[:,:,None])
        out=probe.pick(bank)
        for name,col in dict(Guard=[2]*3,Sign=[0]*3,Float=[2]*3,Trigram=[1]*3,
                             Likelihood=[1,2,0],Intro=[0,2,0]).items():
            eq(out[name],col)

    def test_lexical_boundaries(self):
        pieces=[b' . ',b' named ',b'Bob',b' CALLED',b' Lilly',b' renamed ']
        x=np.zeros((4,288),dtype='u2')
        x[:,1:3]=[1,2]
        x[1,63:65]=[1,2]
        x[2,191:193]=[3,4]
        x[3,77:79]=[5,4]
        eq(probe.intro(x,pieces),[0,1,2,0])

    def test_trigram_case(self):
        pieces=[b'x',b'Hello',b'HELLO',b'y']
        x=np.zeros((1,288),dtype='i8')
        x[0,64:128]=1
        x[0,192:]=2
        eq(probe.char3(*probe.split(x),pieces),[[0,1,0]])

    def test_keys_and_signs(self):
        x=np.zeros((7,2,256),dtype='f2')
        x[:3,:,0]=1
        x[3:6,:,1]=1
        x[6,:,2]=1
        wire=x.reshape(len(x),512).view('u1')
        q=probe.key(wire[:6],wire[6:],6)
        self.assertEqual(q.shape,(1,512))
        np.testing.assert_allclose(q[0,:3],np.array([.5,.5,-1])/np.sqrt(3))
        packed=probe.signs(q)
        margin=packed.copy()
        margin[:,0]^=15
        eq(probe.signed_scores(np.vstack([margin,packed,~packed]),packed),[[380,384,0]])
        with self.assertRaises(AssertionError):
            probe.key(wire[:1],wire[:1],1)

    def test_paired_criteria(self):
        choices=np.array([2,2,0,0,0,2,2,2])
        a=dict(names=np.array([[[2,1],[1,2]],[[1,0],[0,1]],[[2,2],[1,2]]]),
               cost=np.ones((2,32)),pred=np.zeros((2,32)))
        rec,m=probe.report([a],a['pred'],np.array([14,88,140]),[choices])
        self.assertEqual(rec['wins'],2)
        self.assertEqual(rec['stable_wins'],1)
        self.assertEqual(rec['located'],2)
        self.assertEqual(rec['changed'],1)
        eq(m['stable'],[1,0,0])
        with self.assertRaises(AssertionError):
            probe.report([a],a['pred'],np.array([88,88,140]),[choices])

    def test_exact_random_average(self):
        views=[]
        addresses=[]
        for j in range(3):
            x=np.zeros((3,2,2))
            x[j]=np.eye(2)
            views.append(dict(names=x))
            addresses.append(np.full(6,j))
        rec,detail=probe.report(views,None,np.array([0,64,128]),addresses)
        self.assertEqual(rec['wins'],1)
        eq(detail['wins'],np.repeat(1/3,3))

    def test_stratified_and_decisions(self):
        x=np.repeat([0.,1.,-1.],8)
        self.assertEqual(probe.interval(x,3),dict(estimate=0,ci95=[0,0]))
        self.assertEqual(probe.boundary_checks(),6)


if __name__=='__main__':
    unittest.main()
