"""F381 synthetic tests for storage, matched controls, training and recursive descent."""
import unittest

import numpy as np
import torch

import audit381
import subword_traverse as task
import traverse_path as path

eq = np.testing.assert_array_equal


class Storage(unittest.TestCase):
    def test_exact_budget_and_invalid_codes(self):
        rows = np.random.default_rng(1).integers(10000,size=(48,128))
        rows[0] = 9999
        rows[1] = 0
        packet = path.literal(rows)
        self.assertEqual(packet.nbytes,48*192)
        keys,answers = path.unpack(packet)
        eq(keys,rows.reshape(-1,8,16)[:,:,:6])
        eq(answers,rows.reshape(-1,8,16)[:,:,8:])
        modified = rows.copy().reshape(-1,8,16)
        modified[:,:,6:8] = 42
        eq(packet,path.literal(modified.reshape(-1,128)))
        for sl in (slice(10),slice(10,24)):
            damaged = packet.copy()
            damaged[0,sl] = 255
            with self.assertRaises(AssertionError):
                path.unpack(damaged)

    def test_collisions_and_ties(self):
        ids = np.arange(128).reshape(1,8,16)
        ids[0,1,:6] = ids[0,0,:6]
        ids[0,3,:8] = ids[0,2,:8]
        q = ids[:,:,:8]
        keys,answers = path.unpack(path.literal(ids.reshape(1,-1)))
        loc = path.prefix(q,keys)
        eq(loc,[[0,0,2,2,4,5,6,7]])
        eq(path.prefix(q,q),[[0,1,2,2,4,5,6,7]])
        eq(path.unique(q),[[1,1,0,0,1,1,1,1]])
        eq(task.read(answers,loc)[0,3],answers[0,2])
        eq(loc,audit381.lookup(q,keys))

    def test_wrong_queries(self):
        cues = np.arange(16*64,dtype='i8').reshape(16,8,8)
        wrong = path.wrong(cues)
        eq(wrong,audit381.partner(cues))
        self.assertEqual((wrong==cues).sum(),0)
        eq((wrong//64)[:,0,0],(np.arange(16)+8)%16)
        slots = wrong[:,:,0]//8%8
        eq((slots==np.arange(8)).sum(0),np.full(8,2))
        eq(np.sort(slots,axis=0),np.repeat(np.arange(8),2)[:,None].repeat(8,axis=1))


class Paths(unittest.TestCase):
    def test_known_answers(self):
        # Every level favors the binary digit of the true address.
        matrix = torch.zeros(1,8,7,2)
        for i in range(8):
            for d,(lo,hi) in enumerate(path.LEVELS):
                matrix[:,i,lo:hi,i>>(2-d)&1] = 3.
        for width in (1,2):
            eq(path.replay(matrix,width),[np.arange(8)])
            eq(audit381.decisions(matrix.numpy(),width)[0],[np.arange(8)])
            eq(path.replay(matrix*0,width),torch.zeros(1,8,dtype=torch.long))

    def test_beam_recovers_weaker_side(self):
        matrix = torch.zeros(1,8,7,2)
        matrix[:,:,0,0] = .25
        matrix[:,:,2,1] = 4
        matrix[:,:,6,1] = 4
        eq(path.replay(matrix,1),np.zeros((1,8)))
        eq(path.replay(matrix,2),np.full((1,8),7))
        for width in (1,2):
            random = torch.randn(200,8,7,2)
            eq(path.replay(random,width),audit381.decisions(random.numpy(),width)[0])

    def test_keys_and_gradients(self):
        values = torch.randn(12,15,512)
        net = path.Router(path.standardize(values))
        output = net.keys(values[:,7:],3)
        self.assertEqual(output.shape,(96,3,128))
        torch.testing.assert_close(output.norm(dim=-1),torch.ones(96,3))
        loss,*acc = path.update(net,values)
        loss.backward()
        self.assertEqual(len(acc),3)
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)

    def test_thresholds(self):
        history = {'2000':.2499,'4000':.247}
        self.assertTrue(task.stop(history,4000,False))
        self.assertFalse(task.stop(history,4000,True))
        history['4000'] = .25
        self.assertFalse(task.stop(history,4000,False))
        slots = np.tile(np.arange(8),(16,1))
        rows = {'Three':dict(found=60,joint=14),'ThreeOracle':dict(joint=20)}
        readers = dict(Three=slots,Shuffled=(slots+1)%8,Wrong=(slots+2)%8)
        training = {k:dict(reason='complete') for k in readers}
        self.assertEqual(task.compare(rows,readers,training,100)['decision'],'success')
        rows['Three']['joint'] -= 1
        self.assertEqual(task.compare(rows,readers,training,100)['decision'],'negative')
        training['Shuffled']['reason'] = 'timeout'
        self.assertEqual(task.compare(rows,readers,training,100)['decision'],'inconclusive')


if __name__=='__main__':
    unittest.main()
