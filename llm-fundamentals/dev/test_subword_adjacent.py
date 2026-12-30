"""F299 CPU checks. All fields are synthetic, with no writer or data dependencies."""
from copy import deepcopy
import unittest
import numpy as np
import torch

import adjacent_probe as probes
import bridge_probe
import keep_reader
import synopsis_gallery as gallery


def animals(kind):
    labels = np.arange(336)%4
    other = np.arange(336)//4%2
    code = dict(known=labels,tied=np.zeros(336,int),reversed=(labels+other)%4)[kind]
    slots = np.zeros((11,336,2,256),dtype='<f2')
    slots[:,np.arange(336),:,code] = 1.
    slots[1] = 0.
    slots[1,:,:,5] = 1.
    for i in range(4):
        slots[4+i] = 0.
        slots[4+i,:,:,i] = 1.
    wire = slots.view('u1').reshape(-1,1024)
    pool = np.ones((42,2,4,42),bool)
    pool &= np.arange(42)[None,None,None,:]%2==np.arange(42)[:,None,None,None]%2
    ids = np.broadcast_to(np.arange(336,dtype='<u2')[None,:,None],(11,336,16)).copy()
    return wire,dict(pool=pool,ids=ids)


def stories(kind):
    truth = np.array([[2,0,3,1],[3,1,0,2]])
    rival = truth[:,[1,0,3,2]]
    labels = dict(truth=truth,rival=rival,exact=np.tile([True,True,False,False],(2,1)))
    fields = {name:np.arange(8*n,dtype='<u2').reshape(2,4,n)
              for name,n in [('passage',64),('query',16)]}
    sim = np.eye(4)[truth if kind=='known' else rival]
    if kind=='tied':
        sim.fill(0)
    return sim,labels,fields


def ranking():
    """Each orientation, direction and matched or unrestricted ranking is checked."""
    for kind,four,two in [('known',1.,1.),('tied',.25,.5),('reversed',0.,0.)]:
        wire,panel = animals(kind)
        result,raw = probes.animals(wire,np.zeros(512),panel,panel['ids'][0])
        for subset in ('strict','full'):
            hit = result[subset]['intact']
            assert hit['directions']==hit['orientations']==[four]*2
            assert hit['estimate']==hit['joint']['estimate']==four and hit['uniform']==.25
            assert result[subset]['neutral']['estimate']==.25
            assert result[subset]['pool']['p5']['estimate']==four
        if kind=='known':
            assert result['full']['fixed']['estimate']==1.
            assert np.all(raw['nearest']%4==np.arange(336)[:,None]%4)
        sim,labels,fields = stories(kind)
        score = gallery.evaluate(sim,labels)
        read,_ = bridge_probe.readout(sim,labels,fields,fields)
        for key,want in [('four',four),('two',two),('exact_two',two)]:
            for side in ('estimate','forward','backward'):
                assert score[key][side]==want and read[key]['joint'][side]==want
                assert read[key]['available'][side]==1.
        labels['rival'].fill(-1)
        labels['exact'].fill(False)
        assert gallery.evaluate(sim,labels)=={'four':score['four']}


def fixture():
    def view(score):
        level = probes.family.interval(np.full(42,score))
        level.update(orientations=[score]*2,directions=[score]*2)
        full = dict(intact=level,pool=dict(p5=level),over_neutral=dict(ci95=[.01,.10]))
        return dict(full=full,spread=dict(collapsed=False))
    views = {k:view(.50 if k in ('Adjacent','Protected') else .25) for k in probes.ARMS+('Mean','Trigram','Next','Synopsis')}
    mem = {k:dict(token=.95 if k in ('on','nn') else .01)
           for k in ('on','nn','donor_on','donor_nn')}
    return views,dict(Protected=mem)


class TestAdjacent(unittest.TestCase):
    def test_rank_controls(self):
        ranking()

    def test_offsets(self):
        from audit299 import draw
        source = np.random.default_rng(299).integers(0,10000,500000,dtype='<u2')
        requests = np.random.default_rng(2991).choice(len(source)-79,1280*256,replace=False)
        for i,start,end in [(0,0,64),(256,64,80)]:
            a,b = requests[i:i+2]
            source[b+start:b+end] = source[a+start:a+end]
        offsets,rows = probes.draw(source)
        wanted,recovered = draw(source)
        np.testing.assert_array_equal(offsets,wanted)
        np.testing.assert_array_equal(rows,recovered)
        self.assertFalse(np.isin(requests[:512],offsets).any())
        self.assertEqual(len(np.unique(offsets)),1024*256)
        idx = np.array([0,1,511,1023])
        np.testing.assert_array_equal(rows[idx,:,64:],source[offsets[idx,:,None]+np.arange(64,80)])

    def test_detail_recount(self):
        from audit299 import story_votes
        for key in ('known','tied','reversed'):
            matrix,labels,fields = stories(key)
            output = {k:x.copy() for k,x in fields.items()}
            output['passage'][1,1,2] += 1
            details,raw = bridge_probe.readout(matrix,labels,fields,output)
            raw.update(qp=output['query'].reshape(-1,16),pp=output['passage'].reshape(-1,64))
            args = (matrix,labels['truth'],labels['rival'],labels['exact'],
                    gallery.evaluate(matrix,labels),raw,details,(fields['passage'],fields['query']))
            story_votes(*args)
            raw['four_query'][0,0,0] += 1
            with self.assertRaises(AssertionError):
                story_votes(*args)

    def test_schedule(self):
        order,index = probes.order(),keep_reader.partition()
        self.assertEqual(order.shape,(8192,))
        for epoch,part in enumerate(order.reshape(8,1024)):
            np.testing.assert_array_equal(np.sort(part),np.arange(1024))
            self.assertTrue((index[epoch*1024:(epoch+1)*1024]//32==epoch).all())
        np.testing.assert_array_equal(np.sort((order[:,None]*256+index).ravel()),np.arange(1024*256))

    def test_partner(self):
        from subword_adjacent import pair
        rows = torch.arange(256*80).reshape(256,80)
        for arm in probes.ARMS:
            left,right = pair(arm,rows)
            self.assertTrue(torch.equal(left,rows[:,:64]))
            expected = rows[:,-16:]
            if arm=='Rotate':
                expected = expected[(torch.arange(256)-1)%256]
                self.assertTrue((right!=rows[:,-16:]).all())
            self.assertTrue(torch.equal(right,expected))

    def test_protection_weights(self):
        z = torch.tensor([.1,.25,.55,1.25,2.],requires_grad=True)
        value = keep_reader.average(z[0],list(z[1:3]),list(z[3:]))
        value.backward()
        self.assertEqual(z.grad.tolist(),[1.]*5)
        self.assertAlmostEqual(value.item(),z.sum().item(),places=5)

    def test_decision(self):
        views,memory = fixture()
        assert probes.decision(views,memory)['combined']
        for field in ('accuracy','lower','sides','pool','neutral','spread','Rotate','Mean','Trigram'):
            x = deepcopy(views)
            a = x['Adjacent']['full']
            if field=='accuracy':
                a['intact']['estimate'] = .399
            elif field=='lower':
                a['intact']['ci95'][0] = .25
            elif field=='sides':
                a['intact']['orientations'][1] = .25
            elif field=='pool':
                a['pool']['p5'] = dict(estimate=.25)
            elif field=='neutral':
                a['over_neutral']['ci95'][0] = 0.
            elif field=='spread':
                x['Adjacent']['spread']['collapsed'] = True
            else:
                x[field] = deepcopy(x['Adjacent'])
            result = probes.decision(x,memory)
            self.assertEqual(result['decision'],'negative')
            self.assertFalse(result['checks']['Adjacent'][field])
        for tag in ('on','nn','donor_on','donor_nn'):
            x = deepcopy(memory)
            x['Protected'][tag]['token'] = .68 if tag.startswith('donor') else .949
            result = probes.decision(views,x)
            self.assertFalse(result['combined'])
            self.assertEqual(result['decision'],'success')
        views['Protected']['full']['intact']['episodes'] = [.44]*42
        self.assertFalse(probes.decision(views,memory)['combined'])


if __name__=='__main__':
    assert __debug__
    unittest.main()
