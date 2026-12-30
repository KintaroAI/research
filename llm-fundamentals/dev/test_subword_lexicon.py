"""F326. Check synthetic fixed points, gates, vocabulary arithmetic and label isolation."""
import unittest

import numpy as np
import torch

import lexicon_model as m
import lexicon_eval as e
import breadth_probe as p


def malformed(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError('invalid message accepted')


def bits():
    for k in e.WIDTHS:
        ordered = np.arange(512,dtype='i4').reshape(-1,k)
        z = e.pack(ordered[:,::-1])
        assert z.shape == (512//k,k*9//8)
        np.testing.assert_array_equal(e.read(z),ordered)
        for row,codes in zip(z,ordered,strict=True):
            integer = int.from_bytes(row.tobytes(),'little')
            assert [integer >> (9*i) & 511 for i in range(k)] == codes.tolist()
    malformed(lambda: e.pack(np.arange(16)-1))
    malformed(lambda: e.pack(np.arange(16)+500))
    malformed(lambda: e.pack(np.zeros(16,dtype='i8')))
    malformed(lambda: e.read(np.zeros(18,dtype='u1')))
    malformed(lambda: e.read(np.zeros(17,dtype='u1')))
    malformed(lambda: e.read(np.zeros(18,dtype='f4')))
    return 512


def controls():
    """Verify synthetic assignments through the full readable packet."""
    base = np.arange(128).reshape(8,16)
    cube = np.broadcast_to(base,(10,*e.SHAPE,16)).copy()
    cube[1] = base[0]
    for r in range(1,8):
        cube[r+1] = np.roll(base,r,axis=0)
    binary = e.binary(e.read(e.pack(cube)))
    matches = e.cross(binary)
    assert np.all(matches[0]==16*np.eye(8)) and np.all(matches[1]==16)
    details = p.assess(matches[:9])
    assert all(np.all(details[k] == np.eye(8)) for k in ('intact','fixed','rotated'))
    assert np.all(details['neutral']==1/8)
    assert not np.diagonal(matches[2:],axis1=-2,axis2=-1)[:-1].any()
    repeated = np.broadcast_to(np.repeat(np.arange(8)[:,None],16,axis=1),
                               (9,*e.SHAPE,16)).copy()
    score = e.subwords(repeated,np.zeros_like(repeated[0],dtype=bool))
    assert np.all(score[0]==np.eye(8)) and not score[-1].any()
    return 8


def optimizer():
    ids = torch.arange(8)[:,None].expand(-1,80).contiguous()
    ids[:,64:] += 8
    code = m.Code(np.ones(16))
    seed = m.state(code)
    for k,x in m.state(m.Code(np.ones(16))).items():
        np.testing.assert_array_equal(x,seed[k],strict=True)
    z = code(ids[:,:64])
    assert (m.activate(z).sum(1)==16).all()
    np.testing.assert_array_equal(e.binary(e.read(e.write_scores(z.detach().numpy()))),
                                  m.activate(z).detach().numpy())
    x = m.joint(code,ids,False)[1][0]
    assert (x==x.round()).all()
    assert torch.equal(m.joint(code,ids,True)[1][0],x.roll(1,1))
    opt = torch.optim.AdamW(code.parameters(),lr=.003,weight_decay=.01,foreach=False)
    assert not opt.state
    m.update(code,opt,ids,False,0.)
    for k,row in m.state(code).items():
        np.testing.assert_array_equal(row,seed[k],strict=True)
    for _ in range(12):
        s = m.update(code,opt,ids,False,.003)
    assert s[3]==s[4]==1
    for k,row in m.state(code).items():
        assert np.array_equal(row,seed[k]) == (k=='idf')
    a,b = [e.binary(e.read(e.write_scores(code.emit(x.numpy()))))
           for x in (ids[:,:64],ids[:,64:])]
    assert np.all(p.votes(a@b.T)==np.eye(8))
    return 8


def support():
    hits = np.broadcast_to(np.arange(8),(2,*e.SHAPE))
    features = np.zeros((*hits.shape,512),dtype='u1')
    np.put_along_axis(features,hits[...,None],1,axis=-1)
    features[1] = 0
    words = np.broadcast_to(np.arange(48)[:,None,None]%4,e.SHAPE)
    result,wins = e.transfer(features,words)
    assert result['intact']==1 and result['neutral']==.125
    assert np.all(wins[0]==1) and np.all(wins[1]==.125)
    # Alter all held words for the first fold. Its selectors must not change.
    features[0,words>=2] = 0
    again,_ = e.transfer(features,words)
    assert again['selectors'][0]==result['selectors'][0]
    return 32


class Checks(unittest.TestCase):
    def test_bits(self):
        bits()

    def test_known(self):
        controls()

    def test_gradient(self):
        optimizer()

    def test_support(self):
        support()

    def test_equal_cut(self):
        scores = np.zeros((3,512),dtype='f4')
        ids = e.read(e.write_scores(scores))
        np.testing.assert_array_equal(ids,np.tile(np.arange(16),(3,1)))
        np.testing.assert_array_equal(m.activate(torch.from_numpy(scores)).numpy(),e.binary(ids))
        self.assertTrue(np.all(e.describe(e.pack(ids.repeat(256,0)),e.binary(ids.repeat(256,0)),
                                         np.full((*e.SHAPE,8),16))['peak']==1.))

    def test_hidden_subword(self):
        x = np.zeros((*e.SHAPE,16),dtype='i4')
        x[:,1,:] = 1
        x[:,0,:,0] = x[:,1,:,0] = 3
        mask = e.separate(x)
        self.assertTrue(np.all(mask[...,1:]) and not np.any(mask[...,0]))
        model = m.Code(np.ones(16))
        a = model.emit(x,mask)
        x[...,0] = 7
        np.testing.assert_array_equal(a,model.emit(x,mask))

    def test_limits(self):
        def rates(r):
            return p.interval(np.full(48,r))
        model = dict(intact=rates(.25),neutral=rates(.125),separate=rates(.15),
                     directions=[.14,.36],families=[.25]*8,joint=rates(.22),uniform=rates(.11),
                     usage={'used':128,'peak':.05})
        baseline = dict(intact=rates(.125),separate=rates(.125))
        models = {'Adjacent':{'16':model},'Initial':{'16':baseline},'Rotated':{'16':baseline}}
        old = {k:baseline for k in ('Trigram','Counts','Count48')}
        self.assertEqual(e.comparisons(models,old)['decision'],'success')
        for k,v in [('used',127),('peak',.051)]:
            prev = model['usage'][k]
            model['usage'][k] = v
            self.assertEqual(e.comparisons(models,old)['decision'],'negative')
            model['usage'][k] = prev
        model['separate'] = rates(.125)
        self.assertFalse(e.comparisons(models,old)['gates']['signal'])


if __name__=='__main__':
    m.setup()
    unittest.main()
