"""CPU-only tests for the Storage chapter. All generated data stay in temporary folders."""
from base64 import b64decode
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_depth_guide as depth
import subword_guide as ui
import subword_natural_guide as natural
from test_subword_guide import AuditPage, dump


def fourteen(ids):
    bits = ''.join(format(i,'014b') for i in ids)
    bits += '0'*(-len(bits)%8)
    return bytes(int(bits[i:i+8],2) for i in range(0,len(bits),8))


def correction_fixture(policy):
    """F282 tie at five errors costs 113 bytes for Hybrid. Four costs 111."""
    truth = np.tile(np.arange(64,dtype='u2')+7,(2048,1))
    pred = truth.copy()
    wire = np.full((2048,96),9,dtype='u1')
    records,direct = [],[]
    for i,row in enumerate(truth):
        misses = i%7
        pred[i,:misses] = 0
        wire[i,0] = i%7
        policy_uses_ids = policy=='Switch' and misses>=5
        direct.append(policy_uses_ids)
        if policy_uses_ids:
            records.append(fourteen(row))
        else:
            mask = int('1'*misses+'0'*(64-misses),2).to_bytes(8,'big')
            records.append(wire[i].tobytes()+mask+fourteen(row[:misses]))
    offsets = np.cumsum([0]+list(map(len,records))).astype('>u4').tobytes()
    flags = np.packbits(direct).tobytes() if policy=='Switch' else b''
    data = (b'R282'+bytes([1,5 if flags else 4,10,64])+bytes.fromhex('0000080000000060')
            +flags+offsets+b''.join(records))
    score = dict(total=len(data),direct=sum(direct),repaired=len(records)-sum(direct))
    return data,truth,pred,wire,score


def conditional_fixture(folder):
    truth = (np.arange(2048*64).reshape(2048,64)%6000).astype('u2')
    target = truth[:,:16]+1
    root = truth+3
    suffixes = {f'Last{n}':truth[:,-n:] for n in (8,62,64)}
    tails = {k:np.array([list(fourteen(row)) for row in ids],dtype='u1') for k,ids in suffixes.items()}
    contexts = dict(suffixes,Hybrid=root,Hybrid8tail=np.c_[root[:,:56],truth[:,56:]],
                    Swapped8tail=np.c_[np.roll(root,1024,axis=0)[:,:56],truth[:,56:]])
    preds = {k:target.copy() for k in contexts}
    costs = {k:np.ones(target.shape,dtype='f8') for k in contexts}
    widths = dict(Last8=14,Last62=109,Last64=112,Hybrid=96,Hybrid8tail=110,Swapped8tail=None)
    point = dict(bits=1.,accuracy=1.,agreement=1.)
    diff = dict(delta=0.,ci95=[0.,0.])
    arms = {k:dict(width=width,positions=[1.]*16,first=point,mean=point,
                   against={'Last64':dict(first=diff,mean=diff)}) for k,width in widths.items()}
    raw = {}
    for key,data in dict(contexts=dict(contexts,target=target),tails=tails,predictions=preds,costs=costs).items():
        out = folder/(key+'.npz')
        np.savez_compressed(out,**data)
        raw[key] = ui.digest(out)
    page = dict(studies={287:dict(raw=raw,arms=arms)},evidence={287:dict(path=folder)},notices=[])
    return page,truth,target,{'Hybrid':root}


def long_fixture(folder):
    stream = np.arange(512*3072,dtype='i4')%9000
    truth = stream.reshape(512,3072)[:,:256]
    pred = np.tile(truth,(6,4,1,1)).astype('<u2')
    pred[:,1] = np.roll(pred[:,0],256,axis=1)
    levels,wires = [],{}
    for j,width in enumerate(depth.SIZES):
        wires[f'wire{j}'] = np.zeros((512*(256//width),1024),'u1')
        level = dict(size=width,packets=256//width)
        for i,key in enumerate(depth.STATES):
            if i>1:
                pred[j,i,:,i:i+j+1] = 9999
            good = truth==pred[j,i]
            level[key] = dict(acc=good.mean(),exact=good.reshape(-1,width).all(1).mean(),
                              leaves=good.reshape(-1,8).all(1).mean(),block=good.all(1).mean())
        levels.append(level)
    out = folder/'Trained.npz'
    np.savez_compressed(out,ids=truth,pred=pred,**wires)
    study = dict(raw=dict(Trained=ui.digest(out),Copied='unused'),arms=dict(Trained=dict(levels=levels)))
    page = dict(studies={279:study},evidence={279:dict(path=folder)},notices=[])
    return page,stream,pred


class TestStorage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def render(self,page):
        src = natural.html(page,self.base)
        parser = AuditPage()
        parser.feed(src)
        data = parser.check(self,self.base)
        for bad in ('<img src="bad">','fetch(','.innerHTML','eval('):
            self.assertNotIn(bad,src)
        return src,data

    def test_pending_and_optional_hook(self):
        path = self.base/'279/001_depth'
        path.mkdir(parents=True)
        dump(path/'scores.json',dict(secret='provisional'))
        src,payload = self.render(natural.collect(batch=self.base,depth=True))
        self.assertNotIn('provisional',src)
        self.assertIn('id="storage"',src)
        self.assertIn('id="f287"',src)
        self.assertEqual(payload['depth'],{})
        self.assertEqual(src.count('<div class="chapter" data-chapter='),8)
        standard,payload = self.render(natural.collect(batch=self.base,combined=True))
        self.assertNotIn('depth',payload)
        self.assertNotIn('id="storage"',standard)
        self.assertNotIn('id="f287"',standard)
        self.assertEqual(standard.count('<div class="chapter" data-chapter='),7)

    def test_long_examples_order_donors_and_checks(self):
        page,stream,pred = long_fixture(self.base)
        samples = depth.long_passages(page,stream)
        self.assertNotIn('Copied',samples['arms'])
        data = np.frombuffer(b64decode(samples['arms']['Trained']),dtype='<u2')
        np.testing.assert_array_equal(data.reshape(6,4,len(depth.LONG),256),pred[:,:,list(depth.LONG)])
        with self.assertRaisesRegex(ValueError,'report offsets'):
            depth.long_passages(page,np.roll(stream,1))
        page['studies'][279]['arms']['Trained']['levels'][3]['shuffle']['exact'] = .234
        with self.assertRaisesRegex(ValueError,'verified scores'):
            depth.long_passages(page,stream)
        page['studies'][279]['raw']['Trained'] = 'b'*64
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            depth.long_passages(page,stream)

    def test_fixed_precision_high_bit_order(self):
        for n in range(65):
            ids = np.arange(n)*103
            self.assertEqual(depth.id_bytes(ids),fourteen(ids))
            self.assertEqual(len(depth.id_bytes(ids)),(n*14+7)//8)

    def test_correction_bytes_and_switch_decisions(self):
        for policy in ('Switch','Repair'):
            data,truth,pred,wire,score = correction_fixture(policy)
            def check(raw):
                depth.verify_file(raw,'Hybrid',policy,truth,pred,wire,score)
            check(data)
            for i in [0,16,-1]:
                altered = bytearray(data)
                altered[i] ^= 2
                with self.assertRaises(ValueError):
                    check(altered)
            with self.assertRaises(ValueError):
                depth.verify_file(data,'Trit',policy,truth,pred,wire,score)

    def test_conditional_source_and_reveal(self):
        page,truth,target,readers = conditional_fixture(self.base)
        cases = depth.context_cases(page,truth,target,readers)
        view = cases['arms']['Hybrid8tail']
        self.assertEqual(view['width'],110)
        x = np.frombuffer(b64decode(view['ids']),'<u2').reshape(-1,64)
        np.testing.assert_array_equal(x[:,56:],truth[list(ui.BLOCKS),56:])
        np.testing.assert_array_equal(x[:,:56],readers['Hybrid'][list(ui.BLOCKS),:56])
        np.testing.assert_array_equal(np.frombuffer(b64decode(cases['target']),'<u2').reshape(-1,16),
                                      target[list(ui.BLOCKS)])
        with self.assertRaisesRegex(ValueError,'continuation order'):
            depth.context_cases(page,truth,np.roll(target,1),readers)
        with self.assertRaisesRegex(ValueError,'context history'):
            depth.context_cases(page,truth,target,{'Hybrid':truth})
        page['studies'][287]['arms']['Hybrid8tail']['width'] = 96
        with self.assertRaisesRegex(ValueError,'width'):
            depth.context_cases(page,truth,target,readers)

    def test_cost_recount(self):
        x = np.arange(64).reshape(4,16)
        point = dict(accuracy=1.,agreement=1.,bits=3.)
        score = dict(first=point,mean=point,positions=[3.]*16)
        z = np.full(x.shape,3.)
        depth.validated_scores(score,x,z,x,x)
        for y in [z+1,-z]:
            with self.assertRaises(ValueError):
                depth.validated_scores(score,x,y,x,x)
        with self.assertRaises(ValueError):
            depth.validated_scores(score,x,z,x+1,x)

    @unittest.skipUnless(os.environ.get('SUBWORD_BATCH'),'optional staged archive test')
    def test_verified_archives(self):
        base = Path(os.environ['SUBWORD_BATCH'])
        page = natural.collect(batch=base,depth=True)
        src,payload = self.render(page)
        fields = payload['depth']
        for n,link in depth.READINGS.items():
            self.assertIn(f'id="{link}"',src)
            self.assertIn(f'id="f{n}"',src)
        if 279 in page['studies']:
            self.assertEqual(set(fields['long']['arms']),{'Trained','Copied'})
            self.assertIn('id="long-span"',src)
        if 280 in page['studies']:
            self.assertEqual(set(fields['short']['arms']),set(depth.WIDTHS)|{'FrozenTrit','FrozenHybrid'})
            self.assertIn('id="rate-reader"',src)
        if 282 in page['studies']:
            for key in depth.WIDTHS:
                self.assertIn('Switch',fields['short']['arms'][key])
                self.assertIn('Repair',fields['short']['arms'][key])
        if 287 in page['studies']:
            self.assertEqual(fields['next']['arms']['Hybrid8tail']['width'],110)
            self.assertIn('id="next-step"',src)
        no_examples = natural.collect(batch=base,depth=True,examples=False)
        src,payload = self.render(no_examples)
        self.assertEqual(payload['depth'],{})
        self.assertNotIn('id="long-span"',src)
        self.assertNotIn('id="next-step"',src)


if __name__=='__main__':
    unittest.main()
