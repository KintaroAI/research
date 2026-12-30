"""F271. Synthetic channels and, optionally, actual open-corpus eligibility. No models."""
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from audit257 import load, digest
import audit271
import subword_role_panel as t
from subword_roles import check_and_score


class Whitespace:
    def __init__(self):
        words = ('Then Later the gave got handed received sent took passed to from again was given by'.split()
                 + t.NAMES['Familiar'] + t.events.OBJECTS)
        self.pieces = [b'.']+[(' '+w).encode() for w in words]

    def encode_batch_fast(self,ss,add_special_tokens=False):
        assert not add_special_tokens
        return [SimpleNamespace(ids=[self.pieces.index((' '+s).encode()) for s in row[:-1].split()]+[0])
                for row in ss]


def synthetic(p,y,kind):
    rows = len(y)*16
    text = np.zeros((2048,2,256),dtype='<f2')
    text[:,:,0] = 1
    if kind=='random':
        x = np.random.default_rng(271).normal(size=(rows,2,256))
        x = (x/np.linalg.norm(x,axis=-1,keepdims=True)).astype('<f2')
        x[0] = text[0]  # Zero centered norm is a physical tie.
        x[1] = x[5]
    else:
        x = np.zeros((rows,2,256),dtype='<f2')
        d = np.arange(rows)
        slot = dict(role=d%2,mention=d%2^((d//2)%2),tie=0*d)[kind]
        x[d,:,1+slot] = 1
    keys,text = [z.view('u1').reshape(len(z),1024) for z in (x,text)]
    v = t.vectors(keys,text)
    addr,votes = t.ranking(v,v[:,:4])
    changed,_ = t.ranking(v,v[:,:4,::-1])
    flat = y.reshape(-1,8)
    return dict(keys=keys,text=text,address=addr,votes=votes,opened=flat[addr],
                swapped_keys=flat[changed],swapped_detail=flat[addr^1],forecast=p.consequence)


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = Whitespace()
        cls.p = t.render(t.NAMES['Familiar'][:4],tok.pieces,tok,[7]*len(tok.pieces))
        cls.pieces = tok.pieces

    def test_direction(self):
        audit271.roles(self.p,self.pieces)
        controls = t.lexical(self.p,self.pieces)
        self.assertEqual(controls['marker']['bare']['opposite'],.5)
        self.assertEqual(controls['mention']['verbs']['opposite'],0)
        self.assertEqual(controls['role']['bare']['opposite'],1)
        self.assertEqual(controls['bag']['original']['same'],.5)
        self.assertEqual(t.Q.shape,(48,))
        for mask in t.CASES.values():
            for use in t.ORDERS.values():
                self.assertEqual(int((mask&use).sum()),8)

    def test_bad_detail(self):
        x = self.p.source
        self.assertEqual(t.direct(x,x)['exact'],1.)
        for j,index in ((7,0),(6,3),(4,6)):
            y = x.copy()
            y[:,j,0,index] = x[:,j,1,index]
            with self.assertRaises(AssertionError):
                t.direct(x,y)
        with self.assertRaises(AssertionError):
            t.direct(x,x[:,:,::-1])

    def test_recount(self):
        x = self.p.source
        y = x.copy()
        y[0,1,1] = y[0,1,0]
        y[1,2,0,3] = 0
        y[2,7,0] = 0
        arms,acc = {},{}
        for name,kind in (('Vector','tie'),('Order','mention'),('Consequence','role'),('Noise','random')):
            record = synthetic(self.p,y,kind)
            arms[name],acc[name] = check_and_score(self.p,y,record)
            counted,hits,q,order = audit271.recount(self.p,y,record)
            self.assertEqual(arms[name],counted)
            np.testing.assert_array_equal(hits,acc[name])
        self.assertTrue((acc['Vector']==.5).all() and (acc['Consequence']==1).all())
        self.assertEqual(arms['Order']['cases']['bare']['opposite']['strict'],0.)
        self.assertLess(arms['Consequence']['cases']['bare']['same']['opened_exact'],1.)
        change = t.compare(self.p,acc['Consequence'],acc['Order'])
        self.assertEqual(change,audit271.paired(self.p,acc['Consequence']-acc['Order'],q,order))
        zero = t.name_shift(self.p,acc,acc)
        self.assertEqual(zero['Order']['verbs']['opposite']['ci95'],[0,0])
        for name in ('Vector','Order','Consequence'):
            for key in t.CASES:
                case = arms[name]['cases'][key]
                gain = change[key]['opposite']
                self.assertEqual(t.decide(case,gain),name=='Consequence')
                self.assertEqual(t.decide(case,gain),audit271.passes(case,gain))
        case = arms['Consequence']['cases']['bare']
        case['same']['frames']['7'] = .5
        self.assertFalse(t.decide(case,change['bare']['opposite']))

    def test_swaps(self):
        y = self.p.source
        item = synthetic(self.p,y,'role')
        item['swapped_detail'] = item['opened']
        with self.assertRaises(AssertionError):
            check_and_score(self.p,y,item)
        with self.assertRaises(AssertionError):
            audit271.recount(self.p,y,item)
        item = synthetic(self.p,y,'random')
        item['address'][0,0] ^= 1
        with self.assertRaises(AssertionError):
            audit271.recount(self.p,y,item)
        item['keys'][0,:2] = [0,124]  # FP16 infinity.
        with self.assertRaises(AssertionError):
            t.vectors(item['keys'],item['text'])

    def test_scan(self):
        raw = (b'Then Tim gave Sam the ball again. Then Tim sent the ball to Sam. '
               b'Sam was given the ball by Tim. Later Sam passed the ball to Tim.')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'train.bin'
            path.write_bytes(raw)
            meta = dict(train=dict(sha=digest(path),nbytes=len(raw)))
            hits = t.scan(Path(d),meta,chunk=7)
            self.assertEqual(hits['train'],{s.strip()+b'.' for s in raw.lower().split(b'.') if s})
            path.write_bytes(raw+b' ')
            with self.assertRaises(AssertionError):
                t.scan(Path(d),meta)

    @unittest.skipUnless(os.getenv('F257_CORPUS') and os.getenv('F146_CACHE'),'requires F257 and F146')
    def test_corpus(self):
        corpus = Path(os.environ['F257_CORPUS'])
        panels,_ = t.build(corpus,Path(os.environ['F146_CACHE']))
        pieces = [bytes.fromhex(s) for s in load(corpus/'pieces.json')]
        for p in panels.values():
            self.assertEqual(p.source.shape,(528,8,2,8))
            audit271.roles(p,pieces)


if __name__=='__main__':
    unittest.main()
