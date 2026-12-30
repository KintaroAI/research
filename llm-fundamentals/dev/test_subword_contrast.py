"""F277. Synthetic CPU checks. No optimizer, fit or model weights."""
import json
import os
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import audit277
import contrast_probe as task
import future_probe as future
import subword_contrast as run
import subword_gallery as gallery
from audit257 import digest, load


def packet(ids):
    ix = np.column_stack([ids,np.asarray(ids)+4])
    return np.eye(256,dtype='<f2')[ix].view('u1').reshape(-1,1024)


def fixture():
    ix = np.tile(np.arange(4),24)
    good = packet(ix)
    constant = packet(np.zeros_like(ix))
    pairs = dict(Contrast=(good,good),Shift=(good,constant),
                 Raw=(constant,good),MSE=(packet((ix+1)%4),good))
    ids = np.arange(len(ix)*16).reshape(-1,16)
    ids[::2,8] = ids[::2,0]
    return pairs,ids


class ContrastTests(unittest.TestCase):
    def test_symmetric(self):
        run.analytic('cpu')
        gen = torch.Generator().manual_seed(277)
        x,y = [torch.randn((9,2,256),generator=gen,requires_grad=True) for _ in range(2)]
        matrix = torch.stack([F.cosine_similarity(row.flatten(),y.flatten(1),dim=1) for row in x])/.10
        goal = ((matrix.logsumexp(0)+matrix.logsumexp(1))/2-matrix.diagonal()).mean()
        loss = run.contrast(x,y)
        torch.testing.assert_close(loss,goal)
        torch.testing.assert_close(loss,run.contrast(y,x))
        dx,dy = torch.autograd.grad(loss,(x,y))
        self.assertTrue(dx.norm()>0 and dy.norm()>0)

    def test_rotation(self):
        y = torch.arange(3*256).view(-1,1,1).expand(-1,2,256)
        z = run.old.targets(y)
        np.testing.assert_array_equal(z[:,0,0],(np.arange(3*256).reshape(-1,256)[:,np.arange(-1,255)]).ravel())
        self.assertFalse(torch.any(z==y))

    def test_temporal(self):
        self.assertEqual(task.controls(),future.qualify())
        pairs,ids = fixture()
        result = task.temporal(pairs,ids)
        self.assertEqual(result['intervals']['vs_shift']['ci95'],[.75,.75])
        self.assertEqual(result['arms']['Raw']['accuracy'],.25)
        self.assertEqual(result['arms']['MSE']['accuracy'],0)
        self.assertEqual(result['disjoint'],len(ids)//2)
        prior = {k:tuple(audit277.unpack(w,len(ids)) for w in pair) for k,pair in pairs.items()}
        self.assertTrue(all(audit277.temporal(result,prior,ids).values()))
        result['arms']['Contrast']['accuracy'] = .5
        with self.assertRaises(AssertionError):
            audit277.temporal(result,prior,ids)

    def test_votes_and_collapse(self):
        ix = np.tile([0,0,1,2],32)
        a = packet(ix)
        x = audit277.unpack(a,len(a))
        hits,ties = task.fourway(x,x)
        v,t = audit277.votes(x,x)
        np.testing.assert_array_equal(hits,v)
        np.testing.assert_array_equal(ties,t)
        self.assertEqual(hits.mean(),.75)
        flat = packet(np.zeros_like(ix))
        self.assertFalse(any(audit277.spread(flat,future.diagnostics(flat)).values()))
        flat[0] = 0
        with self.assertRaises(AssertionError):
            task.history(flat,a)

    def test_secondary(self):
        z = np.random.default_rng(277).normal(size=(1792,12))
        matrix = gallery.cosine(z)
        tags = -np.ones((len(z),2),dtype='i8')
        tags[:1536] = gallery.LABELS[:,2:]
        scores = {}
        for name,search in gallery.searches().items():
            labels = dict(animal=tags[:,0],action=tags[:,1],joint=4*tags[:,0]+tags[:,1])
            scores[name] = gallery.score(search,matrix[search.q[:,None],search.candidates],labels.get(name))
        audit277.secondary(z,scores,tags)
        scores['theme']['primary']['estimate'] += .2
        with self.assertRaises(AssertionError):
            audit277.secondary(z,scores,tags)

    def test_decision(self):
        time = task.temporal(*fixture())
        score = dict(estimate=.4,ci95=[.3,.5],forward=.31,backward=.49,joint=dict(gain=dict(ci95=[.02,.2])))
        report = dict(top=.01,variance=.015)
        arm = dict(natural=dict(full=dict(intact=score)),spread=dict(report=report))
        paired = {k:dict(natural=dict(full=dict(ci95=[.01,.1]))) for k in ('Raw','Shift','MSE')}
        self.assertEqual(task.decision(time,arm,paired)[1],'success')
        for obj,k,bad in [(report,'variance',1e-6),(report,'top',.051),(score,'forward',.25),
                          (paired['MSE']['natural']['full'],'ci95',[0.,.2]),
                          (time['intervals']['vs_shift'],'ci95',[-.1,.2])]:
            initial,obj[k] = obj[k],bad
            self.assertEqual(task.decision(time,arm,paired)[1],'negative')
            obj[k] = initial
        json.dumps(task.decision(time,arm,paired),allow_nan=False)

    @unittest.skipUnless(os.getenv('F273_ARCHIVE') and os.getenv('F257_CORPUS'),'requires F273 and F257')
    def test_prior(self):
        old = Path(os.environ['F273_ARCHIVE'])
        self.assertEqual(task.PRIOR,digest(old/'verified.json'))
        setup = load(old/'setup.json')
        with np.load(old/'starts.npz') as z:
            for name in ('validation','report'):
                stream = np.memmap(Path(os.environ['F257_CORPUS'])/(name+'.bin'),dtype='<u2',mode='r')
                ids = stream[z[name][:,None]+np.arange(16)]
                self.assertEqual(future.sha(ids),setup['schedule'][name]['ids'])


if __name__=='__main__':
    unittest.main()
