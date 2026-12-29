"""Synthetic CPU controls for F225. No corpus or trained weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit225 as audit
import bridge_retry as r


def key():
    return r.pin.branch_tree.install(r.pin.old.op.Reader('Tree').eval(),'Key')


def model():
    return r.trained.bridge.install(key(),'Bridge',4)


def examples():
    rows = []
    for i in range(256):
        gap = 290 if i<128 else 640
        pair = ['Lily','Lucy'] if i%2 else ['Sam','Tom']
        first = 6150+i
        rows.append(dict(first=first,target=first+gap+len(pair[0]),pair=pair,gap=gap,original=i%2,
                         prefix_counts=[0,int(i%5==0)]))
    return rows


def samples():
    x = torch.randint(256,(2,1,1,768),dtype=torch.uint8).expand(-1,2,2,-1).clone()
    cases = examples()[:2]
    for i,row in enumerate(cases):
        row.update(first=20,target=700+i)
        for a,earlier in enumerate(row['pair']):
            for b,later in enumerate(row['pair']):
                for p,v in ((row['first'],earlier),(row['target'],later)):
                    x[i,a,b,p:p+len(v)] = torch.tensor(list(v.encode()))
    return cases,x


class Reopen(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(225)

    @torch.inference_mode()
    def test_true_local_span(self):
        m = model()
        x = torch.randint(256,(4,1024))
        y = m(x)
        full = r.last.forward(m,x,'Global')
        q = 780
        read = r.Reader(m,'Last4',[q])
        with patch.object(r.local_span,'span',wraps=r.local_span.span) as spy:
            value = read(x)
            self.assertEqual(spy.call_count,1)
            self.assertEqual(spy.call_args.args[1],4)
        expected = y.clone()
        expected[:,q:q+4] = full[:,q:q+4]
        torch.testing.assert_close(value,expected,rtol=0,atol=1e-4)
        torch.testing.assert_close(value[:,:q],y[:,:q],rtol=0,atol=0)
        torch.testing.assert_close(value[:,q+4:],y[:,q+4:],rtol=0,atol=0)
        self.assertGreater((value-y).abs().max().item(),1e-6)
        # F219's original reader would use Key in layer four outside the request.
        wrong = r.pin.Reader(m,'Last4',[q])(x)
        self.assertGreater((wrong[:,:q]-value[:,:q]).abs().max().item(),1e-5)
        torch.testing.assert_close(y,m(x),rtol=0,atol=0)
        self.assertEqual(len(m.layers[3].out._forward_pre_hooks),0)
        with self.assertRaises(ValueError):
            read(x)

    @torch.inference_mode()
    def test_causal_replay(self):
        m = model()
        rows,x = samples()
        for arm in r.ARMS:
            def reader():
                return r.Reader(m,arm,r.pin.signals(rows) if arm=='Last4' else ())
            lp,pos = r.pin.scoring.score_names(reader(),rows,x)
            reference,trace = r.pin.audit219.replay(reader(),rows,x)
            np.testing.assert_array_equal(trace,pos)
            r.pin.audit219.schedule(pos,rows,arm)
            np.testing.assert_allclose(reference,lp,atol=1e-10,rtol=0)
            self.assertTrue((lp[0,:,:,3]==0).all())
            tokens = x.flatten(0,2).long()
            logits,projection = r.capture(reader(),tokens)
            edited = tokens.clone()
            edited[:,701:] ^= 31
            changed,other = r.capture(reader(),edited)
            torch.testing.assert_close(changed[:,:701],logits[:,:701])
            for before,after in zip(projection,other,strict=True):
                torch.testing.assert_close(before[:,:701],after[:,:701])
            self.assertGreater((changed-logits).abs().max().item(),.01)
            if arm=='Last4':
                direct = r.Reader(m,arm,r.pin.signals(rows),True)(tokens)
                torch.testing.assert_close(direct,logits,atol=1e-4,rtol=0)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            r.Reader(key(),'Last4',[30])
        for k in ('Narrow','Local4'):
            with self.assertRaises(ValueError):
                r.Reader(r.trained.bridge.install(key(),k,4),'Base')
        bridge = model()
        for arm,signals in [('Last4',[]),('Late4',[10]),('Base',[10]),('Last4',[-1]),('Last4',[8189])]:
            with self.assertRaises(ValueError):
                r.Reader(bridge,arm,signals)
        bridge.layers[3].prior = 1
        with self.assertRaises(AssertionError):
            r.Reader(bridge,'Base')

    def test_archive_and_scope(self):
        rows = examples()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bridge = model()
            info = dict(arm='Bridge',seed=1461)
            path = root/'Bridge-1461-resume.pt'
            torch.save(dict(info=info,model=bridge.state_dict(),
                            optimizer=[dict(step=100000) for _ in bridge.parameters()]),path)
            setup = dict(records={'Bridge-1461':{}},source={},draws={'1461':'seed'},layer=4)
            row = dict(**info,source={},draw_sha='seed',elapsed=[.01]*1000,trace=[0.]*1000,
                       seconds=10.,resume_sha=r.digest(path),
                       validation=[dict(step=n) for n in (0,*r.pin.old.pilot.CHECKS,*r.pin.old.CHECKS)])
            r.write(root/'Bridge-1461.json',row)
            z = np.random.default_rng(225).normal(size=(256,2,2))
            medium = dict(scores=z[:128].tolist(),measure=r.names.measure(z[:128],rows[:128]))
            far = dict(scores=z[128:].tolist(),measure=r.names.measure(z[128:],rows[128:]))
            result = dict(name='Bridge-1461',seconds=10.,checkpoint=r.digest(path),intact=medium)
            r.write(root/'Bridge-1461-scores.json',result)
            r.write(root/'Bridge-1461-verified.json',dict(result,saved=r.digest(root/'Bridge-1461-scores.json')))
            scope = dict(checkpoint=r.digest(path),far=far,narrow=medium)
            r.write(root/'Bridge-1461-scope.json',scope)
            r.write(root/'Bridge-1461-scope-verified.json',
                    dict(scope,saved=r.digest(root/'Bridge-1461-scope.json')))
            with patch.object(r.trained.bridge,'ORIGINAL',lambda arm,seed:key()):
                sig,m,earlier = r.restore(root,1461,setup,rows)
                np.testing.assert_array_equal(z,earlier)
                meta = dict(early={'1461':earlier.tolist()},weights={'1461':sig},
                            drifts={'1461':{g:r.pin.drift(z[sl],z[sl]) for g,sl in audit.SLICES.items()}})
                audit.verify_early(root,meta,'1461')
                self.assertTrue(all(not p.requires_grad for p in m.parameters()))
                r.write(root/'Bridge-1461-scope.json',dict(scope,checkpoint='different'))
                with self.assertRaises(AssertionError):
                    r.restore(root,1461,setup,rows)

    def test_cost_and_geometry(self):
        rows = examples()
        costs = r.work(rows)
        self.assertEqual(costs,audit.accounting(rows))
        self.assertEqual(costs['Last4']['allocated']-costs['Base']['allocated'],4*8192)
        self.assertEqual(costs['groups']['far']['unscored_queries'],64)
        rows[0]['target']+=1
        with self.assertRaises(AssertionError):
            r.work(rows)

    def test_two_decisions(self):
        rows = examples()
        for medium,far,penalty,increase,primary,preserve in [
                (90,80,0,0,True,True),(89,80,0,0,True,False),
                (95,79,0,0,False,True),(95,80,2,0,False,True),(95,80,0,70,False,True)]:
            results = {}
            for seed in audit.SEEDS:
                records = results[seed] = {}
                for arm in ('Base','Last4','Dense'):
                    z = np.full((256,2,2),-4.)
                    m,f = dict(Dense=(100,100),Base=(95,10),Last4=(90,80))[arm]
                    if seed=='1462':
                        if arm=='Last4':
                            m,f = medium,far
                            z[128:]-=penalty
                        if arm=='Base':
                            f+=increase
                    z[:m]+=np.eye(2)
                    z[128:128+f]+=np.eye(2)
                    if arm=='Last4':
                        z[:128]=np.roll(z[:128],10,axis=0)
                    records[arm] = r.describe(z,rows)
                    audit.check_report(records[arm],rows)
            summary = r.decision(results)
            self.assertEqual(summary['far']=='success',primary)
            self.assertEqual(summary['medium']=='success',preserve)
            self.assertEqual(summary['decision']=='success',primary and preserve)
            audit.verdict(results,summary)
            summary['starts']['1462']['medium']['Base']['lost']+=1
            with self.assertRaises(AssertionError):
                audit.verdict(results,summary)


if __name__=='__main__':
    unittest.main()
