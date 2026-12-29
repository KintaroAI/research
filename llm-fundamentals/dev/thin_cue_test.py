"""CPU tests of the F150 fixtures, interrupted optimizer and verdict boundaries."""
import tempfile
from pathlib import Path
import unittest

import torch

import rare_cue as base
import thin_cue as run
import thin_cue_verify as audit


class TestThinning(unittest.TestCase):
    def test_chunks(self):
        inputs, _, obs = run.fixtures()
        self.assertEqual(obs['overlap','suffixes'], (0,8544))
        self.assertEqual(obs['mismatch','common ending'], (0,4320))
        self.assertEqual(obs['mismatch','phase designs'], (0,30))
        audit.data_check(dict(inputs=inputs))

    def test_damage(self):
        data = run.chunk('Thin', 1471, 1)
        run.check_chunk(data, 16)
        data.x[0,0,-4] = 0
        with self.assertRaises(ValueError):
            run.check_chunk(data, 16)
        held = run.probe(150999)
        held.x[0,0,-3] = 50
        with self.assertRaises(ValueError):
            base.check_inputs(held, '1')

    def test_optimizer_boundary(self):
        model = torch.nn.Linear(5,2)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.95))
        inputs = torch.randn(8,5)

        def step(m, optimizer):
            optimizer.zero_grad()
            m(inputs).square().mean().backward()
            optimizer.step()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            step(model,opt)
            run.atomic_checkpoint(path/'480.pt',model.state_dict())
            digest = run.digest((path/'480.pt').read_bytes())
            record = dict(seed=1471, checks=[dict(step=0),dict(step=480, weights=digest)])
            run.atomic_checkpoint(path/'resume.pt',dict(record=record,optimizer=opt.state_dict()))
            model2 = torch.nn.Linear(5,2)
            opt2 = torch.optim.AdamW(model2.parameters())
            with self.assertRaises(ValueError):
                run.restore(path,dict(seed=1472),model2,opt2)
            self.assertEqual(run.restore(path,dict(seed=1471),model2,opt2), record)
            step(model,opt)
            step(model2,opt2)
            for a,b in zip(model.parameters(),model2.parameters()):
                self.assertTrue(torch.equal(a,b))
            (path/'480.pt').write_bytes(b'bad checkpoint')
            with self.assertRaises(ValueError):
                run.restore(path,dict(seed=1471),model2,opt2)

    def test_metrics(self):
        data = run.probe(150999)
        guesses = data.y.copy()
        guesses[:,-1] = 0
        row = dict(step=480,**base.score(guesses,data))
        metrics = audit.metrics(row)
        self.assertEqual(metrics['per_digit'],[192]*7+[0])
        self.assertEqual(metrics['blocks'],[448]*3)
        self.assertFalse(metrics['passed'])
        guesses[:13,-1] = 7
        guesses[64:77,-1] = 7
        guesses[128:141,-1] = 7
        result = base.score(guesses,data)
        self.assertTrue(base.acquired(result['groups']))
        self.assertTrue(audit.passed(result['groups']))

    def test_acquisition(self):
        def curve(values):
            return [dict(step=i*480, passed=x) for i,x in enumerate(values)]
        self.assertEqual(audit.acquisition(curve([0,1,0,1,1,1])),1440)
        self.assertIsNone(audit.acquisition(curve([0,1,1,1,1,0])))

    def test_decision(self):
        def reading(counts, acquired):
            return dict(curve=[dict(blocks=counts, total=sum(counts), passed=min(counts)>=461)],
                        sustained=acquired)
        def pair(hits, acquired):
            return dict(Exact=reading([512]*3,480),Cross=reading(hits,acquired))
        results = {name:{str(s):pair([512]*3,960) for s in run.MAIN} for name in run.SCHEDULES}
        results['Direct']['1471'] = pair([460,461,461],None)
        self.assertIsNone(audit.decide(results)['final_winner'])
        results['Direct']['1472'] = pair([460,461,461],None)
        verdict = audit.decide(results)
        self.assertEqual(verdict['final_winner'],'Thin')
        self.assertEqual(verdict['restricted_attention_cost']['Direct'],[1])
        for seed in run.MAIN:
            results['Direct'][str(seed)] = pair([461]*3,1440)
        verdict = audit.decide(results)
        self.assertIsNone(verdict['final_winner'])
        self.assertEqual(verdict['earlier'],'Thin')
        del results['Direct']['1471']['Cross']
        verdict = audit.decide(results)
        self.assertIsNone(verdict['earlier'])
        self.assertIsNone(verdict['reliable']['Direct'])

    def test_packed(self):
        for arm in base.ARMS:
            self.assertEqual(base.work(arm), audit.audit_work(arm))
        with torch.no_grad():
            x = torch.tensor(run.probe(150999).x[0,:2], dtype=torch.long)
            for arm in ['Exact','Cross','Local']:
                model = base.reader(arm,1471)
                self.assertEqual(audit.reader(arm,1471)[1], run.INITIAL[1471,'Cross'])
                torch.testing.assert_close(model(x,last=True), model(x)[:,-1])
                self.assertEqual(torch.equal(*model(x,last=True).unbind()), arm=='Local')


if __name__ == '__main__':
    unittest.main()
