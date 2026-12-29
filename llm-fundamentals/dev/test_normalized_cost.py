"""CPU F159 tests. Synthetic bytes, an artificial step and invented clocks only."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import check_normalized_cost as check
import normalized_cost as cost


class FixtureStep:
    """Advance a scalar by the input rate to exercise the parity instrument."""
    def __init__(self, model, example, graph=True):
        self.model = model
        self.graph = object() if graph else None
        self.batch = example.long()
        self.lr = torch.zeros(())
        self.opt = SimpleNamespace(param_groups=[dict(lr=self.lr)],
                                   state={model.weight: dict(step=torch.zeros(()))})

    @torch.no_grad()
    def __call__(self, batch, rate):
        self.batch.copy_(batch)
        self.lr.copy_(rate)
        self.model.weight.add_(rate)
        self.opt.state[self.model.weight]['step'].add_(1)
        return torch.tensor([5., 1.])


class Cost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = check.replay_inputs()
        prefix = cost.inputs((8, 2048), 0, True)[0][0, 0, :512].long()
        with cost.f156.enable(156):
            cls.refs = {a: cost.reference(a, prefix) for a in cost.ARMS}

    def test_actual_readers_and_streams(self):
        with cost.f156.enable(156), patch.object(torch.nn.Module, 'cuda', lambda m: m), \
             patch.object(torch.Tensor, 'cuda', lambda x: x):
            for arm in cost.ARMS:
                self.assertLess(self.refs[arm]['reference'], 1.e-7)
                self.assertGreater(self.refs[arm]['change'], .001)
            for r, shape, arm in cost.jobs():
                m, _, _, meta = cost.prepare(arm, shape, r, False)
                for k, v in self.expected[r, shape, arm].items():
                    self.assertEqual(meta[k], v)
            m.layers[0].qkv._forward_hooks.clear()
            with self.assertRaises(AssertionError):
                cost.wiring(m, arm)
            m = cost.Reader('Exact')
            m.kind = 'tree'
            with self.assertRaises(AssertionError):
                cost.wiring(m, 'Exact')

    def test_projection_instrument(self):
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.kind = 'tree'
                self.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(4))
                for layer in self.layers:
                    layer.qkv = torch.nn.Identity()
                    layer.qkv.register_forward_hook(cost._project)

            def forward(self, x):
                z = ((1. + x[..., None])*torch.linspace(-1, 1, 768)).bfloat16()
                for layer in self.layers:
                    z = layer.qkv(z)
                return z
        model = Probe()
        x = cost.inputs((1, 512), 0, True)[0][0, :, :-1].long()
        with patch.object(torch, 'autocast', return_value=torch.no_grad()):
            result = cost.projections(model, x)
        self.assertEqual(result['suffix'], [0.]*3)
        for layer, item in zip(model.layers, result['layers'], strict=True):
            self.assertEqual(list(layer.qkv._forward_hooks.values()), [cost._project])
            self.assertEqual(item['values'] + item['mismatch'], 0)
            self.assertLessEqual(item['bound'], 8.2)

    @patch.object(cost, 'Step', FixtureStep)
    def pilot(self):
        rows = []
        starts = {a: item['initial'] for a, item in self.refs.items()}
        for shape in cost.SHAPES:
            x, rates = cost.inputs(shape, 0, True)
            model = torch.nn.Linear(1, 1, bias=False)
            trial = cost.parity(model, deepcopy(model), x, rates)
            for arm in cost.ARMS:
                rows.append(dict(arm=arm, shape=list(shape), seed=1461, byte_seed=1591, round=0,
                                 rates=cost.signature(rates), batches=cost.signature(x),
                                 initial=starts[arm], parameters=self.expected[0, shape, arm]['parameters'],
                                 layers=[dict(mismatch=0, values=0, bound=8.04) for _ in range(4)],
                                 suffix=[0.]*3, **deepcopy(trial)))
        obj = dict(rows=rows, references=self.refs, starts=starts, schedule_errors=cost.f156.rate.check_schedule(),
                   gpu='fixture', device=dict(name='fixture'), seconds=5)
        obj['observations'] = cost.observations(obj)
        return obj

    @patch.object(cost, 'identity', return_value={})
    def test_parity_and_controls(self, _):
        pilot = self.pilot()
        cost.admitted(pilot, None)
        for key, changed in [('first_rate', True), ('first_batch', True), ('correct', False),
                             ('counts', False), ('graph', [5.011, 1.])]:
            bad = deepcopy(pilot)
            bad['rows'][-1]['steps'][-1][key] = changed
            bad['observations'] = cost.observations(bad)
            with self.assertRaises(AssertionError):
                cost.admitted(bad, None)
        for key, changed in [('delta', 1.), ('still', False), ('suffix', [0., .1, 0.])]:
            bad = deepcopy(pilot)
            bad['rows'][0][key] = changed
            bad['observations'] = cost.observations(bad)
            with self.assertRaises(AssertionError):
                cost.admitted(bad, None)

    def test_record(self):
        pilot = self.pilot()
        rows = []
        for r, shape, arm in cost.jobs():
            ms = dict(Dense=10, Tree=8, Exact=11, Cross=9)[arm]
            rows.append(dict(**self.expected[r, shape, arm], round=r, shape=list(shape), arm=arm,
                             peak_bytes=2**30, steps=88, startup_ns=50000000, meter=[[5., 1.]]*88,
                             sample_ns=[ms*16000000]*4 + [800000000]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            prior = out/'prior'
            prior.mkdir()
            spec = cost.read(cost.f156.SPECS[156])
            observations = [dict(group=k['group'], metric=k['metric'], count=k['min_count'],
                                 value=k['limit'] if k['op'] != '<' else k['limit']/2)
                            for k in spec['input'] + spec['control'] + spec['measurement']]
            old = dict(**cost.f156.identities(156), source=cost.f156.base.sources(), gpu='fixture 4090',
                       torch=torch.__version__, observations=observations, fits=self.refs)
            cost.write(prior/'setup.json', old)
            pilot.update(cost.identity(prior))
            pilot['device']['name'] = pilot['gpu']
            cost.write(out/'setup.json', pilot)
            record = dict(rows=rows, seconds=160, device=pilot['device'], setup=cost.digest(out/'setup.json'))
            cost.write(out/'timing.json', record)
            with patch('builtins.print'):
                check.verify(out, prior)
            ok = cost.read(out/'verified.json')
            self.assertEqual(ok['primary'], [1.25]*4)
            self.assertEqual(ok['verdict'], 'pass')
            tree = ok['shapes']['2x8192']['arms']['Tree']
            self.assertEqual(tree['targets_per_second'], 2048000)
            self.assertEqual(tree['peak_MiB'], 1024)
            old['source']['crossed_graph'] = 'changed'
            cost.write(prior/'setup.json', old)
            with self.assertRaises(AssertionError):
                check.verify(out, prior)
        audited = check.audit(record, pilot, self.expected)
        for r in range(4):
            audited[r, (2, 8192), 'Tree']['sample_ns'] = [9*16000000]*5
            result = check.aggregate(audited)
            self.assertEqual(result['verdict'], 'miss' if r == 3 else 'inconclusive')
        for key, changed in [('round', 3), ('sample_ns', [16]*4), ('meter', [[5., 1.]]*87),
                             ('rates', 'changed'), ('batches', 'changed'), ('initial', 'changed')]:
            bad = deepcopy(record)
            bad['rows'][0][key] = changed
            with self.assertRaises(AssertionError):
                check.audit(bad, pilot, self.expected)


if __name__ == '__main__':
    unittest.main()
