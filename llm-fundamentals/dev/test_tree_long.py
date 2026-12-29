"""F161 CPU-only synthetic checks. No real data or parameter updates."""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import check_tree_long as verify
import crossed_graph
import tree_long as study
from tree_long import audit, base, training, write


def fixture(folder, n):
    folder.mkdir()
    spec = study.read(training.SPECS[n])
    obs = [dict(group=r['group'], metric=r['metric'], count=r['min_count'],
                value=r['limit'] if r['op'] != '<' else r['limit']/2)
           for k in ('input', 'control', 'measurement') for r in spec[k]]
    info = dict(**training.identities(n), source=base.sources(), torch=torch.__version__,
                observations=obs, draws={str(s): audit.draw_sha(s) for s in study.SEEDS},
                corpus=dict(train={}, validation={}, report={}, code='code', shards={}, bigram=4.),
                fits={a: dict(initial='initial') for a in ('Tree', 'Dense')},
                gpu='fixture 4090' if n == 156 else 'fixture 3090')
    if n == 157:
        info.update(**study.long.identities(), shape=[2,8192])
        score = dict(bpb=.78, edge=.79, accuracy=.8)
        dense = dict(arm='Dense', seed=1461, params=audit.f143.parameters('Dense'),
                     source=base.sources(), draw_sha=info['draws']['1461'],
                     elapsed=[i*.05 for i in range(1,1001)], trace=[[.5,1.]]*1000,
                     validation=[dict(step=i, **score) for i in audit.VALIDATION], clock={},
                     final=dict(step=100000, seconds=50., **score))
        write(folder/'Dense-1461.json', dense)
    write(folder/'setup.json', info)


class TreeLong(unittest.TestCase):
    @patch.object(torch.nn.Module, 'cuda', lambda m: m)
    @patch.object(torch.Tensor, 'cuda', lambda x: x)
    def test_native_cpu(self):
        old = base.Reader, base.B, base.T, base.SPEC, base.rates
        with study.native(), patch.multiple(audit, B=2, T=8192):
            self.assertEqual(study.schedule(), 0)
            self.assertIs(base.Step, crossed_graph.Step)
            self.assertEqual(base.SPEC, study.SPEC)
            for seed in study.SEEDS:
                idx, sha = base.draws(seed)
                self.assertEqual(idx.shape, (100000, 2))
                self.assertEqual(sha, audit.draw_sha(seed))
                tree, dense = (base.reader(a, seed) for a in ('Tree', 'Dense'))
                study.check_reader(tree)
                self.assertTrue(torch.equal(base.flat(tree), base.flat(dense)))
                with self.assertRaises(AssertionError):
                    study.check_reader(dense)
            x = torch.randint(256, (8192,), generator=torch.Generator().manual_seed(161))
            result = training.cpu_test('Tree', x)
            self.assertLess(max(result['reference'], result['cache']), 1e-7)
            self.assertGreater(result['change'], .001)
            with tempfile.TemporaryDirectory() as tmp, sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                path = Path(tmp)/'Tree.pt'
                torch.save(tree.state_dict(), path)
                restored = audit.load_model(path, 'Tree')
                study.check_reader(restored)
                for erase in (False, True):
                    self.assertLess(audit.fp64_check(restored, 'Tree', x, erase=erase), 1e-7)
        self.assertEqual(old, (base.Reader, base.B, base.T, base.SPEC, base.rates))

    def test_original_optimizer_and_clipping(self):
        # Observe the constructor and pre-update gradient clipping. Never apply AdamW.
        model = torch.nn.Embedding(256, 256)
        x = torch.arange(32).reshape(2, 16)
        lr = torch.zeros(())
        with patch.object(torch, 'zeros', return_value=lr), patch.object(torch.optim, 'AdamW') as optimizer:
            step = base.Step(model, x, graph=False)
        args = optimizer.call_args.kwargs
        self.assertIs(args['lr'], lr)
        self.assertEqual(args['betas'], (.9, .95))
        self.assertEqual(args['weight_decay'], .05)
        self.assertTrue(args['capturable'] and args['fused'])
        before = model.weight.detach().clone()
        with patch.object(torch, 'autocast', return_value=nullcontext()), \
             patch.object(torch.nn.utils, 'clip_grad_norm_', wraps=torch.nn.utils.clip_grad_norm_) as clip:
            step.compute()
        self.assertEqual(clip.call_args.args[1], 1.)
        self.assertTrue(torch.equal(before, model.weight))
        optimizer.return_value.step.assert_called_once()

    def test_setup_without_prior_final(self):
        with tempfile.TemporaryDirectory() as tmp, study.native(), patch.multiple(audit, B=2, T=8192), \
             patch.object(torch.cuda, 'get_device_name', return_value='fixture 4090'), \
             patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid='fake')):
            out = Path(tmp)
            short, prior = out/'short', out/'prior'
            fixture(short, 156)
            fixture(prior, 157)
            old = study.upstream(short, prior)
            info = study.identities(short, prior)
            info.update(gpu='fixture 4090', uuid='fake', corpus=old['corpus'], draws=old['draws'],
                row_errors=0, rate_errors=0, scorer=[8388608, 0, 1.e-7],
                controls=dict(change=.65, reference=1.e-12, cache=1.e-12,
                    layers=[dict(bound=8.1, errors=0, values=0)]*4),
                graph=dict(initial='initial', relative=.01, losses=[[2.,2.]]*8, errors=0, future=[0.]*5))
            info['observations'] = study.observations(info, old)
            write(out/'setup.json', info)
            study.qualified(out, short, prior)
            with self.assertRaises(FileNotFoundError):
                verify.references(prior, info)
            info['controls']['layers'][0]['bound'] = 8.3
            info['observations'] = study.observations(info, old)
            write(out/'setup.json', info)
            with self.assertRaises(AssertionError):
                study.qualified(out, short, prior)

    def test_comparison_and_budget(self):
        prior = dict(fits={}, blocks={})
        for arm, loss in [('Dense', .70), ('Cross', .75)]:
            key = arm+'-1461'
            prior['fits'][key] = dict(final=dict(bpb=loss))
            prior['blocks'][key] = dict(final=[loss]*128)
        good = verify.compare(prior, 1461, dict(bpb=.69), np.full(128,.69))
        self.assertTrue(good['Dense']['lead'])
        self.assertAlmostEqual(good['Cross']['bpb'], -.06)
        bad = verify.compare(prior, 1461, dict(bpb=.76), np.full(128,.76))
        self.assertFalse(bad['Dense']['within_margin'])
        self.assertAlmostEqual(study.required(1300, 1340), 1474.)
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, 'qualified'), \
             patch.object(study, 'schedule', return_value=0), patch.object(study, 'estimate', return_value=1300), \
             patch.object(base, 'train') as trainer:
            out = Path(tmp)
            until = (datetime.now(timezone.utc)+timedelta(seconds=1400)).isoformat()
            with self.assertRaises(RuntimeError):
                study.train(out, None, None, None, None, 1461, until)
            write(out/'Tree-1461.json', dict(final=dict(step=100000,bpb=2.), validation=[dict(bpb=2.)]))
            with self.assertRaisesRegex(AssertionError, 'unstable'):
                study.train(out, None, None, None, None, 1462, until)
            trainer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
