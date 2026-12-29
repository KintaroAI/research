"""CPU-only unit tests with synthetic inputs. No archived readers are loaded."""
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit217
import crossed
import prompt_shift as study
import story_normalized


def fixture():
    rows = [dict(pair=['Cora','Cleo'], original=0, first=20, gap=300, target=324, group=2),
            dict(pair=['Mac','Pip'], original=1, first=30, gap=700, target=733, group=3)]
    x = torch.zeros(2,2,2,2048, dtype=torch.uint8)
    report = np.full(514*8192+1, ord(' '), dtype='u1')
    for i,r in enumerate(rows):
        for j,a in enumerate(r['pair']):
            for k,b in enumerate(r['pair']):
                text = b'A'*r['first'] + a.encode() + b' '*r['gap'] + b.encode()
                x[i,j,k,:len(text)] = torch.tensor(list(text))
        prefix = (b"CORA, Cora! Cleo Acora Cora2 _Cora CoRa's", b"MAC mac_a xPIP")[i]
        start = (512+i)*8192
        report[start:start+len(prefix)] = np.frombuffer(prefix, dtype='u1')
        report[start+6142:start+6144] = 42
    return rows, x, report


def toy_rows():
    rows, _, _ = fixture()
    for i,r in enumerate(rows):
        r.update(prefix_counts=[0,i], target=6400+100*i)
    return [rows[i%2] for i in range(256)]


def values(n):
    out = np.tile([[-1.,-2.], [-1.,-2.]], (256,1,1))
    out[:n,1] = [-2.,-1.]
    return out


class Tiny(torch.nn.Module):
    """One 64-coordinate head per layer exercises the real replacement hooks."""
    def __init__(self):
        super().__init__()
        self.width = 64
        self.embed = torch.nn.Embedding(256, self.width)
        self.layers = torch.nn.ModuleList(crossed.Layer(64,1) for _ in range(4))
        self.norm = torch.nn.LayerNorm(64)
        for layer in self.layers:
            layer.qkv.register_forward_hook(lambda module, args, y: story_normalized.normalize(y))

    def forward(self, tokens, erase=False):
        assert not erase
        x = self.embed(tokens)+crossed.sinusoid(self.width, tokens.device)[:tokens.size(1)]
        for layer in self.layers:
            x = layer(x, 'dense')
        return torch.nn.functional.linear(self.norm(x), self.embed.weight)


class TestShift(unittest.TestCase):
    def test_offsets_separator_and_distractors(self):
        rows, ids, report = fixture()
        changed, y = study.move(rows, ids, report)
        self.assertEqual(y.shape, (2,2,2,8192))
        self.assertEqual([r['prefix_counts'] for r in changed], [[3,1],[1,0]])
        self.assertEqual([r['report_row'] for r in changed], [512,513])
        self.assertTrue(torch.equal(y[...,6144:], ids))
        self.assertTrue((y[...,6142:6144] == 10).all())
        for i,r in enumerate(rows):
            offset = (512+i)*8192
            self.assertEqual(report[offset+6142], 42)
            prefix = torch.from_numpy(report[offset:offset+6142])
            self.assertTrue(torch.equal(y[i,:,:,:6142], prefix.expand(2,2,-1)))
            self.assertEqual(changed[i]['target'], r['target']+6144)
            self.assertEqual(changed[i]['first'] % 128, r['first'] % 128)
        stream = sha256(y.numpy()).hexdigest()
        self.assertEqual(audit217.check_inputs(rows, ids.numpy(), changed, report, stream), [0]*8)
        y[0,1,0,1] ^= 1
        with self.assertRaises(ValueError):
            audit217.check_inputs(rows, ids.numpy(), changed, report, sha256(y.numpy()).hexdigest())
        changed[0]['prefix_counts'][0] = 0
        with self.assertRaises(AssertionError):
            audit217.check_inputs(rows, ids.numpy(), changed, report, stream)

    def test_unchanged_batch_order(self):
        rows, ids, report = fixture()
        shifted, x = study.move(rows, ids, report)
        batch, data, indexes = study.pilots(shifted, x)
        self.assertEqual(indexes, [0,1])
        self.assertTrue(torch.equal(data, x))
        with study.capacity(8192):
            m = Tiny()
            for path in ('Search','Local'):
                for action,delta in [('Ask',1),('Stale',65)]:
                    model = study.reader(m, path+action, batch)
                    self.assertEqual(model.size, 4)
                    self.assertEqual(model.positions.tolist(), [r['target']-delta for r in batch for _ in range(4)])

    def test_work(self):
        rows = toy_rows()
        with study.capacity(8192):
            with study.capacity(2048):
                self.assertEqual(study.retry.T, 2048)
                with self.assertRaises(RuntimeError):
                    study.work(rows)
            self.assertEqual(study.names.audit.WIDTH, 8192)
            self.assertEqual(study.retry.T, 8192)
            work = study.work(rows)
        self.assertEqual(study.retry.T, 2048)
        audit217.check_work(work, rows)
        self.assertEqual(work['retry']['Ask']['allocated'], 32768)
        self.assertEqual(work['retry']['Ask']['legal']-work['retry']['Stale']['legal'], 256)
        self.assertEqual(work['cache_bytes'], 64*1024**2)

    def test_scoring_and_decision(self):
        rows = toy_rows()
        ix = np.random.default_rng(217).integers(0, 128, (5000,128))
        def rec(n):
            x = values(n)
            old = dict(scores=values(40).tolist())
            result = study.record(rows, x, dict(peak_mib=5.,seconds=1.), old, ix)
            audit217.check_record(result, old, rows, ix)
            return result
        dense, ask, base = rec(80), rec(64), rec(0)
        self.assertEqual(ask['medium']['versus_original']['won'], 24)
        self.assertEqual(ask['medium']['splits']['same']['both'], 32)
        self.assertEqual(ask['medium']['correct_bits'], 1.25)
        self.assertEqual(ask['medium']['median'], .5)
        self.assertEqual(ask['far']['median'], 0.)
        arms = {a:base for a in study.ARMS}
        arms.update(Dense=dense, LocalAsk=ask)
        records = {s:arms.copy() for s in study.SEEDS}
        def evaluate(local, search):
            summary = study.summary(records, ix)
            self.assertEqual(summary['decision'], local)
            self.assertEqual(summary['search'], search)
            self.assertIsNone(summary['starts']['1461']['Local']['far']['fraction'])
            audit217.check_decision(dict(results=records, summary=summary), ix)
        evaluate('success','negative')
        records['1462']['LocalAsk'] = rec(63)
        for group in records.values():
            group['SearchAsk'] = ask
        evaluate('negative','success')
        records['1462'].update(LocalAsk=ask, LocalStale=ask)
        evaluate('negative','success')

    def test_gate(self):
        spec = dict(input=[],control=[dict(metric='min',group='n',op='>=',limit=32,min_count=2)],
                    measurement=[dict(metric='min',group='m',op='>',limit=0,min_count=2)])
        for n,m,ok in [([32,40],[1,1],True),([31,100],[1,1],False),
                       ([40],[1,1],False),([32,40],[1,0],False)]:
            self.assertEqual(study.admitted(spec, study.observations(spec, dict(n=n,m=m))), ok)

    @torch.inference_mode()
    def test_pilot_on_small_synthetic_stream(self):
        torch.manual_seed(217)
        m = Tiny().eval()
        rows = [dict(pair=['Abel','Abby'], first=391, target=480),
                dict(pair=['Tom','Sam'], first=399, target=495)]
        x = torch.randint(0, 256, (2,1,1,512), dtype=torch.uint8).expand(2,2,2,512).clone()
        for i,r in enumerate(rows):
            for j,word in enumerate(r['pair']):
                f,t,n = r['first'],r['target'],len(word)
                x[i,j,:,f:f+n] = torch.tensor(list(word.encode()))
                x[i,:,j,t:t+n] = torch.tensor(list(word.encode()))
        with patch.object(study,'T',512), patch.object(study.retry,'T',512), \
             patch.object(study.names.probe,'T',512), patch.object(study.names.audit,'WIDTH',512):
            obs = study.pilot_checks(m, rows, x)
        for arm in study.ARMS:
            self.assertLess(obs[arm]['future'], 1e-5)
            self.assertGreater(obs[arm]['visible'], .001)
            self.assertLess(obs[arm]['score'], 1e-6)
            if arm.endswith(('Ask','Stale')):
                self.assertLess(obs[arm]['retry'], .001)
                self.assertEqual(obs[arm]['untouched'], [0.,0.])
        for key in ('LocalBase','SearchBase'):
            self.assertEqual(obs[key]['initial'], [0.,0.])
            self.assertGreater(min(obs[key]['changed']), 0)
        self.assertLess(obs['SearchBase']['base'], .001)
        self.assertTrue(all(len(layer.qkv._forward_hooks) == 1 for layer in m.layers))


if __name__ == '__main__':
    unittest.main()
