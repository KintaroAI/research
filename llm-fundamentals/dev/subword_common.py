"""Shared checks, training and timing for the subword studies."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from audit257 import load, digest

HERE = Path(__file__).resolve().parent


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def bind(f257, spec, modules):
    check = load(f257/'verified.json')
    assert check == load(f257/'scores.json') and check['decision'] == 'success'
    assert check['setup'] == digest(f257/'setup.json')
    for name, value in load(f257/'setup.json')['artifacts'].items():
        assert digest(f257/name) == value
    for split, info in check['splits'].items():
        assert digest(f257/(split+'.bin')) == info['sha']
        assert (f257/(split+'.bin')).stat().st_size == info['tokens']*2
    assert digest(spec.with_suffix('.md')) == load(spec)['plan_sha256']
    return dict(f257=digest(f257/'verified.json'), spec_sha256=digest(spec),
                code={m:digest(HERE/(m+'.py')) for m in
                      ['subword_common','subword_model','audit257',*modules]},
                torch=str(torch.__version__), numpy=np.__version__,
                device=torch.cuda.get_device_name())


def stream(f257, split):
    return np.memmap(f257/(split+'.bin'), mode='r', dtype='<u2')


def observations(spec, values):
    out = []
    for group in ('input','control','measurement'):
        for gate in load(spec)[group]:
            label = gate['group']
            value, count = values[label]
            assert math.isfinite(value) and count >= gate['min_count']
            out.append(dict(group=label, metric=gate['metric'], value=value, count=count))
    assert len(out) == len(values)
    return out


def vector(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def cosine(total, warm, peak, floor=.1):
    i = np.arange(1, total+1, dtype=np.float64)
    decay = floor + .5*(1-floor)*(1+np.cos(np.pi*(i-warm)/(total-warm)))
    return (peak*np.where(i<=warm, i/warm, decay)).astype('f4')


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


class Step:
    """Capture one update. Initialization does not consume examples or moments.

    The objective returns scalar loss, then optional scalar diagnostics.
    The output buffer is reused. Copy it if subsequent steps need its values.
    """
    def __init__(self, model, example, objective, graph=True):
        self.model = model
        self.objective = objective
        self.lr = torch.zeros((), device='cuda')
        self.batch = example.detach().clone()
        decay, fixed = [], []
        for key, p in model.named_parameters():
            if p.requires_grad:
                (decay if p.ndim == 2 and key.endswith('.weight') and
                 not key.endswith('table.weight') else fixed).append(p)
        self.opt = torch.optim.AdamW([dict(params=decay, weight_decay=.05),
                                      dict(params=fixed, weight_decay=0.)],
                                     lr=self.lr, fused=True, capturable=True, betas=(.9,.95))
        self.graph = None
        if graph:
            original = [p.detach().clone() for p in model.parameters()]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compute()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.result = self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            with torch.no_grad():
                for p, initial in zip(model.parameters(), original, strict=True):
                    p.copy_(initial)
                    for buf in self.opt.state[p].values():
                        buf.zero_()

    def compute(self):
        self.opt.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            value, *extra = self.objective(self.model, self.batch)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.opt.step()
        return torch.stack([v.detach() for v in (value,norm,*extra)])

    def __call__(self, batch, rate):
        self.batch.copy_(batch)
        self.lr.copy_(rate)
        if self.graph is None:
            return self.compute()
        self.graph.replay()
        return self.result
