"""F144. Capture an entire F143 update with variable data and device LR."""
import gc
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from crossed import Reader

ARMS = ('Dense', 'Cross')
SHAPES = ((8, 2048), (1, 2048), (1, 8192), (1, 16384), (1, 32768))
SPEC = Path(__file__).resolve().parents[1]/'tasks/00132-graph.json'
RATES = (.0001, .0002, .0003, 0., .0005, .0007, .0006, .0004)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


class Step:
    """Construct with static shape, then call with different GPU batches and rates.

    Capturing records the work. Initialization and all warmups happen on
    a side stream. Reset the weights, step counters and moments in place
    before returning. A replay result is overwritten by the next replay.
    """
    def __init__(self, model, example, graph=True):
        self.model = model
        self.lr = torch.zeros((), device='cuda')
        self.batch = example.long().clone()
        self.opt = torch.optim.AdamW(model.parameters(), lr=self.lr, fused=True,
                                    capturable=True, weight_decay=.05, betas=(.9, .95))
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
            logits = self.model(self.batch[:, :-1])
            value = F.cross_entropy(logits.float().flatten(0, 1), self.batch[:, 1:].flatten())
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.opt.step()
        return torch.stack((value.detach(), norm.detach()))

    def __call__(self, batch, rate):
        self.batch.copy_(batch)
        self.lr.copy_(rate)
        if self.graph is None:
            return self.compute()
        self.graph.replay()
        return self.result


def initial(arm, shape, seed=1441):
    torch.manual_seed(seed)
    model = Reader(arm).cuda()
    b, t = shape
    x = torch.randint(256, (len(RATES), b, t+1), device='cuda')
    return model, x, torch.tensor(RATES, device='cuda')


def flat(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])


@torch.no_grad()
def causal(model, x):
    cut = x.shape[1]//2 - 1
    changed = x.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % 256
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        a, b = model(x), model(changed)
    return (a[:, :cut]-b[:, :cut]).abs().max().item()


def qualify(arm, shape):
    model, batches, rates = initial(arm, shape)
    reference, _, _ = initial(arm, shape)
    start = flat(model)
    trial = Step(model, batches[0])
    eager = Step(reference, batches[0], graph=False)
    assert torch.equal(start, flat(model))
    stale = wrong = caught = 0
    a, b = [], []
    for i, (x, rate) in enumerate(zip(batches, rates)):
        a.append(trial(x, rate).clone())
        b.append(eager(x, rate).clone())
        stale += int(not (torch.equal(x, trial.batch) and torch.equal(rate, trial.lr)))
        caught += int(not torch.equal(x, batches[0]) and not torch.equal(rate, rates[0]))
        wrong += int(any(v['step'].item() != i+1 for v in trial.opt.state.values()))
        assert len(trial.opt.state) == len(list(model.parameters()))
    first, second = torch.stack(a), torch.stack(b)
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
    shift = (flat(reference)-start).norm().item()
    changed = float((flat(model)-start).norm())
    delta = float((flat(model)-flat(reference)).norm())
    return dict(arm=arm, shape=shape, stale=stale, wrong=wrong, caught=caught,
                eager=second.tolist(), captured=first.tolist(), shift=shift, changed=changed,
                relative=delta/shift, loss=float((first[:, 0]-second[:, 0]).abs().max()),
                suffix=causal(model, batches[0, :, :-1]))


def setup(out):
    assert not (out/'setup.json').exists()
    rows = []
    for shape in SHAPES:
        for arm in ARMS:
            record = qualify(arm, shape)
            rows.append(record)
            print(arm, shape, 'loss delta, displacement error, suffix',
                  record['loss'], record['relative'], record['suffix'])
            gc.collect()
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))
    n = len(rows)
    add('stale','batch or rate',sum(r['stale'] for r in rows), n*8)
    add('detected','first batch or rate',sum(r['caught'] for r in rows)/(n*7), n*7)
    add('nonzero','weight change',min(int(r['changed']>0) for r in rows), n)
    add('step errors','optimizer',sum(r['wrong'] for r in rows), n*8)
    add('max loss delta','replay',max(r['loss'] for r in rows), n*8)
    add('relative difference','displacement',max(r['relative'] for r in rows), n)
    add('suffix effect','causality',max(r['suffix'] for r in rows), n)
    write(out/'setup.json',dict(spec_sha256=digest(SPEC), observations=obs, rows=rows,
                                source=digest(Path(__file__)), torch=torch.__version__,
                                gpu=torch.cuda.get_device_name()))


def timed(arm, shape, graph, repeat):
    gc.collect()
    torch.cuda.empty_cache()
    model, x, rates = initial(arm, shape, 1441+repeat)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    then = time.perf_counter()
    step = Step(model, x[0], graph)
    torch.cuda.synchronize()
    startup = time.perf_counter()-then
    batches = tuple(zip(x.unbind(), rates.unbind()))
    for batch in batches:
        step(*batch)
    torch.cuda.synchronize()
    ms = []
    for _ in range(5):
        then = time.perf_counter()
        for j in range(16):
            value = step(*batches[j%len(batches)])
        torch.cuda.synchronize()
        ms.append(1000*(time.perf_counter()-then)/16)
        assert torch.isfinite(value).all()
    return dict(arm=arm, shape=shape, graph=graph, repeat=repeat, ms=ms,
                startup=startup, MiB=torch.cuda.max_memory_allocated()/2**20,
                ending=value.tolist())


def run(out):
    assert not (out/'timing.json').exists()
    evidence = json.loads((out/'setup.json').read_text())
    assert evidence['source'] == digest(Path(__file__)) and evidence['spec_sha256']==digest(SPEC)
    rng = random.Random(1441)
    rows = []
    for r in range(3):
        for shape in SHAPES:
            jobs = [(a,g) for a in ARMS for g in (False,True)]
            rng.shuffle(jobs)
            for a,g in jobs:
                x = timed(a, shape, g, r)
                rows.append(x)
                print(r,shape,a,g,round(median(x['ms']),3))
                write(out/'timing.json', rows)


def verify(out):
    """Reaggregate from the 300 raw wall measurements, one median per round."""
    import numpy as np
    rows = json.loads((out/'timing.json').read_text())
    assert len(rows)==60
    setup = json.loads((out/'setup.json').read_text())
    assert setup['source'] == digest(Path(__file__))
    for r in setup['rows']:
        assert r['caught']==7 and not r['stale'] and not r['wrong']
        assert r['relative']<=.02 and r['suffix']<=1e-5 and r['changed']>0
        assert np.max(np.abs(np.subtract(r['captured'], r['eager'])[:,0]))<=.01
    report = {}
    for shape in SHAPES:
        names = ['Dense', 'DenseGraph', 'Cross', 'CrossGraph']
        vals = {}
        for name in names:
            chosen = sorted([x for x in rows if x['shape']==list(shape) and
                             x['arm']+('Graph' if x['graph'] else '')==name], key=lambda x:x['repeat'])
            assert [x['repeat'] for x in chosen]==[0,1,2]
            times = np.array([x['ms'] for x in chosen])
            assert times.shape==(3,5) and np.isfinite(times).all() and times.min()>0
            vals[name] = dict(ms=float(np.median(times)), by_round=np.median(times,1).tolist(),
                              startup=median(x['startup'] for x in chosen),
                              peak=max(x['MiB'] for x in chosen))
        def ratios(a,b):
            return np.divide(vals[a]['by_round'], vals[b]['by_round']).tolist()
        vals.update(cross_over_dense=ratios('CrossGraph','DenseGraph'),
                    dense_ratio=ratios('DenseGraph','Dense'),cross_ratio=ratios('CrossGraph','Cross'))
        report['x'.join(map(str,shape))]=vals
        print(shape, *(round(vals[n]['ms'],3) for n in names), 'ratios',vals['cross_over_dense'])
    primary = report['8x2048']
    report.update(win=max(primary['cross_over_dense'])<=.95,
                  capture={a:max(primary[a.lower()+'_ratio'])<=.90 for a in ARMS})
    write(out/'verified.json',report)


if __name__=='__main__':
    path=Path(sys.argv[2])
    path.mkdir(parents=True,exist_ok=True)
    {'setup':setup,'run':run,'verify':verify}[sys.argv[1]](path)
