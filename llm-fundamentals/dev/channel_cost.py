"""F165. Time full-attention channel mixing after independent wiring and parity checks."""
from contextlib import ExitStack
import gc
import math
from pathlib import Path
import random
import signal
from statistics import median
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_reference
import crossed
import story_normalized
import story_rate
import qk_scale_model
from channel_model import ARMS, Reader
from crossed_graph import Step, digest, flat, write
from normalized_cost import (signature, inputs, check_reset, counters,
                             device, parity, read, WARM, UPDATES, CHUNK)

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00153-channel-cost.json'
WIDTHS = (256, 512, 1024, 2048)
SHAPE = (4, 512)
BUDGET = 720


def identity():
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    files = ('channel_model', 'channel_cost', 'channel_reference', 'normalized_cost',
             'crossed_graph', 'crossed', 'story_normalized', 'story_rate',
             'qk_scale_model', 'normalized_stories', 'story_corpus')
    return dict(spec_sha256=digest(SPEC), source={n: digest(HERE/(n+'.py')) for n in files},
                gpu='NVIDIA GeForce RTX 4090', torch=torch.__version__)


def jobs():
    order = random.Random(165).sample(ARMS, len(ARMS))
    for r in range(4):
        for width in WIDTHS:
            for arm in order[r:] + order[:r]:
                yield r, width, arm


def prepare(arm, width, r, pilot):
    torch.manual_seed(1461+r)
    model = Reader(arm, width).cuda()
    x, rates = (a.cuda() for a in inputs(SHAPE, r, pilot))
    meta = dict(arm=arm, width=width, shape=list(SHAPE), round=r, seed=1461+r, byte_seed=1591+r,
                batches=signature(x), rates=signature(rates), initial=signature(flat(model)),
                parameters=sum(p.numel() for p in model.parameters()))
    return model, x, rates, meta


@torch.no_grad()
def projections(model, x):
    """Record values outside capture. Remove all inspection hooks before parity."""
    before, after = [], []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        with ExitStack() as scope:
            for layer in model.layers:
                scope.enter_context(layer.qkv.register_forward_hook(
                    lambda m, i, z: before.append(z), prepend=True))
                scope.enter_context(layer.qkv.register_forward_hook(lambda m, i, z: after.append(z)))
            baseline = model(x)
        assert torch.isfinite(baseline).all() and len(before) == len(after) == 4
        suffix = []
        for cut in (127, 128, x.shape[1]//2):
            changed = x.clone()
            changed[:, cut:] = 255 - changed[:, cut:]
            moved = model(changed)
            assert torch.isfinite(moved).all() and not torch.equal(baseline[:, cut:], moved[:, cut:])
            suffix.append(float((baseline[:, :cut]-moved[:, :cut]).abs().max()))
    layers = []
    for raw, used in zip(before, after, strict=True):
        assert raw.dtype == used.dtype == torch.bfloat16
        mismatch = int(torch.count_nonzero(used != qk_scale_model.normalize(raw.view(-1, 4*3*64)).view_as(used)))
        values = int(torch.count_nonzero(raw.view(-1, 3, 64)[:, 2] != used.view(-1, 3, 64)[:, 2]))
        q, k, _ = used.view(-1, 3, 64).unbind(1)
        bound = float(q.float().norm(dim=-1).max()*k.float().norm(dim=-1).max()/8)
        layers.append(dict(mismatch=mismatch, values=values, bound=bound))
    return dict(layers=layers, suffix=suffix)


@torch.no_grad()
def native_link(model, x):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        a = model(x)
        moved = x.clone()
        moved[:, 0] = 255-moved[:, 0]
        gap = (model(moved)-a).abs()
        return min(float(gap[:, i].amax()) for i in (0, 384, -1))


def qualify(arm, width):
    model, x, rates, meta = prepare(arm, width, 0, True)
    batch = x[0].long()[:, :-1]
    checks = projections(model, batch)
    link = native_link(model, batch)
    torch.manual_seed(1461)
    other = Reader(arm, width)
    ref = channel_reference.check(other, batch[:1, :16].cpu())
    return dict(**meta, **checks, link=link, ref=ref, **parity(model, other.cuda(), x, rates))


def parity_ok(row, rates):
    steps = row['steps']
    assert len(steps) == 8 and [s['rate'] for s in steps] == rates.tolist()
    assert steps[0]['first_batch'] and steps[0]['first_rate']
    assert all(len(s[k]) == 2 and all(math.isfinite(x) for x in s[k])
               for s in steps for k in ('eager', 'graph'))
    assert all(math.isfinite(row[k]) and row[k] >= 0 for k in ('graph_shift', 'eager_shift', 'delta'))
    assert len(row['layers']) == 4 and len(row['suffix']) == 3
    return (row['still'] and min(row['graph_shift'], row['eager_shift']) > 0 and
            row['delta'] <= .02*row['eager_shift'] and
            all(s['counts'] and s['correct'] and abs(s['graph'][0]-s['eager'][0]) <= .01
                for s in steps) and
            all(v['mismatch'] == v['values'] == 0 and 0 < v['bound'] <= 8.2
                for v in row['layers']))


def observations(info):
    rows = info['rows']
    assert [(v['width'], v['arm']) for v in rows] == [(w, a) for w in WIDTHS for a in ARMS]
    x, rates = inputs(SHAPE, 0, True)
    hashes = {}
    for row in rows:
        w, arm, ref = row['width'], row['arm'], row['ref']
        assert (row['round'], row['seed'], row['byte_seed']) == (0, 1461, 1591)
        assert row['shape'] == list(SHAPE) and row['batches'] == signature(x)
        assert row['rates'] == signature(rates) and ref['params'] == row['parameters']
        assert ref['reach'] == (2 if arm == 'Fixed' else w//64)
        hashes[w, arm] = row['initial']
    assert info['schedule_errors'] == 0
    starts = [hashes[256, 'Dense'] == info['dense156'] ==
              'a86cb28b6897b66b4ee925012439e507784ecfc5c2d32db2a92a1a9470377402']
    starts.extend(hashes[w, 'Fixed'] == hashes[w, 'Cycle'] for w in WIDTHS)
    obs = []
    def add(metric, group, values, reduce=min):
        assert all(math.isfinite(x) for x in values)
        obs.append(dict(metric=metric, group=group, value=reduce(values), count=len(values)))
    add('reach', 'native long link', [r['link'] for r in rows])
    add('initial', 'identical', [int(v) for v in starts])
    add('wrong pairing', 'sensitive', [r['ref']['miswire'] for r in rows
                                      if r['arm'] in ('Cycle', 'Butterfly')])
    add('plain', 'sensitive', [r['ref']['plain'] for r in rows])
    add('detected', 'stale', [int(not s['first_batch'] and not s['first_rate'])
                               for r in rows for s in r['steps'][1:]])
    add('fp64', 'logits', [r['ref']['error'] for r in rows], max)
    add('suffix', 'prefix', [v for r in rows for v in r['suffix']], max)
    add('parity', 'eight updates', [int(parity_ok(r, rates)) for r in rows])
    return obs


def admitted(info):
    assert all(info[k] == v for k, v in identity().items())
    assert info['device']['name'] == info['gpu'] and 0 < info['seconds'] < BUDGET
    assert observations(info) == info['observations']
    spec = read(SPEC)
    rules = spec['input'] + spec['control'] + spec['measurement']
    for item, rule in zip(info['observations'], rules, strict=True):
        assert all(item[k] == rule[k] for k in ('metric', 'group'))
        assert item['count'] >= rule['min_count']
        v, limit = item['value'], rule['limit']
        assert {'==': v == limit, '<': v < limit, '<=': v <= limit, '>': v > limit}[rule['op']], item


def setup(out, start):
    assert not (out/'setup.json').exists()
    info = identity()
    torch.manual_seed(1461)
    baseline = story_normalized.Reader('Dense')
    info.update(device=device(info['gpu']), schedule_errors=story_rate.check_schedule(),
                dense156=signature(flat(baseline)), rows=[])
    for width in WIDTHS:
        for arm in ARMS:
            item = qualify(arm, width)
            info['rows'].append(item)
            print(width, arm, item['ref'], 'link', item['link'], 'relative', item['delta']/item['eager_shift'])
            gc.collect()
    info['observations'] = observations(info)
    info['seconds'] = time.perf_counter()-start
    write(out/'setup.json', info)
    print(info['observations'])
    admitted(info)


def timed(r, width, arm):
    crossed.sinusoid.cache_clear()  # Keep peak allocation local to this width.
    gc.collect()
    torch.cuda.empty_cache()
    model, x, rates, meta = prepare(arm, width, r, False)
    # Equalize lazy positional tables across the four arms.
    crossed.sinusoid(model.width, x.device)
    meter = torch.empty(UPDATES, 2, device='cuda')
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    step = Step(model, x[0])
    torch.cuda.synchronize()
    startup = time.perf_counter_ns()-start
    startup_peak = torch.cuda.max_memory_allocated()
    check_reset(step)
    assert signature(flat(model)) == meta['initial']
    torch.cuda.reset_peak_memory_stats()  # Exclude the temporary flattened audit copy.
    for i in range(WARM):
        meter[i].copy_(step(x[i], rates[i]))
    torch.cuda.synchronize()
    durations = []
    for begin in range(WARM, UPDATES, CHUNK):
        start = time.perf_counter_ns()
        for i in range(begin, begin+CHUNK):
            meter[i].copy_(step(x[i], rates[i]))
        torch.cuda.synchronize()
        durations.append(time.perf_counter_ns()-start)
    peak = max(startup_peak, torch.cuda.max_memory_allocated())
    assert torch.isfinite(meter).all() and counters(step, UPDATES)
    assert torch.equal(step.batch, x[-1].long()) and torch.equal(step.lr, rates[-1])
    return dict(**meta, startup_ns=startup, sample_ns=durations, peak_bytes=peak,
                meter=meter.tolist(), steps=UPDATES)


def run(out, start):
    assert not (out/'timing.json').exists()
    info = read(out/'setup.json')
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET-info['seconds']-(time.perf_counter()-start)))
    admitted(info)
    assert device(info['gpu']) == info['device']
    record = dict(setup=digest(out/'setup.json'), device=info['device'], rows=[])
    for r, width, arm in jobs():
        row = timed(r, width, arm)
        record['rows'].append(row)
        print(r, width, arm, 'ms', round(median(row['sample_ns'])/CHUNK/1e6, 3))
        record['seconds'] = time.perf_counter()-start
        write(out/'timing.json', record)


if __name__ == '__main__':
    def timeout(*_):
        raise TimeoutError('F165 combined 12 minute execution budget exhausted')
    if not __debug__:
        raise RuntimeError('F165 requires Python assertions enabled')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(BUDGET)
    started = time.perf_counter()
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    {'setup': setup, 'run': run}[sys.argv[1]](output, started)
