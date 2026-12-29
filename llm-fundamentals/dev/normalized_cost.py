"""F159. Disposable normalized F156 readers on the F144 full-update graph."""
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

import normalized_stories as f156
import crossed
from crossed_graph import Step, digest, flat, write
from story_corpus import fingerprint
from story_normalized import Reader, _project

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00147-normalized-cost.json'
ARMS = ('Dense', 'Tree', 'Exact', 'Cross')
SHAPES = ((8, 2048), (2, 8192), (1, 16384), (1, 32768))
WARM, SAMPLES, CHUNK = 8, 5, 16
UPDATES = WARM + SAMPLES*CHUNK
BUDGET = 600
read = f156.read


def jobs():
    order = random.Random(159).sample(ARMS, len(ARMS))
    for r in range(4):
        for shape in SHAPES:
            for arm in order[r:] + order[:r]:
                yield r, shape, arm


def identity(prior):
    """Require the exact F156 model sources and admitted setup, without loading data."""
    old = f156.qualified(156, prior)
    assert '4090' in old['gpu'] and old['torch'] == torch.__version__
    spec = read(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    files = ('normalized_cost', 'check_normalized_cost', 'verify_crossed')
    return dict(spec_sha256=digest(SPEC), prior156=digest(prior/'setup.json'),
                source={n: digest(HERE/(n+'.py')) for n in files},
                gpu=old['gpu'], torch=torch.__version__, schedule=old['rate_sha'],
                starts={a: old['fits'][a]['initial'] for a in ARMS})


def device(gpu):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == gpu
    prop = torch.cuda.get_device_properties(0)
    return dict(name=gpu, uuid=str(prop.uuid), cuda=torch.version.cuda)


def signature(x):
    return fingerprint(x.detach().cpu().contiguous().numpy())


def inputs(shape, r, pilot):
    b, t = shape
    g = torch.Generator().manual_seed(1591+r)
    x = torch.randint(256, (UPDATES, b, t+1), generator=g, dtype=torch.uint8)
    rates = f156.rate.lower()[:UPDATES].clone()
    if pilot:
        x, rates = x[:WARM], rates[:WARM]
        rates[3] = 0
    return x, rates


def wiring(model, arm):
    """Exact uses Cross projections and permutations but all prior tokens."""
    crossed_channels = arm in ('Exact', 'Cross')
    name = 'Cross' if crossed_channels else arm
    assert type(model) is Reader and model.arm == name and model.width == 256
    assert model.kind == ('tree' if arm in ('Tree', 'Cross') else 'dense')
    assert {k: tuple(w.shape) for k, w in model.named_parameters()} == f156.audit.f143.shapes(name)
    order = torch.arange(256).view(4, 64)[[0, 2, 1, 3]].flatten() if crossed_channels else None
    for index in (model.order, model.inv):
        if order is None:
            assert index is None
        else:
            assert torch.equal(index.cpu(), order)  # This permutation is its own inverse.
    projections = {layer.qkv for layer in model.layers}
    assert len(projections) == 4
    for module in model.modules():
        assert not module._forward_pre_hooks and not module._backward_hooks
        assert list(module._forward_hooks.values()) == ([_project] if module in projections else [])
    assert all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters())


@torch.no_grad()
def reference(arm, x):
    torch.manual_seed(1461)
    model = Reader(arm).eval()
    wiring(model, arm)
    initial = signature(flat(model))
    plain = crossed.Reader(model.arm).eval()
    plain.kind = model.kind
    plain.load_state_dict(model.state_dict())
    error = f156.audit.fp64_check(model, arm, x)
    change = float((model.double()(x[None]) - plain.double()(x[None])).abs().max())
    return dict(initial=initial, reference=error, change=change)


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
        mismatch = int(torch.count_nonzero(used != f156.high.normalize(raw)))
        values = int(torch.count_nonzero(raw.view(-1, 3, 64)[:, 2] != used.view(-1, 3, 64)[:, 2]))
        bound = f156.high.bound(used, model.kind == 'tree')
        layers.append(dict(mismatch=mismatch, values=values, bound=bound))
    return dict(layers=layers, suffix=suffix)


def counters(step, n):
    params = list(step.model.parameters())
    assert set(step.opt.state) == set(params)
    counts = torch.stack([step.opt.state[p]['step'] for p in params])
    return bool((counts == n).all())


def check_reset(step):
    assert step.graph is not None and step.opt.param_groups[0]['lr'] is step.lr
    assert counters(step, 0)
    assert all(not torch.count_nonzero(v) for state in step.opt.state.values() for v in state.values())


def parity(model, other, x, rates):
    start = flat(model)
    graph = Step(model, x[0])
    check_reset(graph)
    eager = Step(other, x[0], graph=False)
    assert torch.equal(start, flat(model)) and torch.equal(start, flat(other)) and eager.graph is None
    rows = []
    for i, (batch, rate) in enumerate(zip(x, rates, strict=True)):
        if i == 3:
            assert float(rate) == 0.
            old_graph, old_eager = flat(model), flat(other)
        a, b = graph(batch, rate).tolist(), eager(batch, rate).tolist()
        if i == 3:
            still = torch.equal(old_graph, flat(model)) and torch.equal(old_eager, flat(other))
        correct = torch.equal(batch.long(), graph.batch) and torch.equal(rate, graph.lr)
        rows.append(dict(graph=a, eager=b, rate=float(rate), correct=correct,
                         first_batch=torch.equal(x[0].long(), graph.batch),
                         first_rate=torch.equal(rates[0], graph.lr),
                         counts=counters(graph, i+1) and counters(eager, i+1)))
    return dict(steps=rows, still=still, eager_shift=float((flat(other)-start).norm()),
                graph_shift=float((flat(model)-start).norm()), delta=float((flat(model)-flat(other)).norm()))


def prepare(arm, shape, r, pilot):
    model = f156.base.reader(arm, 1461+r)
    wiring(model, arm)
    x, rates = (a.cuda() for a in inputs(shape, r, pilot))
    meta = dict(arm=arm, shape=list(shape), round=r, seed=1461+r, byte_seed=1591+r,
                batches=signature(x), rates=signature(rates), initial=signature(flat(model)),
                parameters=sum(p.numel() for p in model.parameters()))
    return model, x, rates, meta


def qualify(arm, shape):
    model, x, rates, meta = prepare(arm, shape, 0, True)
    checks = projections(model, x[0].long()[:, :-1])
    wiring(model, arm)
    other = f156.base.reader(arm, 1461)
    wiring(other, arm)
    return dict(**meta, **checks, **parity(model, other, x, rates))


def observations(info):
    """Rebuild every lab measurement from native checks. Missing cells are fatal."""
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))

    rows, refs = info['rows'], info['references']
    assert [(r['shape'], r['arm']) for r in rows] == [(list(s), a) for s in SHAPES for a in ARMS]
    assert set(refs) == set(ARMS)
    for arm, item in refs.items():
        assert item['initial'] == info['starts'][arm]
    for shape in SHAPES:
        x, rates = inputs(shape, 0, True)
        batch_sha, rate_sha = signature(x), signature(rates)
        for row in (r for r in rows if r['shape'] == list(shape)):
            assert (row['round'], row['seed'], row['byte_seed']) == (0, 1461, 1591)
            assert row['batches'] == batch_sha and row['rates'] == rate_sha
            assert row['parameters'] == f156.audit.f143.parameters(row['arm'])
            assert [v['rate'] for v in row['steps']] == rates.tolist()
            assert row['steps'][0]['first_batch'] and row['steps'][0]['first_rate']
            assert len(row['layers']) == 4 and len(row['suffix']) == 3
    steps = [v for r in rows for v in r['steps']]
    later = [v for r in rows for v in r['steps'][1:]]
    layers = [v for r in rows for v in r['layers']]
    cuts = [v for r in rows for v in r['suffix']]
    assert all(len(s[k]) == 2 and all(math.isfinite(x) for x in s[k])
               for s in steps for k in ('eager', 'graph'))
    assert all(math.isfinite(r[k]) and r[k] >= 0
               for r in rows for k in ('eager_shift', 'graph_shift', 'delta'))
    add('errors', 'initialization and wiring', sum(r['initial'] != info['starts'][r['arm']] for r in rows), len(rows))
    add('errors', 'schedule', info['schedule_errors'], 100000)
    add('errors', 'batch or rate', sum(not s['correct'] for s in steps), len(steps))
    for kind in ('batch', 'rate'):
        add('missed', 'stale '+kind, sum(s['first_'+kind] for s in later), len(later))
    add('ineffective', 'plain logits', sum(r['change'] <= .001 for r in refs.values()), len(refs))
    add('errors', 'weight changes', sum(not r['still'] or min(r['graph_shift'],r['eager_shift']) <= 0
                                        for r in rows), len(rows))
    add('error', 'explicit FP64', max(r['reference'] for r in refs.values()), len(refs))
    add('errors', 'BF16 projections', sum(v['mismatch']+v['values'] for v in layers), len(layers))
    add('bound', 'attention scores', max(v['bound'] for v in layers), len(layers))
    add('error', 'prefix', max(cuts), len(cuts))
    add('errors', 'optimizer', sum(not v['counts'] for v in steps), len(steps))
    add('loss gap', 'graph and eager', max(abs(v['graph'][0]-v['eager'][0]) for v in steps), len(steps))
    add('relative', 'displacement', max(r['delta']/r['eager_shift'] if r['eager_shift'] else 1.
                                        for r in rows), len(rows))
    return obs


def admitted(info, prior):
    assert all(info[k] == v for k, v in identity(prior).items())
    assert info['device']['name'] == info['gpu'] and 0 < info['seconds'] < BUDGET
    assert observations(info) == info['observations']
    spec = read(SPEC)
    rules = spec['input'] + spec['control'] + spec['measurement']
    metrics = {(x['metric'], x['group']): x for x in info['observations']}
    assert len(metrics) == len(rules) == len(info['observations'])
    for rule in rules:
        item = metrics[rule['metric'], rule['group']]
        value, limit = item['value'], rule['limit']
        assert math.isfinite(value) and item['count'] >= rule['min_count']
        assert {'==': value == limit, '<': value < limit, '<=': value <= limit}[rule['op']], item


def setup(out, prior, start):
    assert not (out/'setup.json').exists()
    info = identity(prior)
    prefix = inputs(SHAPES[0], 0, True)[0][0, 0, :512].long()
    info.update(device=device(info['gpu']), schedule_errors=f156.rate.check_schedule(),
                references={a: reference(a, prefix) for a in ARMS}, rows=[])
    for shape in SHAPES:
        for arm in ARMS:
            row = qualify(arm, shape)
            info['rows'].append(row)
            print(shape, arm, 'delta', row['delta'], 'eager displacement', row['eager_shift'])
            gc.collect()
    info['observations'] = observations(info)
    info['seconds'] = time.perf_counter()-start
    write(out/'setup.json', info)
    print(info['observations'])
    admitted(info, prior)


def timed(r, shape, arm):
    gc.collect()
    torch.cuda.empty_cache()
    model, x, rates, meta = prepare(arm, shape, r, False)
    # Equalize lazy positional tables and interval caches across the four arms.
    crossed.sinusoid(model.width, x.device)
    crossed.intervals(shape[1]//crossed.BLOCK, x.device)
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


def run(out, prior, start):
    assert not (out/'timing.json').exists()
    info = read(out/'setup.json')
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET-info['seconds']-(time.perf_counter()-start)))
    admitted(info, prior)
    assert device(info['gpu']) == info['device']
    record = dict(setup=digest(out/'setup.json'), device=info['device'], rows=[])
    for r, shape, arm in jobs():
        row = timed(r, shape, arm)
        record['rows'].append(row)
        print(r, shape, arm, 'ms', round(median(row['sample_ns'])/CHUNK/1e6, 3))
        record['seconds'] = time.perf_counter()-start
        write(out/'timing.json', record)


if __name__ == '__main__':
    def timeout(*_):
        raise TimeoutError('F159 combined 10 minute execution budget exhausted')
    if not __debug__:
        raise RuntimeError('F159 requires Python assertions enabled')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(BUDGET)
    started = time.perf_counter()
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    with f156.enable(156):
        {'setup': setup, 'run': run}[sys.argv[1]](output, Path(sys.argv[3]), started)
