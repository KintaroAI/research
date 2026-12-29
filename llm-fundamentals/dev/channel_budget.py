"""F167. Fit ordinary narrower Dense controls using the F166 trainer unchanged."""
import gc
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from torch import nn

import channel_cost as cost
import channel_model
import channel_reference
import channel_stories as stories
from crossed_graph import digest, flat, write
from normalized_cost import signature, device

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00155-channel-budget.json'
WIDTHS = {1024: (384, 512), 2048: (512, 768, 1024)}
BUDGET = 25*60
read = stories.read


class Dense(channel_model.Reader):
    """Use the same blocks for the 6- and 12-head cases. Dense needs no pairing bits."""
    def __init__(self, width):
        nn.Module.__init__(self)
        if width not in (384, 512, 768, 1024):
            raise ValueError(width)
        self.arm, self.width = 'Dense', width
        self.embed = nn.Embedding(256, width)
        nn.init.normal_(self.embed.weight, std=.03)
        self.layers = nn.ModuleList(channel_model.Layer('Dense', width, i) for i in range(4))
        self.norm = nn.LayerNorm(width)


@torch.no_grad()
def reference(model, x):
    """Reconstruct straight matrix operations with the F165 explicit softmax."""
    width = model.width
    assert x.ndim == 2 and x.device.type == 'cpu'
    assert sum(p.numel() for p in model.parameters()) == 48*width**2+274*width
    model.double()
    try:
        def product(z, projection):
            stage, = projection.stages
            w, = stage.weight.unbind()
            return z @ w
        t = torch.arange(x.shape[1], dtype=torch.float32)
        freq = 10000**(-torch.arange(0, width, 2, dtype=torch.float32)/width)
        phase = t[:, None]*freq
        z = model.embed.weight[x] + .015*torch.stack([phase.sin(), phase.cos()], -1).flatten(1)
        norm = channel_reference._norm
        for layer in model.layers:
            qkv = product(norm(z, layer.norm1), layer.qkv)
            z = z + product(channel_reference._attention(qkv, True), layer.out)
            u = product(norm(z, layer.norm2), layer.up)
            activated = .5*u*(1+torch.tanh(math.sqrt(2/math.pi)*(u+.044715*u**3)))
            z = z + product(activated, layer.down)
        expected = norm(z, model.norm) @ model.embed.weight.T
        return float((model(x)-expected).abs().max())
    finally:
        model.float()


def factory(arm, width, seed):
    assert arm == 'Dense'
    torch.manual_seed(seed)
    return Dense(width).cuda()


def sources(prior, full):
    plan = read(SPEC)
    assert plan['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    origin = read(full/'setup.json')
    assert all(origin[k] == v for k, v in stories.sources(prior).items())
    return dict(spec_sha256=digest(SPEC), source=digest(Path(__file__)),
                setup166=digest(full/'setup.json'), torch=torch.__version__)


@torch.no_grad()
def initial(width, x):
    errors = 0
    hashes = {}
    for seed in stories.SEEDS:
        torch.manual_seed(seed)
        model = Dense(width)
        hashes[str(seed)] = signature(flat(model))
        if width in (512, 1024):
            torch.manual_seed(seed)
            base = channel_model.Reader('Dense', width)
            errors += int(not torch.equal(flat(model), flat(base)))
            errors += int(not torch.equal(model(x), base(x)))
    return dict(errors=errors, initial=hashes, fp64=reference(model, x))


def setup(out, cache, prior, full, wide):
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'setup-{wide}.json'
    assert not path.exists()
    origin = read(full/'setup.json')
    stories.admitted(origin, cache, prior)
    gpu = device(stories.DEVICES[wide])
    assert gpu == origin['devices'][str(wide)]
    examples = stories.data(cache, 'train')[stories.draws(stories.SEEDS[0])[:8]]
    inputs = examples.cuda()
    schedule = stories.rates().cuda()
    job = dict(**sources(prior, full), device=gpu, wide=wide, batches=signature(inputs),
               rates=signature(schedule), rows=[])
    with patch.object(stories, 'model_for', factory):
        for width in WIDTHS[wide]:
            control = initial(width, examples[0, :1, :16].long())
            fit = stories.qualify('Dense', width, inputs, schedule)
            job['rows'].append(dict(**fit, reference=control, errors=stories.score_errors(inputs[0])))
            print(wide, width, 'FP64', control['fp64'], 'same batch', fit['before'], fit['after'])
            gc.collect()
    write(path, job)


def observations(info, prior, full):
    origin = read(full/'setup.json')
    assert all(origin[k] == info[k] for k in ('bigram', 'rates', 'devices', 'draws'))
    assert origin['rates'] == signature(stories.rates())
    pilot = stories.rates()[:8].clone()
    pilot[3] = 0.
    trials, controls, errors = [], [], 0
    for wide, widths in WIDTHS.items():
        trial = info['checks'][str(wide)]
        assert all(trial[k] == v for k, v in sources(prior, full).items())
        assert trial['wide'] == wide and trial['device'] == info['devices'][str(wide)]
        assert [r['width'] for r in trial['rows']] == list(widths)
        for rec in trial['rows']:
            assert rec['arm'] == 'Dense'
            assert rec['initial'] == rec['reference']['initial']['1461']
            errors += int(trial['batches'] != origin['checks'][str(wide)]['batches']
                          or trial['rates'] != info['rates'])
            if rec['width'] in (512, 1024):
                controls.append(rec['reference']['errors'])
            assert not any(s['first_batch'] or s['first_rate'] for s in rec['steps'][1:])
            assert all(math.isfinite(rec[k]) for k in ('link', 'before', 'after'))
            assert 0 <= rec['reference']['fp64'] < math.inf
            trials.append(rec)
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))

    add('errors', 'stream', errors, len(trials))
    add('link', 'first to last', min(r['link'] for r in trials), len(trials))
    add('errors', 'known scores', sum(r['errors'] for r in trials), len(trials)*stories.B*stories.T)
    add('improvement', 'same batch', min(r['before']-r['after'] for r in trials), len(trials))
    add('errors', 'original', sum(controls), len(controls))
    add('fp64', 'logits', max(r['reference']['fp64'] for r in trials), len(trials))
    suffix = [s for r in trials for s in r['suffix']]
    add('suffix', 'prefix', max(suffix), len(suffix))
    add('parity', 'updates', int(all(cost.parity_ok(r, pilot) for r in trials)), len(trials))
    return obs


def admitted(info, cache, prior, full):
    assert all(info[k] == v for k, v in sources(prior, full).items())
    stories.admitted(read(full/'setup.json'), cache, prior)
    assert observations(info, prior, full) == info['observations']
    spec = read(SPEC)
    for obs, rule in zip(info['observations'], spec['input']+spec['control']+spec['measurement'], strict=True):
        assert all(obs[k] == rule[k] for k in ('metric', 'group'))
        assert obs['count'] >= rule['min_count']
        v, limit = obs['value'], rule['limit']
        assert {'==': v == limit, '<=': v <= limit, '<': v < limit, '>': v > limit}[rule['op']], obs


def combine(out, cache, prior, full):
    assert not (out/'setup.json').exists()
    origin = read(full/'setup.json')
    checks = {str(wide): read(out/f'setup-{wide}.json') for wide in WIDTHS}
    info = dict(**sources(prior, full), checks=checks,
                **{k: origin[k] for k in ('bigram', 'rates', 'devices', 'draws')})
    info['observations'] = observations(info, prior, full)
    print(info['observations'])
    write(out/'setup.json', info)
    admitted(info, cache, prior, full)


def run(out, cache, prior, full, wide):
    info = read(out/'setup.json')
    admitted(info, cache, prior, full)
    gpu = device(stories.DEVICES[wide])
    assert gpu == info['devices'][str(wide)]
    work = out/str(wide)
    work.mkdir()
    write(work/'setup.json', info)
    assert digest(work/'setup.json') == digest(out/'setup.json')
    train = stories.data(cache, 'train')
    valid = stories.data(cache, 'validation', 256).cuda()
    report = stories.data(cache, 'report', 2048).cuda()
    lr = stories.rates().cuda()
    assert signature(lr) == info['rates']
    widths = WIDTHS[wide]
    local = dict(info, devices={str(w): gpu for w in widths})
    starts = {v['width']: v['reference']['initial'] for v in info['checks'][str(wide)]['rows']}
    deadline = time.monotonic()+BUDGET
    with patch.object(stories, 'model_for', factory):
        for seed, order in zip(stories.SEEDS, (widths, widths[::-1]), strict=True):
            ids = stories.draws(seed)
            assert signature(ids) == info['draws'][str(seed)]
            batches = train[ids].cuda()
            for width in order:
                if time.monotonic() >= deadline:
                    raise TimeoutError('F167 training budget exhausted')
                gc.collect()
                torch.cuda.empty_cache()
                (work/str(width)).mkdir(exist_ok=True)
                stories.fit(work, width, seed, 'Dense', batches, valid, report, lr, local, deadline)
                saved = read(work/str(width)/f'Dense-{seed}.json')
                assert saved['initial'] == starts[width][str(seed)]


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F167 requires Python assertions enabled')
    args = [Path(s) for s in sys.argv[2:6]]
    if sys.argv[1] == 'combine':
        combine(*args)
    else:
        {'setup': setup, 'run': run}[sys.argv[1]](*args, int(sys.argv[6]))
