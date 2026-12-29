"""F169. Change the width of the groups, then the frequency of changing partners."""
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
import channel_stories as stories
import check_channel_stories as audit
from crossed_graph import digest, flat, write
from normalized_cost import device, signature
from story_normalized import _project

SPEC = Path(__file__).resolve().parents[1]/'tasks/00157-channel-groups.json'
ARMS = ('Cycle256', 'Layer256')
BUDGET = 24*60
read = stories.read


class Layer(channel_model.Layer):
    """Keep the original forward and initialization. One BMM with 256-wide groups."""
    def __init__(self, arm, width, index):
        nn.Module.__init__(self)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        levels = (width//128).bit_length()-1
        for j, (name, n, m) in enumerate([('qkv', 1, 3), ('out', 1, 1), ('up', 1, 4), ('down', 4, 1)]):
            bit = (4*index+j if arm == 'Cycle256' else index) % levels
            stage = channel_model.Stage(n*width, m*width, width//256, bit, False)
            setattr(self, name, Group(stage))
        self.qkv.register_forward_hook(_project)


class Group(channel_model.Map):
    def __init__(self, stage):
        nn.Module.__init__(self)
        self.stages = nn.ModuleList([stage])


class Reader(channel_model.Reader):
    def __init__(self, arm, width):
        nn.Module.__init__(self)
        if arm not in ARMS or width not in (512, 1024, 2048):
            raise ValueError((arm, width))
        self.arm, self.width = arm, width
        self.embed = nn.Embedding(256, width)
        nn.init.normal_(self.embed.weight, std=.03)
        self.layers = nn.ModuleList(Layer(arm, width, i) for i in range(4))
        self.norm = nn.LayerNorm(width)


def factory(arm, width, seed):
    torch.manual_seed(seed)
    return Reader(arm, width).cuda()


def reference(model, x):
    from channel_group_reference import check
    return check(model, x)


def sources(prior, full, budget):
    import channel_group_reference as oracle
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    original = read(full/'setup.json')
    assert all(original[k] == v for k, v in stories.sources(prior).items())
    result = read(full/'verified.json')
    assert result['setup'] == digest(full/'setup.json') and result['source'] == audit.sources()
    assert read(budget/'verified.json')['prior'] == digest(full/'verified.json')
    assert all(v['complete'] and v['dense_ok'] for v in result['widths'].values())
    return dict(spec_sha256=digest(SPEC), source=digest(Path(__file__)), oracle=digest(Path(oracle.__file__)),
                full=digest(full/'verified.json'), budget=digest(budget/'verified.json'), torch=torch.__version__)


def starts(arm, width, prefix):
    hashes, ref = {}, None
    for seed in stories.SEEDS:
        torch.manual_seed(seed)
        model = Reader(arm, width)
        hashes[str(seed)] = signature(flat(model))
        if seed == stories.SEEDS[0]:
            ref = reference(model, prefix)
    return dict(starts=hashes, ref=ref)


def setup(out, cache, prior, full, budget, width):
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'setup-{width}.json'
    assert not path.exists()
    origin = read(full/'setup.json')
    stories.admitted(origin, cache, prior)
    gpu = device(stories.DEVICES[width])
    assert gpu == origin['devices'][str(width)]
    xs = stories.data(cache, 'train')[stories.draws(stories.SEEDS[0])[:8]]
    inputs = xs.cuda()
    schedule = stories.rates().cuda()
    info = dict(**sources(prior, full, budget), device=gpu, width=width, batches=signature(inputs),
                rates=signature(schedule), rows=[])
    with patch.object(stories, 'model_for', factory):
        for arm in ARMS:
            ref = starts(arm, width, xs[0, :1, :16].long())
            fit = stories.qualify(arm, width, inputs, schedule)
            info['rows'].append(dict(**fit, **ref, errors=stories.score_errors(inputs[0])))
            print(width, arm, ref['ref'], 'same batch', fit['before'], fit['after'])
            gc.collect()
    write(path, info)


def observations(info, prior, full, budget):
    origin = read(full/'setup.json')
    assert all(origin[k] == info[k] for k in ('bigram', 'rates', 'devices', 'draws'))
    assert origin['rates'] == signature(stories.rates())
    pilot = stories.rates()[:8].clone()
    pilot[3] = 0.
    trials, errors = [], 0
    for width in stories.DEVICES:
        trial = info['checks'][str(width)]
        assert all(trial[k] == v for k, v in sources(prior, full, budget).items())
        assert trial['width'] == width and trial['device'] == info['devices'][str(width)]
        assert [r['arm'] for r in trial['rows']] == list(ARMS)
        base = origin['checks'][str(width)]
        for rec in trial['rows']:
            assert rec['width'] == width and rec['ref']['reach'] == width//128
            assert rec['ref']['params'] == 48*256*width+274*width
            assert set(rec['starts']) == {str(s) for s in stories.SEEDS}
            errors += int(rec['initial'] != rec['starts']['1461'] or
                          rec['starts'] != trial['rows'][0]['starts'] or
                          rec['embed'] != base['rows'][0]['embed'] or
                          trial['batches'] != base['batches'] or trial['rates'] != info['rates'])
            assert not any(s['first_batch'] or s['first_rate'] for s in rec['steps'][1:])
            assert all(math.isfinite(rec[k]) for k in ('link', 'before', 'after'))
            assert 0 <= rec['ref']['error'] < math.inf and math.isfinite(rec['ref']['wrong'])
            trials.append(rec)
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))
    add('errors', 'identity', errors, len(trials))
    add('link', 'long', min(r['link'] for r in trials), len(trials))
    add('errors', 'scorer', sum(r['errors'] for r in trials), len(trials)*stories.B*stories.T)
    add('improvement', 'same batch', min(r['before']-r['after'] for r in trials), len(trials))
    add('sensitivity', 'wrong bit', min(r['ref']['wrong'] for r in trials), len(trials))
    add('fp64', 'logits', max(r['ref']['error'] for r in trials), len(trials))
    suffix = [s for r in trials for s in r['suffix']]
    add('suffix', 'prefix', max(suffix), len(suffix))
    add('parity', 'updates', int(all(cost.parity_ok(r, pilot) for r in trials)), len(trials))
    return obs


def admitted(info, cache, prior, full, budget):
    assert all(info[k] == v for k, v in sources(prior, full, budget).items())
    stories.admitted(read(full/'setup.json'), cache, prior)
    assert observations(info, prior, full, budget) == info['observations']
    spec = read(SPEC)
    for obs, rule in zip(info['observations'], spec['input']+spec['control']+spec['measurement'], strict=True):
        assert all(obs[k] == rule[k] for k in ('metric', 'group'))
        assert obs['count'] >= rule['min_count']
        v, limit = obs['value'], rule['limit']
        assert {'==': v == limit, '<=': v <= limit, '<': v < limit, '>': v > limit}[rule['op']], obs


def combine(out, cache, prior, full, budget):
    assert not (out/'setup.json').exists()
    origin = read(full/'setup.json')
    checks = {str(w): read(out/f'setup-{w}.json') for w in stories.DEVICES}
    info = dict(**sources(prior, full, budget), checks=checks,
                **{k: origin[k] for k in ('bigram', 'rates', 'devices', 'draws')})
    info['observations'] = observations(info, prior, full, budget)
    print(info['observations'])
    write(out/'setup.json', info)
    admitted(info, cache, prior, full, budget)


def run(out, cache, prior, full, budget, width):
    info = read(out/'setup.json')
    admitted(info, cache, prior, full, budget)
    assert device(stories.DEVICES[width]) == info['devices'][str(width)]
    (out/str(width)).mkdir()
    train = stories.data(cache, 'train')
    valid = stories.data(cache, 'validation', 256).cuda()
    report = stories.data(cache, 'report', 2048).cuda()
    lr = stories.rates().cuda()
    assert signature(lr) == info['rates']
    deadline = time.monotonic()+BUDGET
    with patch.object(stories, 'model_for', factory):
        for seed, order in zip(stories.SEEDS, (ARMS, ARMS[::-1]), strict=True):
            ids = stories.draws(seed)
            assert signature(ids) == info['draws'][str(seed)]
            batches = train[ids].cuda()
            for arm in order:
                if time.monotonic() >= deadline:
                    raise TimeoutError('F169 training budget exhausted')
                gc.collect()
                torch.cuda.empty_cache()
                stories.fit(out, width, seed, arm, batches, valid, report, lr, info, deadline)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F169 requires Python assertions enabled')
    args = [Path(s) for s in sys.argv[2:7]]
    if sys.argv[1] == 'combine':
        combine(*args)
    else:
        {'setup': setup, 'run': run}[sys.argv[1]](*args, int(sys.argv[7]))
