"""F166. Paired TinyStories training with ordinary causal attention."""
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F

import channel_cost as cost
import check_channel_cost as audit
import story_corpus
from channel_model import Reader
from crossed_graph import Step, digest, flat, write
from normalized_cost import signature, counters, check_reset, device, parity

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00154-channel-stories.json'
DEVICES = {1024: 'NVIDIA GeForce RTX 3090', 2048: 'NVIDIA GeForce RTX 4090'}
SEEDS = (1461, 1462)
ARMS = ('Cycle', 'Dense', 'Butterfly', 'Fixed')
B, T, STEPS = 4, 512, 20000
EVAL = (0, 500, 1000, *range(2000, STEPS+1, 2000))
BUDGET = 65*60


def read(path):
    return json.loads(path.read_text())


def sources(prior):
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    setup, signed = read(prior/'setup.json'), read(prior/'verified.json')
    cost.admitted(setup)
    assert signed['setup'] == digest(prior/'setup.json') and signed['timing'] == digest(prior/'timing.json')
    assert signed['verifier'] == digest(Path(audit.__file__))
    assert signed['observations'] == setup['observations'] and signed['device'] == setup['device']
    return dict(spec_sha256=digest(SPEC), driver=digest(Path(__file__)),
                verified165=digest(prior/'verified.json'), source=setup['source'],
                torch=torch.__version__)


def rates():
    steps = torch.arange(1, STEPS+1, dtype=torch.float64)
    cosine = .00003+.000135*(1+torch.cos(math.pi*(steps-14000)/6000))
    return torch.where(steps <= 14000, .0003*(steps/1000).clamp(max=1), cosine).float()


def draws(seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.randperm(3200000, generator=rng)[:B*STEPS].view(STEPS, B).contiguous()


def data(cache, split, n=None):
    path = cache/(split+'.bin')
    x = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
    return x.unfold(0, T+1, T)[:n]


def model_for(arm, width, seed):
    torch.manual_seed(seed)
    return Reader(arm, width).cuda()


def score(logits, y):
    v = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction='none')
    return v.view_as(y).double()/math.log(2), logits.argmax(-1) == y


@torch.no_grad()
def evaluate(model, rows, positions=False):
    assert len(rows) % B == 0
    chunks = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in rows.split(B):
            x = batch.long()
            chunks.append(score(model(x[:, :-1]), x[:, 1:]))
    bits, correct = (torch.cat(x) for x in zip(*chunks))
    stats = dict(bpb=bits.mean().item(), accuracy=correct.double().mean().item())
    if positions:
        stats['position'] = bits.mean(dim=0).tolist()
    return stats


def score_errors(rows):
    y = rows[:B, 1:].long()
    logits = torch.zeros(*y.shape, 256, device=y.device)
    bits, _ = score(logits, y)
    wrong = (bits-8.).abs() > 1e-5
    logits.scatter_(-1, y.unsqueeze(-1), 30.)
    bits, hits = score(logits, y)
    wrong |= (~hits) | (bits >= 1e-5)
    bits, hits = score(logits.roll(1, -1), y)
    wrong |= hits | (bits <= 20.)
    return int(wrong.sum())


def qualify(arm, width, xs, schedule):
    model = model_for(arm, width, SEEDS[0])
    batch = xs[0].long()[:, :-1]
    start = signature(flat(model))
    embed = signature(model.embed.weight)
    checks = cost.projections(model, batch)
    link = cost.native_link(model, batch)
    pilot = schedule[:8].clone()
    pilot[3] = 0
    change = parity(model, model_for(arm, width, SEEDS[0]), xs, pilot)
    del model
    gc.collect()
    fresh = model_for(arm, width, SEEDS[0])
    step = Step(fresh, xs[0])
    check_reset(step)
    assert start == signature(flat(fresh))
    before = evaluate(fresh, xs[0])['bpb']
    values = torch.stack([step(xs[0], rate).clone() for rate in schedule[:16]])
    assert torch.isfinite(values).all() and counters(step, 16)
    after = evaluate(fresh, xs[0])['bpb']
    return dict(arm=arm, width=width, initial=start, embed=embed, before=before,
                after=after, link=link, **checks, **change)


def setup(out, cache, prior, width):
    path = out/str(width)
    path.mkdir(exist_ok=True, parents=True)
    assert not (path/'setup.json').exists()
    job = sources(prior)
    corpus = story_corpus.prepare(cache)
    schedule, rows = rates(), data(cache, 'train')
    ids = draws(SEEDS[0])[:8]
    x = rows[ids].cuda()
    job.update(width=width, device=device(DEVICES[width]), corpus=corpus,
               batches=signature(x), rates=signature(schedule), rows=[],
               errors=score_errors(x[0]))
    for arm in ARMS:
        row = qualify(arm, width, x, schedule.cuda())
        print(width, arm, row['before'], '->', row['after'], 'relative', row['delta']/row['eager_shift'])
        job['rows'].append(row)
        gc.collect()
    write(path/'setup.json', job)


def stream_check(cache):
    """Verify all 512-byte windows independently, including the new boundaries."""
    corpus = story_corpus.check(cache)
    held, overlaps, shift = set(), 0, 0
    for split in ('validation', 'report', 'train'):
        rows = data(cache, split)
        raw = np.memmap(cache/(split+'.bin'), dtype=np.uint8, mode='r')
        assert len(rows)*T+1 == len(raw)
        for i in range(0, len(rows), 4096):
            chunk = rows[i:i+4096].numpy()
            target = raw[i*T+1:(i+len(chunk))*T+1].reshape(-1, T)
            shift += int(np.count_nonzero(chunk[:, 1:] != target))
            shift += int(np.count_nonzero(chunk[:, 0] != raw[i*T:(i+len(chunk))*T:T]))
            overlaps += sum(row.tobytes() in held for row in target)
        if split != 'train':
            held.update(row.tobytes() for row in raw[1:].reshape(-1, T))
    return dict(corpus=corpus, overlaps=overlaps, shift=shift)


def observations(info, cache, prior):
    stream = info['stream']
    corpus = stream['corpus']
    errors = stream['overlaps'] + stream['shift'] + corpus['overlaps'] + corpus['shift_errors']
    assert 1.5 < corpus['bigram'] == info['bigram'] < 8
    assert all(corpus[k] == v for k, v in story_corpus.prepare(cache).items())
    assert len(data(cache, 'train')) == 3200000
    for seed in SEEDS:
        idx = draws(seed)
        assert idx.unique().numel() == B*STEPS
        assert signature(idx) == info['draws'][str(seed)]
    expected = {(x['width'], x['arm']): x['initial'] for x in read(prior/'setup.json')['rows']}
    batches = signature(data(cache, 'train')[draws(SEEDS[0])[:8]])
    schedule = rates()
    assert torch.equal(schedule[:1000], cost.story_rate.lower()[:1000])
    assert signature(schedule) == info['rates']
    pilot = schedule[:8].clone()
    pilot[3] = 0.
    records, score = [], 0
    for width, gpu in DEVICES.items():
        run = info['checks'][str(width)]
        assert run['width'] == width and run['device'] == info['devices'][str(width)]
        assert run['device']['name'] == gpu and run['batches'] == batches
        assert run['rates'] == info['rates'] and all(corpus[k] == v for k, v in run['corpus'].items())
        assert all(run[k] == v for k, v in sources(prior).items())
        assert [r['arm'] for r in run['rows']] == list(ARMS)
        assert len({r['embed'] for r in run['rows']}) == 1
        for r in run['rows']:
            errors += int(r['width'] != width or r['initial'] != expected[width, r['arm']])
            assert all(math.isfinite(r[k]) for k in ('before', 'after', 'link'))
            assert r['steps'][0]['first_batch'] and r['steps'][0]['first_rate']
            assert not any(s['first_batch'] or s['first_rate'] for s in r['steps'][1:])
        score += run['errors']
        records.extend(run['rows'])
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))
    add('errors', 'stream', errors, 3200000)
    add('link', 'first to last', min(r['link'] for r in records), len(records))
    add('errors', 'known scores', score, len(DEVICES)*B*T)
    add('improvement', 'same batch', min(r['before']-r['after'] for r in records), len(records))
    suffix = [s for r in records for s in r['suffix']]
    add('suffix', 'prefix', max(suffix), len(suffix))
    add('parity', 'eight updates', int(all(cost.parity_ok(r, pilot) for r in records)), len(records))
    return obs


def admitted(info, cache, prior):
    assert all(info[k] == v for k, v in sources(prior).items())
    assert observations(info, cache, prior) == info['observations']
    spec = read(SPEC)
    for obs, rule in zip(info['observations'], spec['input']+spec['control']+spec['measurement'], strict=True):
        assert all(obs[k] == rule[k] for k in ('metric', 'group'))
        assert obs['count'] >= rule['min_count']
        v, limit = obs['value'], rule['limit']
        assert {'==': v == limit, '<=': v <= limit, '>': v > limit}[rule['op']], obs


def combine(out, cache, prior):
    assert not (out/'setup.json').exists()
    checks = {str(w): read(out/str(w)/'setup.json') for w in DEVICES}
    stream = stream_check(cache)
    info = dict(**sources(prior), checks=checks, stream=stream, bigram=stream['corpus']['bigram'],
                devices={k: v['device'] for k, v in checks.items()},
                draws={str(seed): signature(draws(seed)) for seed in SEEDS}, rates=signature(rates()))
    info['observations'] = observations(info, cache, prior)
    print(info['observations'], 'bigram', info['bigram'])
    write(out/'setup.json', info)
    admitted(info, cache, prior)


def stop(history, bigram):
    step = history[-1]['step']
    if step == 6000 and history[-1]['bpb'] > bigram:
        return 'bigram'
    if len(history) >= 3 and history[-2]['step'] > 2000:
        best = min(v['bpb'] for v in history[:-2])
        if min(v['bpb'] for v in history[-2:]) > best+.5:
            return 'regression'
    return 'complete' if step == STEPS else 'running'


def fit(out, width, seed, arm, batches, valid, report, lr, info, deadline):
    root = out/str(width)
    key = f'{arm}-{seed}'
    path = root/(key+'.json')
    assert not path.exists()
    model = model_for(arm, width, seed)
    start = signature(flat(model))
    step = Step(model, batches[0])
    check_reset(step)
    assert signature(flat(model)) == start
    meter = torch.empty((STEPS, 2), device='cuda')
    stats = dict(arm=arm, width=width, seed=seed, setup=digest(out/'setup.json'),
                 initial=start, parameters=sum(p.numel() for p in model.parameters()),
                 device=info['devices'][str(width)], draws=info['draws'][str(seed)], rates=info['rates'],
                 history=[], status='running', step=0, report=None)
    sec, prev = 0., 0
    for target in EVAL:
        if target:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            for i in range(prev, target):
                meter[i].copy_(step(batches[i], lr[i]))
            torch.cuda.synchronize()
            sec += time.perf_counter()-begin
            assert counters(step, target)
            assert torch.equal(step.batch, batches[target-1].long()) and torch.equal(step.lr, lr[target-1])
        stats['step'] = target
        if not torch.isfinite(meter[prev:target]).all():
            stats['status'] = 'nonfinite'
            break
        val = evaluate(model, valid)
        if not math.isfinite(val['bpb']):
            stats['status'] = 'nonfinite'
            break
        stats['history'].append(dict(step=target, seconds=sec, **val))
        stats['status'] = stop(stats['history'], info['bigram'])
        if time.monotonic() >= deadline and stats['status'] == 'running':
            stats['status'] = 'timeout'
        write(root/'progress.json', stats)
        print(width, key, target, 'validation', round(val['bpb'], 5), 'sec', round(sec, 3), stats['status'])
        prev = target
        if stats['status'] != 'running':
            break
    if stats['status'] == 'complete':
        stats['report'] = evaluate(model, report, True)
        print(width, key, 'report', stats['report']['bpb'], stats['report']['accuracy'])
    checkpoint = root/(key+'.pt')
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, checkpoint)
    stats['checkpoint'] = digest(checkpoint)
    array = root/(key+'.npy')
    np.save(array, meter[:stats['step']].cpu().numpy(), allow_pickle=False)
    stats['meter'] = digest(array)
    write(path, stats)


def run(out, cache, prior, width):
    info = read(out/'setup.json')
    admitted(info, cache, prior)
    assert device(DEVICES[width]) == info['devices'][str(width)]
    train = data(cache, 'train')
    valid = data(cache, 'validation', 256).cuda()
    report = data(cache, 'report', 2048).cuda()
    lr = rates().cuda()
    assert signature(lr) == info['rates']
    deadline = time.monotonic()+BUDGET
    for seed, order in zip(SEEDS, (ARMS, ARMS[::-1]), strict=True):
        ids = draws(seed)
        assert signature(ids) == info['draws'][str(seed)]
        batches = train[ids].cuda()
        for arm in order:
            if time.monotonic() >= deadline:
                raise TimeoutError('F166 training budget exhausted')
            gc.collect()
            torch.cuda.empty_cache()
            fit(out, width, seed, arm, batches, valid, report, lr, info, deadline)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F166 requires Python assertions enabled')
    args = [Path(s) for s in sys.argv[2:5]]
    if sys.argv[1] == 'combine':
        combine(*args)
    else:
        {'setup': setup, 'run': run}[sys.argv[1]](*args, int(sys.argv[5]))
